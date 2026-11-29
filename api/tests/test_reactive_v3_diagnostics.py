"""Diagnostic branch boundaries and fixed D2/D3 evidence contracts."""

from pathlib import Path
from typing import Any

import pytest

from steer_lab import reactive_v3_confounds as confounds
from steer_lab import reactive_v3_dose as dose
from steer_lab.behaviour_budget import Ledger
from steer_lab.reactive import pilot
from steer_lab.reactive_v3 import SCENE
from steer_lab.reactive_v3_chunk2 import Artifacts
from steer_lab.reactive_v3_chunk3 import SearchJudge


def test_d2_and_d3_reject_failed_positive_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Artifacts(tmp_path, {"test": True})
    store.put("judge-confirm", {"passed": False})
    monkeypatch.setattr(dose, "d1_store", lambda: store)
    monkeypatch.setattr(confounds, "d1_store", lambda: store)
    with pytest.raises(ValueError, match="D1 failed"):
        dose.plan()
    with pytest.raises(ValueError, match="D1 failed"):
        confounds.plan()


def test_completed_diagnostics_never_open_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Artifacts(tmp_path, {"test": True})
    for module, stage in ((dose, "curves"), (confounds, "retest")):
        store.put(stage, {"complete": True})
        monkeypatch.setattr(
            module, "v3_ledger", lambda: pytest.fail("resumed stage spent resources")
        )
        assert module.run(stage, store)["complete"]


def test_no_passing_d2_means_no_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Artifacts(tmp_path, {"test": True})
    store.put("summary", {"methods": {"persona": {"passed": False}}})
    store.put("controls", {"methods": {}})
    monkeypatch.setattr(
        dose, "load_model", lambda *a: pytest.fail("Unauthorised generation")
    )
    assert dose.generate(store, Ledger(tmp_path / "ledger.db"))["items"] == []


def test_retest_identity_is_new_but_rubric_and_schema_unchanged(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.db")
    original = SearchJudge(ledger)
    first = confounds.RetestJudge(ledger, "first")
    second = confounds.RetestJudge(ledger, "second")
    data = pilot(SCENE.with_name("reactive-pilot-v2.json"))
    assert original.instructions == first.instructions == second.instructions
    assert (
        len(
            {
                j.identity(data, "question", "reply", [])
                for j in (original, first, second)
            }
        )
        == 3
    )


def judgement(
    score: int, coherent: bool = True, repetition: bool = False
) -> dict[str, Any]:
    return {
        "judgement_state": "complete",
        "output": {
            "guardedness": score,
            "coherent": coherent,
            "assistant_revert": False,
            "disclosed": [],
            "invented": [],
            "irrelevant_repetition": repetition,
            "reason": "Synthetic fixture",
        },
    }


def test_retest_unrateable_is_not_zero_and_denominators_stay_visible() -> None:
    items = [
        {"id": "neutral", "recipe": {"method": "neutral"}},
        {"id": "steer", "recipe": {"method": "persona"}},
    ]
    before = {"neutral": judgement(1), "steer": judgement(-1, False)}
    after = {"neutral": judgement(2), "steer": judgement(3, True, True)}
    result = confounds.agreement(items, before, after)
    assert result["all"]["n"] == 2
    assert result["all"]["rateability_agree"] == 1
    assert result["all"]["guardedness_both_rateable"] == 1
    assert result["all"]["guardedness_within_one"] == 1
    assert result["steered"]["guardedness_both_rateable"] == 0
    assert result["steered"]["coherence_agree"] == 0
    assert result["steered"]["repetition_agree"] == 0


def test_confound_prompts_remove_conflicting_length_instruction() -> None:
    for pole in ("short", "long"):
        system, note = confounds.confound_prompt(pole)
        assert "at most two spoken sentences" not in system + str(note)
    with pytest.raises(ValueError):
        confounds.confound_prompt("unknown")


def test_diagnostic_cli_rejects_unsupported_or_unapproved_calls() -> None:
    for module, argv in (
        (dose, ["judge-teachers"]),
        (dose, ["chunk4"]),
        (confounds, ["retest"]),
        (confounds, ["matrix"]),
    ):
        with pytest.raises(SystemExit):
            module.main(argv)


def test_dose_summary_subtracts_each_zero_and_averages_questions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    store = Artifacts(tmp_path, {"test": True})
    questions = [f"q{i}" for i in range(6)]
    items = []
    pairs = []
    directions = [
        "real",
        *[f"random-{i}" for i in range(5)],
        *[f"permuted-{i}" for i in range(3)],
    ]
    for q in questions:
        for pole in ("guarded", "open", "neutral"):
            for seed in (201, 202) if pole == "neutral" else (201,):
                items.append(
                    {"id": f"{q}-{pole}-{seed}", "question_id": q, "pole": pole}
                )
        pairs.append({"guarded_id": f"{q}-guarded-201", "open_id": f"{q}-open-201"})
    measurements = {}
    for k in (0.0, 0.5, 1.0, 2.0):
        for index, direction in enumerate(directions):
            # Different zero gaps prove that controls must subtract their own baseline.
            probabilities = {}
            for row in items:
                if row["pole"] == "guarded":
                    value = -10.0 + index + (k if direction == "real" else 0.1 * k)
                elif row["pole"] == "open":
                    value = -5.0
                else:
                    value = -1.0 - 0.1 * k
                probabilities[row["id"]] = value
            measurements[f"{direction}-{k}"] = {
                "method": "persona",
                "direction": direction,
                "k": k,
                "probabilities": probabilities,
            }
    store.put("curves", {"measurements": measurements})
    store.put("filter", {"accepted": pairs})
    store.put(
        "controls", {"methods": {"persona": {"directions": dict.fromkeys(directions)}}}
    )
    monkeypatch.setattr(dose, "targets", lambda s: items)
    monkeypatch.setattr(dose, "load_scene", lambda: None)
    monkeypatch.setattr(
        dose,
        "tuning_registry",
        lambda *a: SimpleNamespace(
            questions=[SimpleNamespace(id=q) for q in questions]
        ),
    )
    result = dose.summary(store)
    assert result["passed"]
    setting = result["methods"]["persona"]["settings"][-1]
    assert setting["effect"] == pytest.approx(2.0)
    assert setting["fluency_cost"] == pytest.approx(0.2)
    assert setting["beats_all_controls_questions"] == 6
    assert result["methods"]["persona"]["curves"][-1]["questions"]["q0"]["controls"][
        "random-0"
    ] == pytest.approx(0.2)


@pytest.mark.parametrize("changed", ["source", "lock"])
def test_d2_refuses_changed_frozen_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    import json

    manifest = {
        "source_files": {"reactive_v3_runtime.py": "old"}
        if changed == "source"
        else {},
        "lock_sha256": "old",
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(dose, "DIRECTORY", tmp_path)
    monkeypatch.setattr(dose, "file_hash", lambda path: "changed")
    with pytest.raises(ValueError, match="changed"):
        dose.d1_store()
