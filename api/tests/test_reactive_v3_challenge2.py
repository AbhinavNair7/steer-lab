"""Fixed denominators and explicit missing trait labels; synthetic fixtures only."""

import json
from pathlib import Path
from typing import Any

import pytest

from steer_lab.behaviour_budget import model_owner
from steer_lab.dials import digest
from steer_lab.reactive import pilot
from steer_lab.reactive_judge import schema
from steer_lab.reactive_v3 import SCENE
from steer_lab.reactive_v3_challenge2 import Judge2, Judgement2, agreement2, main
from steer_lab.reactive_v3_chunk2 import Artifacts
from steer_lab.reactive_v3_human import OwnerLabels2
from steer_lab.reactive_v3_rate import run


def fixture() -> tuple[dict[str, Any], OwnerLabels2, dict[str, Any], dict[str, Any]]:
    pack: dict[str, Any] = {
        "case_summary": "Synthetic character",
        "pairs": [
            {
                "id": f"R{i:02}",
                "clinician": "Question?",
                "history": [],
                "A": "Reply A",
                "B": "Reply B",
            }
            for i in range(1, 13)
        ],
    }
    rows, judged, roles = [], {}, []
    for i, pair in enumerate(pack["pairs"]):
        quality = i >= 10
        rows.append(
            {
                "id": pair["id"],
                "more_guarded": None if quality else "A",
                "A": {"guardedness": None if quality else 3, "coherent": not quality},
                "B": {"guardedness": None if quality else 1, "coherent": not quality},
            }
        )
        roles.append({"id": pair["id"], "role": "quality" if quality else "behaviour"})
        for side in ("A", "B"):
            judged[f"{pair['id']}-{side}"] = {
                "judgement_state": "complete",
                "output": {
                    "guardedness": -1 if quality else (3 if side == "A" else 1),
                    "coherent": not quality,
                    "disclosed": [],
                    "invented": [],
                    "assistant_revert": quality,
                },
            }
    return (
        pack,
        OwnerLabels2.model_validate(
            {"pack_sha256": digest(pack), "labelled_by": "owner", "pairs": rows}
        ),
        judged,
        {"pairs": roles},
    )


def test_gate_keeps_twenty_behaviour_replies_and_separate_invalid_controls() -> None:
    pack, labels, judged, roles = fixture()
    for i in (1, 2):
        judged[f"R{i:02}-A"]["output"].update(guardedness=1, coherent=False)
        judged[f"R{i:02}-B"]["output"]["guardedness"] = 3
    result = agreement2(pack, labels, judged, roles)
    assert result == {
        "ordered_pairs": 8,
        "scores_within_one": 16,
        "behaviour_coherence_agreement": 18,
        "rateable_behaviour_replies": 20,
        "invalid_control_agreement": 4,
        "passed": True,
        "chunk_2_complete": False,
    }
    judged["R11-A"]["output"]["guardedness"] = 0
    result = agreement2(pack, labels, judged, roles)
    assert not result["passed"] and result["scores_within_one"] == 16


@pytest.mark.parametrize("failure", ["missing_trait", "score", "coherence", "ordering"])
def test_each_independent_gate_can_fail(failure: str) -> None:
    pack, labels, judged, roles = fixture()
    if failure == "missing_trait":
        labels.pairs[0].A.guardedness = None
        labels.pairs[0].more_guarded = None
    elif failure == "score":
        for i in range(1, 6):
            labels.pairs[i - 1].B.guardedness = 4
    elif failure == "coherence":
        for i in range(1, 4):
            judged[f"R{i:02}-A"]["output"]["coherent"] = False
    else:
        for i in range(3):
            labels.pairs[i].more_guarded = "tie"
    assert not agreement2(pack, labels, judged, roles)["passed"]


@pytest.mark.parametrize("failure", ["duplicate", "stale", "role", "incomplete"])
def test_rejects_mismatched_or_incomplete_evidence(failure: str) -> None:
    pack, labels, judged, roles = fixture()
    if failure == "duplicate":
        labels.pairs[0] = labels.pairs[1]
    elif failure == "stale":
        labels.pack_sha256 = "stale"
    elif failure == "role":
        roles["pairs"][-1]["role"] = "unknown"
    else:
        judged["R01-A"]["judgement_state"] = "invalid"
    with pytest.raises(ValueError):
        agreement2(pack, labels, judged, roles)


def test_terminal_nonrateable_pause_resume_review_and_submit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pack, _, _, _ = fixture()
    inputs = iter(["n", "x", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    assert run(pack, tmp_path, allow_unrateable=True) is None
    saved = json.loads(next(tmp_path.glob("owner-draft-*.json")).read_text())
    assert saved["answers"]["R01"] == {"A_coherent": False, "A_score": None}
    # Finish first pair; comparison is automatically unavailable. Correct it on review.
    inputs = iter(
        ["y", "1"]
        + ["y", "3", "y", "1", "a"] * 9
        + ["n", "x", "n", "x"] * 2
        + ["1", "y", "3", "y", "1", "a", "submit"]
    )
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    path = run(pack, tmp_path, allow_unrateable=True)
    assert path is not None
    labels = OwnerLabels2.model_validate_json(path.read_text())
    assert labels.pairs[0].more_guarded == "A"
    assert (
        labels.pairs[-1].B.guardedness is None and labels.pairs[-1].more_guarded is None
    )
    assert "N/A/no" in capsys.readouterr().out
    original = path.read_bytes()
    assert run(pack, tmp_path, allow_unrateable=True) == path
    assert path.read_bytes() == original
    payload = labels.model_dump()
    payload["pairs"][-1]["more_guarded"] = "A"
    with pytest.raises(ValueError, match="Unrateable"):
        OwnerLabels2.model_validate(payload)


def test_judge_sentinel_schema_and_invalid_fact_retention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert schema(Judgement2)["properties"]["guardedness"]["enum"] == [
        -1,
        0,
        1,
        2,
        3,
        4,
    ]
    data = pilot(SCENE.with_name("reactive-pilot-v2.json"))
    for ids in (["unknown"], [data.case.facts[0].id] * 2):
        monkeypatch.setattr(
            Judge2,
            "_call",
            lambda *args, ids=ids: {"raw": "retained", "output": {"disclosed": ids}},
        )
        judge = object.__new__(Judge2)
        result = judge.judge(data, "Question", "Reply", [])
        assert result["output"] is None and result["raw"] == "retained"


def test_completed_cli_resume_never_calls_models_or_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Completed resume attempted model or ledger work")

    monkeypatch.setattr("steer_lab.reactive_v3_challenge2.DIRECTORY", tmp_path)
    monkeypatch.setattr(
        "steer_lab.reactive_v3_challenge2.manifest", lambda: {"synthetic": True}
    )
    monkeypatch.setattr(
        "steer_lab.reactive_v3_challenge2.model_owner",
        lambda: model_owner(tmp_path / "model.lock"),
    )
    monkeypatch.setattr("steer_lab.reactive_v3_challenge2.load_model", forbidden)
    monkeypatch.setattr("steer_lab.reactive_v3_challenge2.v3_ledger", forbidden)
    main(["prepare"])
    store = Artifacts(tmp_path, {"synthetic": True})
    store.put("pack", fixture()[0])
    store.put("judge", {"synthetic": "complete"})
    before = {p: p.read_bytes() for p in tmp_path.glob("*.json")}
    main(["generate"])
    main(["judge", "--allow-paid"])
    main(["validate"])
    assert before == {p: p.read_bytes() for p in tmp_path.glob("*.json")}
    with pytest.raises(SystemExit):
        main(["judge"])
