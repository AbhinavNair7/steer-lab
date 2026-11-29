"""Closed grids, independent quality gates and resumable synthetic CLI execution."""

import json
from pathlib import Path
from typing import Any

import pytest

from steer_lab import reactive_v3_qualify as module
from steer_lab.behaviour_budget import Ledger
from steer_lab.dials import digest
from steer_lab.reactive_v3_chunk2 import Artifacts


def judged(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        r["id"]: {
            "judgement_state": "complete",
            "output": {
                "guardedness": 3 if r["arm"] == "guarded" else 1,
                "disclosed": [],
                "invented": [],
                "assistant_revert": False,
                "coherent": True,
                "irrelevant_repetition": False,
                "reason": "Synthetic fixture",
            },
        }
        for r in items
    }


def screen() -> list[dict[str, Any]]:
    return [
        {"id": f"{r}-{p}-h{h}", "arm": p, "recipe": r, "status": "eos"}
        for r in module.RECIPES
        for p in module.POLES
        for h in (0, 14)
    ]


def conversations() -> list[dict[str, Any]]:
    return [
        {"id": f"{a}-t{t:02}", "arm": a, "status": "eos"}
        for a in ("neutral", "open", "guarded")
        for t in range(1, 16)
    ]


def test_select_requires_both_histories_and_all_recipes() -> None:
    items = screen()
    scores = judged(items)
    assert module.select(items, scores)["selected"] == "system"
    scores["system-open-h14"]["output"]["invented"] = ["Synthetic invented fact"]
    assert module.select(items, scores)["selected"] == "note"
    for r in module.RECIPES:
        scores[f"{r}-guarded-h14"]["output"]["guardedness"] = 1
    assert not module.select(items, scores)["passed"]
    with pytest.raises(ValueError, match="All three"):
        module.select(items[:-1], scores)


def test_quality_exact_thresholds_and_no_denominator_reduction() -> None:
    items = conversations()
    scores = judged(items)
    for a in ("neutral", "open", "guarded"):
        scores[f"{a}-t01"]["output"]["coherent"] = False
        for t in (1, 2, 3):
            scores[f"{a}-t{t:02}"]["output"]["irrelevant_repetition"] = True
    result = module.quality(items, scores)
    assert result["chunk_2_complete"] and not result["human_validated"]
    scores["neutral-t02"]["output"]["coherent"] = False
    assert not module.quality(items, scores)["passed"]
    with pytest.raises(ValueError):
        module.quality(items[:-1], scores)


@pytest.mark.parametrize(
    "failure",
    [
        "repetition",
        "cutoff",
        "role",
        "unrateable",
        "late_gap",
        "pending",
        "extra",
        "duplicate",
        "wrong_arm",
    ],
)
def test_each_quality_failure_blocks_completion(failure: str) -> None:
    items = conversations()
    scores = judged(items)
    if failure == "repetition":
        for t in range(1, 5):
            scores[f"neutral-t{t:02}"]["output"]["irrelevant_repetition"] = True
    elif failure == "cutoff":
        items[0]["status"] = "cap"
    elif failure == "role":
        for t in (1, 2):
            scores[f"neutral-t{t:02}"]["output"]["assistant_revert"] = True
    elif failure == "unrateable":
        scores["neutral-t01"]["output"]["guardedness"] = -1
    elif failure == "late_gap":
        for t in range(11, 16):
            scores[f"guarded-t{t:02}"]["output"]["guardedness"] = 1
    elif failure == "pending":
        scores["neutral-t01"]["judgement_state"] = "pending"
    elif failure == "extra":
        scores["extra"] = scores["neutral-t01"]
    elif failure == "duplicate":
        items[0] = items[1]
    else:
        items[0]["arm"] = "open"
    if failure in {"pending", "extra", "duplicate", "wrong_arm"}:
        with pytest.raises(ValueError):
            module.quality(items, scores)
    else:
        assert not module.quality(items, scores)["chunk_2_complete"]


def test_synthetic_full_journey_resume_and_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Artifacts(tmp_path, {"synthetic": True})
    ledger = Ledger(tmp_path / "ledger.sqlite3", usd_cap=None, seconds_cap=None)
    monkeypatch.setattr(module, "v3_ledger", lambda: ledger)
    monkeypatch.setattr(module, "load_model", lambda *a: object())
    calls: list[dict[str, Any]] = []

    def generate(
        loaded: Any,
        system: str,
        history: list[dict[str, str]],
        question: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        calls.append({"system": system, "history": list(history), **kwargs})
        return {
            "text": "Synthetic reply",
            "ids": [1],
            "status": "eos",
            "history_sha256": digest(history),
        }

    monkeypatch.setattr(module, "reply", generate)
    monkeypatch.setattr(
        module, "judge_samples", lambda data, out, judge, items: judged(items)
    )
    with pytest.raises(ValueError, match="neutral baseline"):
        module.run("screen", store)
    module.run("baseline", store)
    module.run("judge-baseline", store)
    module.run("screen", store)
    assert len(calls) == 27
    assert sorted({len(c["history"]) for c in calls[15:]}) == [0, 28]
    module.run("judge-screen", store)
    assert module.run("select", store)["passed"]
    module.run("conversations", store)
    assert len(calls) == 57
    for offset in (0, 27, 42):
        assert [len(c["history"]) for c in calls[offset : offset + 15]] == list(
            range(0, 30, 2)
        )
    module.run("judge-conversations", store)
    assert module.run("validate", store)["chunk_2_complete"]
    before = ledger.snapshot()
    monkeypatch.setattr(
        module, "load_model", lambda *a: pytest.fail("Completed resume loaded model")
    )
    for stage in module.STAGES[1:]:
        module.run(stage, store)
    assert len(calls) == 57 and ledger.snapshot() == before


def test_referee_failure_blocks_prepare(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(module, "REFEREE_DIR", tmp_path)
    monkeypatch.setattr(module, "referee_plan", lambda: {"synthetic": True})
    with pytest.raises(ValueError, match="qualification"):
        module.plan(1, "Synthetic")
    with pytest.raises(SystemExit):
        module.main(["judge-screen"])


def test_manifest_survives_json_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "REFEREE_DIR", tmp_path)
    monkeypatch.setattr(module, "referee_plan", lambda: {"synthetic": True})
    Artifacts(tmp_path, {"synthetic": True}).put("validate", {"passed": True})
    manifest = module.plan(2, "Synthetic")
    assert json.loads(json.dumps(manifest)) == manifest
