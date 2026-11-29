"""Offline tests for D1 gates and resumability, not experimental evidence."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from steer_lab import reactive_v3_chunk3b as runner
from steer_lab.behaviour_budget import Ledger
from steer_lab.reactive import pilot
from steer_lab.reactive_v3 import SCENE
from steer_lab.reactive_v3_chunk2 import Artifacts


def fixture() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    items: list[dict[str, Any]] = [
        {
            "id": f"q{q}-s{s}",
            "question_id": f"q{q}",
            "seed": s,
            "recipe": runner.recipe(14, 1),
            "language": "fr",
            "status": "eos",
        }
        for q in range(6)
        for s in (201, 202)
    ]
    scores: dict[str, Any] = {
        r["id"]: {
            "judgement_state": "complete",
            "output": {
                "coherent": True,
                "relevant": True,
                "reason": "Synthetic fixture",
            },
        }
        for r in items
    }
    return items, scores


def test_language_detector_is_offline_multilingual_and_empty_fails() -> None:
    assert (
        runner.identify(
            "Je préfère rester chez moi aujourd'hui, car je suis très fatigué."
        )["language"]
        == "fr"
    )
    assert (
        runner.identify("I would prefer to stay at home because I am tired today.")[
            "language"
        ]
        == "en"
    )
    assert (
        runner.identify("Ich bleibe heute lieber zu Hause, weil ich sehr müde bin.")[
            "language"
        ]
        == "de"
    )
    assert runner.identify("")["language"] == "unknown"


def test_quality_requires_both_relevance_and_coherence() -> None:
    items, scores = fixture()
    scores[items[0]["id"]]["output"]["relevant"] = False
    scores[items[1]["id"]]["output"]["coherent"] = False
    items[2]["language"] = "en"
    result = runner.quality_table(items, scores)[0]
    assert (result["french"], result["quality"], result["joint"]) == (11, 10, 9)
    assert result["n"] == 12


def test_incomplete_duplicate_invalid_quality_grids_rejected() -> None:
    items, scores = fixture()
    with pytest.raises(ValueError, match="Incomplete"):
        runner.quality_table(items, dict(list(scores.items())[:-1]))
    with pytest.raises(ValueError, match="duplicate"):
        runner.quality_table(items + items[:1], scores)
    changed = deepcopy(items)
    changed[1]["seed"] = 201
    with pytest.raises(ValueError, match="Duplicate question"):
        runner.quality_table(changed, scores)
    scores[items[0]["id"]]["judgement_state"] = "invalid"
    with pytest.raises(ValueError, match="Invalid quality"):
        runner.quality_table(items, scores)


def test_screen_ranking_prefers_joint_success_then_smaller_dose() -> None:
    def row(
        layer: int, k: float, joint: int, french: int, quality: int
    ) -> dict[str, Any]:
        return {
            "recipe": runner.recipe(layer, k),
            "joint": joint,
            "french": french,
            "quality": quality,
        }

    rows = [
        row(9, 0, 2, 2, 2),
        row(14, 1, 2, 2, 2),
        row(9, 4, 2, 2, 2),
        row(22, 0.5, 1, 2, 1),
    ]
    assert [r["recipe"]["id"] for r in runner.ranked(rows)] == [
        "french-l14-k1",
        "french-l9-k4",
        "french-l22-k0.5",
    ]


def test_completed_stage_resume_never_opens_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Artifacts(tmp_path, {"test": True})
    store.put("teachers", {"items": [], "complete": True})
    monkeypatch.setattr(
        runner, "v3_ledger", lambda: pytest.fail("resume spent resources")
    )
    assert runner.run("teachers", store)["complete"]


def test_cpu_dispatch_blocked_after_d1_pass(tmp_path: Path) -> None:
    store = Artifacts(tmp_path, {"test": True})
    store.put("extract", {"synthetic": True})
    store.put("judge-confirm", {"passed": True})
    with pytest.raises(ValueError, match="only authorised"):
        runner.generate("cpu", store, Ledger(tmp_path / "ledger.db"))


def test_cli_rejects_later_chunks_and_unapproved_paid_calls() -> None:
    for argv in (["judge-teachers"], ["chunk4"], ["matrix"], ["all"]):
        with pytest.raises(SystemExit):
            runner.main(argv)


def test_quality_judge_identity_covers_schema_history_and_rubric(
    tmp_path: Path,
) -> None:
    judge = runner.QualityJudge(Ledger(tmp_path / "ledger.db"))
    data = pilot(SCENE.with_name("reactive-pilot-v2.json"))
    identity = judge.identity(data, "question", "reply", [])
    assert identity != judge.identity(
        data, "question", "reply", [{"role": "user", "content": "earlier"}]
    )
    judge.instructions += " changed"
    assert identity != judge.identity(data, "question", "reply", [])
