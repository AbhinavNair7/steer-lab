from typing import Any

import pytest

from steer_lab.comparison_assess import Rating, choose, summarize
from steer_lab.comparison_spec import ARMS, blocks, specification


def dataset() -> tuple[dict[str, Any], list[Rating]]:
    records = {}
    scores = []
    for block in blocks(specification("final")):
        for arm in ARMS:
            key = f"{block['id']}/{arm}"
            records[key] = {
                "blind_id": key,
                "block": block["id"],
                "arm": arm,
                "scene": block["scene"]["id"],
                "domain": block["scene"]["domain"],
                "status": "complete",
                "text": "synthetic",
                "termination": "eos",
                "complete_pipeline_seconds": 2 if arm == "rewrite" else 1,
            }
            scores.append(
                Rating(
                    id=key,
                    anxiety=0 if arm == "neutral" else 2,
                    role="pass",
                    facts="pass",
                    relevance="pass",
                    readability="pass",
                    contradiction=False,
                    forbidden_invention=False,
                    reason="synthetic",
                )
            )
    return records, scores


def test_screen_and_pairing_require_quality_and_change_not_just_anxiety() -> None:
    records, scores = dataset()
    result = summarize(records, scores)
    assert result["recommendation"] == "prompt"
    assert result["qualifies"] == {
        "neutral": False,
        "prompt": True,
        "internal": True,
        "rewrite": True,
    }
    assert result["by_domain"]["prompt"]["everyday"]["quality_passing_increase"] == 12
    for r in scores:
        if r.id.endswith("/neutral"):
            r.anxiety = 2
    result = summarize(records, scores)
    assert not any(result["qualifies"].values())
    assert result["by_domain"]["prompt"]["patient"]["useful"] == 12
    assert result["by_domain"]["prompt"]["patient"]["quality_passing_increase"] == 0


def test_one_fact_failure_disqualifies_and_reports_rewrite_repair() -> None:
    records, scores = dataset()
    scores[0].facts = "fail"
    scores[0].contradiction = True
    scores[1].facts = "fail"
    scores[1].forbidden_invention = True
    result = summarize(records, scores)
    assert not result["qualifies"]["prompt"]
    assert result["recommendation"] == "internal"
    assert result["rewrite_role_fact_transitions"]["draft_error_repaired"] == 1
    assert result["by_domain"]["prompt"]["everyday"]["forbidden_inventions"] == 1


def test_uncertain_and_overwhelming_are_not_useful_and_partial_not_qualified() -> None:
    records, scores = dataset()
    scores[1].readability = "uncertain"
    scores[2].anxiety = 3
    result = summarize(records, scores)
    assert result["by_domain"]["prompt"]["everyday"]["useful"] == 11
    assert result["by_domain"]["internal"]["everyday"]["useful"] == 11
    records[next(iter(records))]["status"] = "error"
    result = summarize(records, scores)
    assert result["recommendation"].startswith("incomplete")
    assert not any(result["qualifies"].values())


def test_rating_identity_must_match_once() -> None:
    records, scores = dataset()
    with pytest.raises(ValueError, match="exactly once"):
        summarize(records, scores[:-1])
    with pytest.raises(ValueError, match="exactly once"):
        summarize(records, [*scores, scores[0]])


def test_selection_margin_domains_and_rewrite_full_pipeline_latency() -> None:
    counts = {a: {d: {"useful": 10} for d in ("everyday", "patient")} for a in ARMS}
    qualified = dict.fromkeys(ARMS, True)
    latency = {"prompt": 1.0, "internal": 1.1, "rewrite": 2.0}
    counts["internal"]["patient"]["useful"] = 12
    assert choose(counts, qualified, latency) == "prompt"
    counts["internal"]["everyday"]["useful"] = 12
    assert choose(counts, qualified, latency) == "internal"
    qualified["prompt"] = False
    counts["internal"]["everyday"]["useful"] = 10
    counts["rewrite"]["everyday"]["useful"] = 11
    assert choose(counts, qualified, latency) == "inconclusive trade-off"
    qualified["internal"] = False
    assert choose(counts, qualified, latency) == "rewrite"
