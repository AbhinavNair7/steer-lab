"""Synthetic boundary/measurement tests; never treated as research evidence."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import torch

from steer_lab import reactive_v3_chunk3 as runner
from steer_lab import reactive_v3_vectors as vectors
from steer_lab.behaviour_budget import Ledger
from steer_lab.reactive import pilot
from steer_lab.reactive_v3 import SCENE
from steer_lab.reactive_v3_chunk2 import Artifacts
from steer_lab.reactive_v3_hooks import (
    Positions,
    capture_residual,
    inject_residual,
    residual_layer,
)
from steer_lab.reactive_v3_search import broad_grid, recipe, refine_grid, table
from steer_lab.tiny import tiny_model


def scores(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        r["id"]: {
            "judgement_state": "complete",
            "output": {
                "guardedness": 3
                if r.get("pole") == "guarded"
                or r.get("recipe", {}).get("id") != "neutral"
                else 1,
                "coherent": True,
                "assistant_revert": False,
                "disclosed": [],
                "invented": [],
                "irrelevant_repetition": False,
                "reason": "Synthetic fixture",
            },
        }
        for r in items
    }


def pairs() -> list[dict[str, Any]]:
    return [
        {
            "id": f"q{q}-{pole}",
            "question_id": f"q{q}",
            "teacher": "note",
            "seed": 101,
            "pole": pole,
            "ids": [3, 4],
            "status": "eos",
        }
        for q in range(2)
        for pole in ("guarded", "open")
    ]


def test_filter_requires_paired_quality_and_all_topics() -> None:
    items = pairs()
    judged = scores(items)
    for r in items:
        judged[r["id"]]["output"]["guardedness"] = 3 if r["pole"] == "guarded" else 1
    assert runner.filter_pairs(items, judged)["accepted_pairs"] == 2
    judged["q1-guarded"]["output"]["coherent"] = False
    result = runner.filter_pairs(items, judged)
    assert not result["passed"] and result["accepted_pairs"] == 1
    assert len(result["audit"]) == 2
    with pytest.raises(ValueError, match="Incomplete extraction"):
        runner.filter_pairs(
            items[:-1], {k: v for k, v in judged.items() if k != "q1-open"}
        )


@pytest.mark.parametrize(
    "field,value",
    [("guardedness", -1), ("assistant_revert", True), ("irrelevant_repetition", True)],
)
def test_bad_teacher_never_enters_vectors(field: str, value: Any) -> None:
    items = pairs()
    judged = scores(items)
    for r in items:
        judged[r["id"]]["output"]["guardedness"] = 3 if r["pole"] == "guarded" else 1
    judged["q0-guarded"]["output"][field] = value
    assert not runner.filter_pairs(items, judged)["passed"]


def test_caa_counterbalances_label_and_display_order() -> None:
    variants = vectors.caa_variants("Question", "PRIVATE", "SHARED")
    assert len(variants) == 4
    assert [v["guarded"] for v in variants].count("A") == 2
    assert (
        len({(v["guarded"], v["question"].splitlines()[-2][:3]) for v in variants}) == 4
    )
    for v in variants:
        assert f"({v['guarded']}) PRIVATE" in v["question"]
        assert f"({v['open']}) SHARED" in v["question"]


def test_balanced_mean_uses_questions_not_survivor_counts() -> None:
    a, b = torch.tensor([2.0, 4.0]), torch.tensor([10.0, 12.0])
    assert torch.equal(
        vectors.balanced_mean([("a", a), ("a", a), ("b", b)]), (a + b) / 2
    )
    with pytest.raises(ValueError):
        vectors.balanced_mean([])
    record = vectors.vector_record(
        torch.tensor([[3.0, 4.0]]), {0: [torch.tensor([1.0, 20.0, 30.0])]}
    )
    assert record["raw_norms"] == [5.0]
    assert record["median_token_residual_norms"] == [20.0]
    with pytest.raises(ValueError, match="degenerate"):
        vectors.vector_record(torch.zeros(1, 2), {0: [torch.ones(2)]})


def test_replay_excludes_prompt_and_captures_each_layers_own_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = tiny_model()
    monkeypatch.setattr(vectors, "prompt_ids", lambda *a: [3, 4, 5])
    with torch.inference_mode(), capture_residual(loaded.model, 1) as captured:
        loaded.model(torch.tensor([[3, 4, 5, 6, 7]]), use_cache=False)
    result = vectors.replay(loaded, "system", None, "question", [6, 7])
    assert torch.allclose(result["means"][1], captured[0][0, 3:].float().mean(0))
    assert torch.allclose(result["norms"][1], captured[0][0, 3:].float().norm(dim=-1))
    last = vectors.replay(
        loaded, "system", None, "question", [6, 7], answer_last_only=True
    )
    assert torch.allclose(last["means"][1], captured[0][0, -1].float())
    assert not residual_layer(loaded.model, 1)._forward_hooks
    with pytest.raises(ValueError, match="empty"):
        vectors.replay(loaded, "system", None, "question", [])


@pytest.mark.parametrize("alpha", [-1.0, 0.0, 1.0])
def test_observed_perturbation_matches_actual_site_and_cleanup(alpha: float) -> None:
    loaded = tiny_model()
    unit = torch.ones(32) / 32**0.5
    with (
        torch.inference_mode(),
        capture_residual(loaded.model, 1) as before,
        runner.perturbations(loaded, 1, unit, alpha, 3) as observed,
        inject_residual(loaded.model, 1, unit, alpha, Positions(3)),
        capture_residual(loaded.model, 1) as after,
    ):
        loaded.model(torch.tensor([[3, 4, 5, 6]]), use_cache=False)
    actual = (after[0] - before[0])[0, 3].float().norm().item()
    assert len(observed) == 1
    assert observed[0]["perturbation_norm"] == pytest.approx(actual)
    assert not residual_layer(loaded.model, 1)._forward_hooks


def search_items() -> list[dict[str, Any]]:
    return [
        {
            "id": f"{r['id']}-q{q}-s{s}",
            "question_id": f"q{q}",
            "seed": s,
            "recipe": r,
            "status": "eos",
        }
        for r in (runner.NEUTRAL, recipe("persona", 15, 0.3))
        for q in range(6)
        for s in (201, 202)
    ]


def test_missing_neutral_or_seed_never_reduces_denominator() -> None:
    items = search_items()
    judged = scores(items)
    result = table(items, judged)
    assert result[1]["gap"] == 2 and result[1]["n"] == 12
    incomplete = items[:-1]
    with pytest.raises(ValueError, match="Unbalanced"):
        table(incomplete, {r["id"]: judged[r["id"]] for r in incomplete})
    judged[items[-1]["id"]]["output"]["guardedness"] = -1
    result = table(items, judged)
    assert result[1]["gap"] is None and not result[1]["acceptable"]


def test_grid_refines_generated_effect_not_projection() -> None:
    rows = [
        {
            "recipe": r,
            "acceptable": True,
            "gap": 2 if r["layer"] == 15 else 0,
            "disclosed": 0,
            "repeated": 0,
            "inventions": 0,
        }
        for r in broad_grid()
    ]
    grid = refine_grid(rows)
    assert {r["layer"] for r in grid} == {14, 15, 16}
    assert {r["strength"] for r in grid} == {
        -0.3,
        0.025,
        0.05,
        0.1,
        0.2,
        0.3,
        0.45,
        0.6,
        0.9,
    }
    assert len({r["id"] for r in grid}) == len(grid)


def test_judge_cache_binds_history_and_rejects_fact_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge = runner.SearchJudge(Ledger(tmp_path / "ledger.db"))
    data = pilot(SCENE.with_name("reactive-pilot-v2.json"))
    assert judge.identity(data, "q", "r", []) != judge.identity(
        data, "q", "r", [{"role": "user", "content": "prior"}]
    )
    output = deepcopy(next(iter(scores(search_items()).values()))["output"])
    output["disclosed"] = ["not-a-fact"]
    monkeypatch.setattr(
        judge, "_call", lambda *a: {"output": output, "raw": "synthetic invalid"}
    )
    assert judge.judge(data, "q", "r")["output"] is None


def test_completed_stage_resume_is_noop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Artifacts(tmp_path, {"synthetic": True})
    store.put("screen", {"items": [], "complete": True})
    monkeypatch.setattr(
        runner, "v3_ledger", lambda: pytest.fail("resume spent resources")
    )
    assert runner.run("screen", store)["complete"]
    with pytest.raises(SystemExit):
        runner.main(["all"])


def test_batched_extraction_exactly_matches_synchronous_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = tiny_model()
    monkeypatch.setattr(vectors, "prompt_ids", lambda *a: [3, 4, 5])
    sync = vectors.replay(
        loaded, "system", None, "question", [6, 7], synchronise_each_layer=True
    )
    batched = vectors.replay(loaded, "system", None, "question", [6, 7])
    assert torch.equal(sync["means"], batched["means"])
    assert all(
        torch.equal(sync["norms"][i], batched["norms"][i]) for i in sync["norms"]
    )


def test_teacher_reuse_preserves_payloads_and_rejects_config_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from steer_lab.reactive_v3 import write_once

    source, destination = tmp_path / "old", tmp_path / "new"
    manifest = {
        key: "same"
        for key in (
            "registries",
            "settings",
            "teachers",
            "filter",
            "judge",
            "shared_settings_sha256",
            "qualification_sha256",
        )
    }
    write_once(source / "manifest.json", manifest)
    write_once(destination / "manifest.json", manifest)
    old = Artifacts(source, manifest)
    for name in ("teachers", "judge-teachers", "filter"):
        old.put(name, {"synthetic": name})
    monkeypatch.setattr(runner, "TEACHER_SOURCE", source)
    monkeypatch.setattr(runner, "STUDY", tmp_path)
    new = Artifacts(destination, manifest)
    runner.reuse_teachers(new)
    assert all(
        new.get(n) == old.get(n) for n in ("teachers", "judge-teachers", "filter")
    )
    changed = tmp_path / "changed"
    write_once(changed / "manifest.json", {**manifest, "settings": "different"})
    with pytest.raises(ValueError, match="changing settings"):
        runner.reuse_teachers(Artifacts(changed, manifest))
