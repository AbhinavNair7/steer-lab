import copy
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from steer_lab import comparison as c
from steer_lab.comparison_budget import Budget, BudgetExpired, save
from steer_lab.comparison_spec import blocks, specification
from steer_lab.dials import digest
from steer_lab.tiny import tiny_model
from steer_lab.vectors import Direction


@pytest.fixture(scope="module")
def loaded() -> Any:
    torch.set_num_threads(1)
    return tiny_model()


def test_pairing_seed_order_and_balanced_arms() -> None:
    spec = specification("final")
    rows = blocks(spec)
    assert len(rows) == 24
    assert {r["seed"] for r in rows[:12]} == {17}
    assert {r["seed"] for r in rows[12:]} == {2027}
    assert all(r["arms"][0] == "neutral" for r in rows)
    assert len({r["id"] for r in rows}) == 24
    for pos in range(1, 4):
        assert [r["arms"][pos] for r in rows].count("internal") == 8
    assert len({q for s in spec["scenes"] for q in s["questions"]}) == 12
    assert all(len(s["facts"]) == 4 for s in spec["scenes"])


def test_prompts_parity_context_and_exact_draft_reuse(loaded: Any) -> None:
    spec = specification("final")
    b = blocks(spec)[0]
    neutral = c.prompt(loaded.tokenizer, spec, b, "neutral")
    assert c.prompt(loaded.tokenizer, spec, b, "internal") == neutral
    draft = [3, 4, 5, 12]
    rewrite, ids = c.prompt(loaded.tokenizer, spec, b, "rewrite", draft)
    _, empty = c.prompt(loaded.tokenizer, spec, b, "rewrite")
    assert len(ids) == len(empty) + len(draft)
    assert loaded.tokenizer.decode(draft) in rewrite
    for arm in ("neutral", "prompt", "internal", "rewrite"):
        text, _ = c.prompt(loaded.tokenizer, spec, b, arm, draft)
        assert b["question"] in text
        assert all(f in text for f in b["scene"]["facts"])
    spec["context_limit"] = 5
    with pytest.raises(ValueError, match="no truncation"):
        c.prompt(loaded.tokenizer, spec, b, "neutral")


def test_generation_fresh_seed_cache_clean_hooks_and_reread(
    loaded: Any, tmp_path: Path
) -> None:
    spec = specification("development")
    spec.update(layer=1)
    spec["sampling"]["limit"] = 8
    direction = Direction(torch.ones(32) / 32**0.5, 1, 0, 1, 1)
    b = blocks(spec)[0]
    budget = Budget(tmp_path / "budget.json")
    first = c.generate(loaded, direction, spec, b, "neutral", None, budget)
    internal = c.generate(loaded, direction, spec, b, "internal", None, budget)
    again = c.generate(loaded, direction, spec, b, "neutral", None, budget)
    assert first["status"] == internal["status"] == "complete"
    assert first["output_ids"] == again["output_ids"]
    assert first["reread_prompt_ids"] == internal["reread_prompt_ids"]
    assert not loaded.model.model.layers[1]._forward_hooks
    assert budget.data["used"] > 0
    assert len(budget.data["events"]) == 6


def test_failed_generation_retains_partial_tokens_and_cleans_hooks(
    loaded: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from steer_lab.generate import Token

    def broken(*args: Any, **kwargs: Any) -> Any:
        yield Token(3, None)
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(c, "tokens", broken)
    spec = specification("development")
    spec["layer"] = 1
    row = c.generate(
        loaded,
        Direction(torch.ones(32), 1, 0, 1, 1),
        spec,
        blocks(spec)[0],
        "internal",
        None,
        Budget(tmp_path / "budget.json"),
    )
    assert row["status"] == "error" and row["output_ids"] == [3]
    assert row["error"]["message"] == "synthetic failure"
    assert not loaded.model.model.layers[1]._forward_hooks


def test_budget_resume_error_and_hard_interruption(tmp_path: Path) -> None:
    path = tmp_path / "budget.json"
    budget = Budget(path)
    with pytest.raises(ValueError), budget.measure("failed"):
        raise ValueError("failure still costs time")
    used = budget.data["used"]
    assert used > 0
    assert Budget(path).data["used"] == used
    budget.data["active"] = {"label": "killed", "started": 1}
    save(path, budget.data)
    resumed = Budget(path)
    assert resumed.data["used"] == 3600
    with pytest.raises(BudgetExpired), resumed.measure("forbidden"):
        pytest.fail("must not run")
    with pytest.raises(ValueError, match="reset"):
        Budget(path, limit=7200)


def test_real_deadline_stops_operation(tmp_path: Path) -> None:
    import time

    budget = Budget(tmp_path / "budget.json", limit=0.02)
    with pytest.raises(BudgetExpired), budget.measure("bounded"):
        time.sleep(0.2)
    assert budget.data["used"] < 0.15
    assert "active" not in budget.data


def setup_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loaded: Any
) -> dict[str, Any]:
    spec = specification("development")
    spec["layer"] = 1
    spec["sampling"]["limit"] = 4
    source = tmp_path / "source.json"
    save(
        source,
        {
            "direction": {
                "unit": [1 / 32**0.5] * 32,
                "typical_size": 1,
                "neutral_mean": 0,
                "neutral_sd": 1,
            }
        },
    )
    monkeypatch.setattr(c, "SOURCE", source)
    monkeypatch.setattr(c, "specification", lambda phase: copy.deepcopy(spec))
    frozen = {
        **spec,
        "source_sha256": c.file_hash(source),
        "vector_sha256": "test",
        "model_files": {},
        "tokenizer_sha256": {},
    }
    manifest: dict[str, Any] = {"spec": frozen}
    manifest["sha256"] = digest(manifest)
    save(tmp_path / "development-manifest.json", manifest)
    monkeypatch.setattr(
        c, "hf_hub_download", lambda *args, **kwargs: str(tmp_path / "config.json")
    )
    monkeypatch.setattr(c, "load", lambda *args, **kwargs: loaded)
    return manifest


def test_resume_does_not_regenerate_and_rewrite_uses_saved_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loaded: Any
) -> None:
    setup_run(tmp_path, monkeypatch, loaded)
    first = c.run(tmp_path, "development")
    assert first["status"] == "complete"
    rows = list(first["records"].values())
    assert rows[-1]["draft_ids"] == rows[0]["output_ids"]
    assert (
        rows[-1]["complete_pipeline_tokens"]
        == rows[-1]["output_tokens"] + rows[0]["output_tokens"]
    )
    used = json.loads((tmp_path / "budget.json").read_text())["used"]
    monkeypatch.setattr(
        c, "load", lambda *a, **kw: pytest.fail("completed resume must not load")
    )
    assert c.run(tmp_path, "development") == first
    assert json.loads((tmp_path / "budget.json").read_text())["used"] == used


def test_failed_neutral_prevents_hidden_rewrite_and_no_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loaded: Any
) -> None:
    setup_run(tmp_path, monkeypatch, loaded)
    real = c.generate

    def generate(*args: Any, **kwargs: Any) -> dict[str, Any]:
        row = real(*args, **kwargs)
        if row["arm"] == "neutral":
            row["status"] = "error"
        return row

    monkeypatch.setattr(c, "generate", generate)
    state = c.run(tmp_path, "development")
    assert state["status"] == "partial"
    assert list(state["records"].values())[-1]["status"] == "dependency_failed"
    monkeypatch.setattr(
        c, "load", lambda *a, **kw: pytest.fail("failure is retained, not retried")
    )
    assert c.run(tmp_path, "development") == state


def test_modified_manifest_or_result_identity_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loaded: Any
) -> None:
    manifest = setup_run(tmp_path, monkeypatch, loaded)
    save(tmp_path / "development-results.json", {"manifest_sha256": "wrong"})
    with pytest.raises(ValueError, match="different manifest"):
        c.run(tmp_path, "development")
    manifest["spec"]["strength"] = 0.5
    save(tmp_path / "development-manifest.json", manifest)
    with pytest.raises(ValueError, match="manifest changed"):
        c.run(tmp_path, "development")


def test_missing_budget_cannot_reset_an_existing_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loaded: Any
) -> None:
    setup_run(tmp_path, monkeypatch, loaded)
    c.run(tmp_path, "development")
    (tmp_path / "budget.json").unlink()
    with pytest.raises(ValueError, match="refusing to reset"):
        c.run(tmp_path, "development")


def test_partial_cli_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(c, "run", lambda *args: {"status": "partial", "records": {}})
    with pytest.raises(SystemExit) as exc:
        c.command(tmp_path, "final", "run")
    assert exc.value.code == 2
    assert "partial: 0 retained records" in capsys.readouterr().out


def test_blind_export_contains_only_shuffled_text_context(tmp_path: Path) -> None:
    b = blocks(specification("final"))[0]
    save(tmp_path / "final-manifest.json", {"spec": specification("final")})
    save(
        tmp_path / "final-results.json",
        {
            "records": {
                "a": {
                    "block": b["id"],
                    "blind_id": "z-random",
                    "text": "I feel worried",
                    "arm": "internal",
                    "seed": 17,
                },
                "b": {
                    "block": b["id"],
                    "blind_id": "a-random",
                    "text": "I feel calm",
                    "arm": "neutral",
                    "seed": 17,
                },
            }
        },
    )
    c.export_blind(tmp_path)
    blind = json.loads((tmp_path / "blind-input.json").read_text())
    assert [r["id"] for r in blind["outputs"]] == ["a-random", "z-random"]
    assert all(set(r) == {"id", "scene", "question", "text"} for r in blind["outputs"])


def test_resume_recovers_status_after_final_record_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loaded: Any
) -> None:
    setup_run(tmp_path, monkeypatch, loaded)
    state = c.run(tmp_path, "development")
    state["status"] = "partial"
    save(tmp_path / "development-results.json", state)
    budget_before = (tmp_path / "budget.json").read_bytes()
    monkeypatch.setattr(
        c, "load", lambda *a, **kw: pytest.fail("recovery must not load")
    )
    recovered = c.run(tmp_path, "development")
    assert recovered["status"] == "complete"
    assert (
        json.loads((tmp_path / "development-results.json").read_text())["status"]
        == "complete"
    )
    assert (tmp_path / "budget.json").read_bytes() == budget_before
    saved = (tmp_path / "development-results.json").read_bytes()
    c.run(tmp_path, "development")
    assert (tmp_path / "development-results.json").read_bytes() == saved
