"""Execution scheduling preserves the complete original likelihood grid."""

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from steer_lab import reactive_v3_dose as dose
from steer_lab import reactive_v3_execution as execution
from steer_lab.reactive_v3_chunk2 import Artifacts


def test_allocator_wrapper_restores_after_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = []

    def fail(*args: Any, **kwargs: Any) -> None:
        raise ValueError("bad forward")

    module = SimpleNamespace(response_means_at_layers=fail)
    monkeypatch.setattr(
        execution, "release_unused", lambda loaded: events.append(loaded)
    )
    with pytest.raises(ValueError), execution.bounded_allocator(module):
        module.response_means_at_layers("model")
    assert events == ["model"]
    assert module.response_means_at_layers is fail


@pytest.mark.parametrize("mismatch", [False, True])
def test_complete_grid_or_abort_without_accepting_bad_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mismatch: bool
) -> None:
    manifest: dict[str, Any] = {"test": True}
    store = Artifacts(tmp_path / "d2", manifest)
    extension = Artifacts(tmp_path / "execution", {"extension": True})
    settings = {
        "recipe": {"layer": 2, "strength": 0.7},
        "median_token_norm": 10.0,
        "raw_norm": 2.0,
        "directions": {"real": [1.0, 0.0], "random": [0.0, 1.0]},
    }
    store.put("controls", {"methods": {"persona": settings}})
    items = [
        {"id": "a", "clinician": "q", "ids": [3, 4]},
        {"id": "b", "clinician": "q", "ids": [3, 4]},
    ]
    probe = tmp_path / "readout-probe-b4"
    probe.mkdir()
    (probe / "result.json").write_text(
        json.dumps({"passed": True, "records": [{}] * 6})
    )
    monkeypatch.setattr(execution, "DIRECTORY", tmp_path)
    monkeypatch.setattr(dose, "targets", lambda store: items)
    monkeypatch.setattr(execution, "load_model", lambda *a: "model")
    monkeypatch.setattr(execution, "prompts", lambda *a: ("s", "n"))
    monkeypatch.setattr(execution, "release_unused", lambda *a: None)
    monkeypatch.setattr(execution, "usage", lambda *a: {})
    monkeypatch.setattr(execution, "prepare_states", lambda *a: {"zero": -1.0})
    batches = []

    def tail(*args: Any) -> list[float]:
        vectors, alphas = args[-2:]
        assert len(vectors) == len(alphas) == 4
        batches.append(alphas)
        return [-1.0 + a * float(v[0]) for a, v in zip(alphas, vectors, strict=True)]

    monkeypatch.setattr(execution, "tail_probabilities", tail)
    monkeypatch.setattr(
        execution,
        "mean_log_probability",
        lambda *a: -1.0 + a[-1] * float(a[-3][0]) + (0.1 if mismatch else 0.0),
    )

    @contextmanager
    def local(*args: Any) -> Any:
        yield 0.0

    ledger = SimpleNamespace(local=local)
    if mismatch:
        with pytest.raises(ValueError, match="equivalence failed"):
            execution.batched_curves(store, ledger, extension)  # type: ignore[arg-type]
        assert not list((tmp_path / "d2/likelihoods/persona-real-k-2").glob("*.json"))
        assert extension.get("canaries/a-persona")["passed"] is False  # type: ignore[index]
        return
    result = execution.batched_curves(store, ledger, extension)  # type: ignore[arg-type]
    assert len(result["measurements"]) == 18
    assert extension.get("duplicates/b")["source_id"] == "a"  # type: ignore[index]
    for row in result["measurements"].values():
        assert row["probabilities"]["a"] == row["probabilities"]["b"]
        assert row["alpha"] == row["k"] * 2
        assert row["probabilities"]["a"] == -1.0 + (
            row["alpha"] if row["direction"] == "real" else 0.0
        )
    count = len(batches)
    second = execution.batched_curves(store, ledger, extension)  # type: ignore[arg-type]
    assert second == result
    assert len(batches) == count
