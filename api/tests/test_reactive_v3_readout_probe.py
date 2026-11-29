"""Full-sequence tail replay must match independent full-model interventions."""

from typing import Any

import pytest
import torch

from steer_lab import reactive_v3_readout as reference
from steer_lab import reactive_v3_readout_probe as probe
from steer_lab.tiny import tiny_model


@pytest.mark.parametrize("batch", [1, 4, 8])
def test_full_sequence_tail_matches_full_model(
    monkeypatch: pytest.MonkeyPatch, batch: int
) -> None:
    loaded = tiny_model()
    monkeypatch.setattr(probe, "prompt_ids", lambda *a: [3, 4, 5])
    monkeypatch.setattr(reference, "prompt_ids", lambda *a: [3, 4, 5])
    prepared = probe.prepare_states(loaded, "s", None, "q", [6, 7, 8], (0, 1))
    for layer in (0, 1):
        vectors = [
            torch.randn(
                loaded.model.config.hidden_size,
                generator=torch.Generator().manual_seed(i),
            )
            for i in range(batch)
        ]
        vectors = [v / v.norm() for v in vectors]
        alphas = [float(i - 1) for i in range(batch)]
        expected = [
            reference.mean_log_probability(
                loaded, "s", None, "q", [6, 7, 8], v, layer, a
            )
            for v, a in zip(vectors, alphas, strict=True)
        ]
        actual = probe.tail_probabilities(loaded, prepared, layer, vectors, alphas)
        assert actual == pytest.approx(expected, abs=1e-6)
    assert all(not block._forward_hooks for block in loaded.model.model.layers)
    assert not loaded.model.model.layers[0]._forward_hooks_with_kwargs


def test_invalid_batch_rejected_and_state_not_modified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = tiny_model()
    monkeypatch.setattr(probe, "prompt_ids", lambda *a: [3, 4, 5])
    prepared: dict[str, Any] = probe.prepare_states(
        loaded, "s", None, "q", [6, 7], (0,)
    )
    before = prepared["states"][0]["hidden"].clone()
    v = torch.ones(loaded.model.config.hidden_size)
    with pytest.raises(ValueError):
        probe.tail_probabilities(loaded, prepared, 0, [v], [float("nan")])
    probe.tail_probabilities(loaded, prepared, 0, [v], [2.0])
    assert torch.equal(before, prepared["states"][0]["hidden"])
