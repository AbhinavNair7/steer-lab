"""Omitting later layers must preserve means and clean up hooks, including errors."""

import pytest
import torch

from steer_lab import reactive_v3_extract_prefix as prefix
from steer_lab import reactive_v3_readout as reference
from steer_lab.tiny import tiny_model


@pytest.mark.parametrize("last_only", [False, True])
def test_prefix_exact_and_does_not_run_later_blocks(
    monkeypatch: pytest.MonkeyPatch, last_only: bool
) -> None:
    loaded = tiny_model()
    monkeypatch.setattr(prefix, "prompt_ids", lambda *a: [3, 4, 5])
    monkeypatch.setattr(reference, "prompt_ids", lambda *a: [3, 4, 5])
    expected = reference.response_means_at_layers(
        loaded, "s", None, "q", [6, 7], (0,), answer_last_only=last_only
    )
    later = []
    handle = loaded.model.model.layers[1].register_forward_hook(
        lambda *a: later.append(True)
    )
    try:
        actual = prefix.prefix_means(
            loaded, "s", None, "q", [6, 7], (0,), answer_last_only=last_only
        )
    finally:
        handle.remove()
    assert torch.equal(expected[0], actual[0])
    assert not later
    assert all(not block._forward_hooks for block in loaded.model.model.layers)
