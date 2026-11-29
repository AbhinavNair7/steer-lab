import pytest
import torch

from steer_lab.model import layer_stack
from steer_lab.probe import read
from steer_lab.reading_gate import overlap
from steer_lab.steer import steering
from steer_lab.tiny import tiny_model


def test_clean_reread_matches_zero_steered_live_activations() -> None:
    loaded = tiny_model()
    layer = layer_stack(loaded.model)[1]
    ids = torch.tensor([[3, 4, 5, 6, 7]])
    captured: list[torch.Tensor] = []
    with steering(layer, torch.ones(32), 0):
        handle = layer.register_forward_hook(
            lambda module, args, output: captured.append(output.detach())
        )
        with torch.inference_mode():
            loaded.model(ids)
        handle.remove()
    actual, nll = read(loaded.model, layer, ids, 2)
    torch.testing.assert_close(actual, captured[0][0, 2:].mean(0))
    assert nll > 0


def test_distribution_overlap_reports_full_and_disjoint_overlap() -> None:
    assert overlap([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert overlap([-3.0, -2.0], [2.0, 3.0]) == 0
    assert overlap([], [1.0]) == 1.0
