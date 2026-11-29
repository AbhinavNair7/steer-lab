import pytest
import torch

from steer_lab.attention import aggregate_attention


def test_sliding_attention_is_aligned_to_recent_tokens_not_start() -> None:
    global_weights = torch.full((1, 2, 1, 5), 0.2)
    window_weights = torch.full((1, 2, 1, 2), 0.5)
    actual = aggregate_attention([global_weights, window_weights], 5)
    torch.testing.assert_close(actual, torch.tensor([0.1, 0.1, 0.1, 0.35, 0.35]))
    window_only = aggregate_attention([window_weights], 5)
    torch.testing.assert_close(window_only, torch.tensor([0.0, 0.0, 0.0, 0.5, 0.5]))
    with pytest.raises(ValueError, match="beyond"):
        aggregate_attention([global_weights], 4)
