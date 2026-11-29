import pytest
import torch

from steer_lab.vectors import direction_from_samples


def test_direction_building_is_deterministic_and_signed() -> None:
    negative = torch.tensor([[1.0, 0.0], [2.0, 0.0]])
    positive = negative + torch.tensor([0.0, 2.0])
    neutral = torch.tensor([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
    first = direction_from_samples(negative, positive, neutral, 2)
    second = direction_from_samples(negative, positive, neutral, 2)
    assert torch.equal(first.unit, second.unit)
    assert first.zscore(positive.mean(0)) > first.zscore(negative.mean(0))
    assert first.unit.norm() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="zero length"):
        direction_from_samples(negative, negative, neutral, 2)
