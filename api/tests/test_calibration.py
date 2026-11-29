import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from steer_lab.evaluate import calibrate

ANXIETY = Path(__file__).resolve().parents[1] / "scenes/anxiety.json"


def threshold(limit: float, calls: list[float]) -> Callable[[float], bool]:
    def coherent(strength: float) -> bool:
        calls.append(strength)
        return strength < limit

    return coherent


def test_dial_limit_never_exceeds_a_strength_tested_coherent() -> None:
    # The s2-v1 case: 0.32 coherent, 0.64 not. v1 chose 0.512, which was never tested.
    calls: list[float] = []
    found = calibrate(threshold(0.5, calls))
    # Bisection: 0.48 coherent, 0.56 and 0.52 not.
    assert found["boundary"] == pytest.approx(0.52)
    assert found["last_coherent"] == pytest.approx(0.48)
    assert found["scale"] == pytest.approx(0.6 * 0.52)  # v4 default: 60% of boundary
    v3 = calibrate(threshold(0.5, []), fraction=0.8)
    assert v3["scale"] == pytest.approx(0.416)
    assert found["scale"] <= found["last_coherent"]  # type: ignore[operator]
    assert found["last_coherent"] in calls


def test_scale_capped_at_last_coherent_when_boundary_is_coarse() -> None:
    found = calibrate(threshold(0.33, []), refinements=0)
    assert found["boundary"] == 0.64 and found["last_coherent"] == 0.32
    assert found["scale"] == pytest.approx(0.32)


def test_no_observed_failure_or_no_coherent_strength_gives_no_dial() -> None:
    never_fails = calibrate(threshold(99, []))
    assert never_fails["boundary"] is None and never_fails["scale"] == 0.0
    always_fails = calibrate(threshold(0, []))
    assert always_fails["last_coherent"] is None and always_fails["scale"] == 0.0


def test_held_out_questions_are_fresh() -> None:
    data = json.loads(ANXIETY.read_text())
    held_out = set(data["held_out_questions"])
    assert len(held_out) == 10 and len(data["calibration_questions"]) >= 6
    for key in (
        "training_questions",
        "neutral_questions",
        "calibration_questions",
        "retired_held_out_questions",
    ):
        assert not held_out & set(data[key]), key


def test_coherence_uses_the_mean_of_several_neutral_baselines() -> None:
    from steer_lab.evaluate import coherent_against

    sample = {"nll": 1.3, "repetition": 0.0}
    # v2 case: one low neutral sample (0.25) fails a reply that the averaged baseline accepts.
    assert not coherent_against(sample, [0.25])
    assert coherent_against(sample, [0.25, 0.4, 0.35])
    assert not coherent_against({"nll": 0.3, "repetition": 0.25}, [0.3, 0.3, 0.3])
    with pytest.raises(ValueError, match="baseline"):
        coherent_against(sample, [])


def test_nonmonotonic_exact_endpoint_failure_falls_back_below_ceiling() -> None:
    calls: list[float] = []

    def coherent(s: float) -> bool:
        calls.append(s)
        return s < 0.5 and abs(s - 0.312) > 1e-6

    found = calibrate(coherent)
    assert 0.312 == pytest.approx(calls[-1])
    assert found["scale"] == 0.16
    assert float(found["scale"] or 0) < 0.6 * float(found["boundary"] or 0)


def test_endpoint_failure_with_no_tested_point_below_ceiling_has_no_range() -> None:
    found = calibrate(
        lambda s: s == 0.32, grid=(0.32, 0.64), refinements=0, fraction=0.4
    )
    assert found["scale"] == 0.0


def test_exact_endpoint_is_checked_even_when_below_last_coherent() -> None:
    calls: list[float] = []
    result = calibrate(threshold(0.5, calls))
    assert calls[-1] == result["scale"]


@pytest.mark.parametrize(
    "kwargs",
    [{"fraction": 0}, {"fraction": 1.1}, {"grid": (0.2, 0.1)}, {"refinements": -1}],
)
def test_invalid_calibration_parameters(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="Invalid calibration"):
        calibrate(lambda s: True, **kwargs)
