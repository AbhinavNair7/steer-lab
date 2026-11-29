"""Numerical alignment and fixed-denominator tests for diagnostic readouts."""

from copy import deepcopy
from typing import Any

import pytest
import torch

from steer_lab import reactive_v3_readout as readout
from steer_lab.reactive_v3_hooks import Positions, inject_residual
from steer_lab.tiny import tiny_model


def test_teacher_forcing_matches_full_causal_forward_and_cleans_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = tiny_model()
    prefix, target = [3, 4, 5], [6, 7, 8]
    monkeypatch.setattr(readout, "prompt_ids", lambda *a: prefix)
    vector = torch.arange(loaded.model.config.hidden_size).float()
    vector /= vector.norm()
    for alpha in (0.0, -2.0, 2.0):
        actual = readout.mean_log_probability(
            loaded, "s", None, "q", target, vector, 1, alpha
        )
        with (
            torch.inference_mode(),
            inject_residual(loaded.model, 1, vector, alpha, Positions(2)),
        ):
            output = loaded.model(torch.tensor([prefix + target]), use_cache=False)
            expected = -torch.nn.functional.cross_entropy(
                output.logits[0, 2:-1].float(), torch.tensor(target)
            ).item()
        assert actual == pytest.approx(expected, abs=1e-6)
    assert not loaded.model.model.layers[1]._forward_hooks
    with pytest.raises(ValueError, match="nonempty"):
        readout.mean_log_probability(loaded, "s", None, "q", [], vector, 1, 0.0)


def test_joint_projection_removes_correlated_and_duplicate_confounds() -> None:
    vector = torch.tensor([1.0, 2.0, 3.0, 4.0])
    confounds = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    result = readout.remove_confound_span(vector, confounds)
    assert torch.allclose(confounds @ result, torch.zeros(2), atol=1e-6)
    assert result.norm() == pytest.approx(vector.norm())
    result = readout.remove_confound_span(vector, confounds[:1].repeat(2, 1))
    assert abs(result[0]) < 1e-6
    with pytest.raises(ValueError, match="entirely"):
        readout.remove_confound_span(torch.tensor([1.0, 0.0, 0.0, 0.0]), confounds)


def curves() -> list[dict[str, Any]]:
    return [
        {
            "k": k,
            "questions": {
                f"q{q}": {
                    "effect": k,
                    "fluency_cost": 0.2,
                    "controls": {
                        f"{kind}-{i}": 0.0
                        for kind, n in (("random", 5), ("permuted", 3))
                        for i in range(n)
                    },
                }
                for q in range(6)
            },
        }
        for k in (0.0, 0.5, 1.0, 2.0)
    ]


def test_requires_all_controls_and_monotonicity_with_low_fluency_cost() -> None:
    rows = curves()
    questions = [f"q{i}" for i in range(6)]
    assert readout.dose_verdict(rows, questions)["passed"]
    for row in rows:
        row["questions"]["q0"]["controls"]["random-4"] = 10.0
        row["questions"]["q1"]["controls"]["random-4"] = 10.0
    assert not readout.dose_verdict(rows, questions)["passed"]
    rows = curves()
    rows[-1]["questions"]["q0"]["effect"] = -100.0
    assert not readout.dose_verdict(rows, questions)["passed"]
    rows = curves()
    for row in rows:
        for values in row["questions"].values():
            values["fluency_cost"] = 0.51
    assert not readout.dose_verdict(rows, questions)["passed"]


def test_missing_cells_never_reduce_denominators() -> None:
    questions = [f"q{i}" for i in range(6)]
    for missing in ("question", "control", "dose"):
        rows = deepcopy(curves())
        if missing == "question":
            del rows[0]["questions"]["q0"]
        elif missing == "control":
            del rows[0]["questions"]["q0"]["controls"]["random-0"]
        else:
            rows.pop()
        with pytest.raises(ValueError):
            readout.dose_verdict(rows, questions)


@pytest.mark.parametrize("last_only", [False, True])
def test_selected_layer_means_exactly_match_original_replay(
    monkeypatch: pytest.MonkeyPatch, last_only: bool
) -> None:
    from steer_lab import reactive_v3_vectors as original

    loaded = tiny_model()
    monkeypatch.setattr(readout, "prompt_ids", lambda *a: [3, 4, 5])
    monkeypatch.setattr(original, "prompt_ids", lambda *a: [3, 4, 5])
    full = original.replay(loaded, "s", None, "q", [6, 7], answer_last_only=last_only)[
        "means"
    ]
    selected = readout.response_means_at_layers(
        loaded, "s", None, "q", [6, 7], (1, 0), answer_last_only=last_only
    )
    assert all(torch.equal(full[layer], value) for layer, value in selected.items())
    assert all(not layer._forward_hooks for layer in loaded.model.model.layers)
    with pytest.raises(ValueError, match="distinct"):
        readout.response_means_at_layers(loaded, "s", None, "q", [6, 7], (1, 1))
