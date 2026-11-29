"""Teacher-forced diagnostic readout and fixed-denominator dose comparisons."""

from contextlib import ExitStack
from typing import Any

import torch

from .model import LoadedModel
from .reactive_v3_hooks import Positions, inject_residual, residual_layer
from .reactive_v3_runtime import prompt_ids


def mean_log_probability(
    loaded: LoadedModel,
    system: str,
    note: str | None,
    question: str,
    tokens: list[int],
    vector: torch.Tensor,
    layer: int,
    alpha: float,
) -> float:
    """Fresh prefill; intervene at predictors, including the final prompt position.

    Limit the output head to answer predictors: prompt vocabulary logits have no
    role in this measurement and otherwise dominate memory on the 16 GB machine.
    """
    if not tokens:
        raise ValueError("A nonempty target reply is required")
    prefix = prompt_ids(loaded, system, [], question, note)
    if len(prefix) + len(tokens) > 8192:
        raise ValueError("Readout exceeds context; no truncation")
    ids = torch.tensor([prefix + tokens[:-1]], device=loaded.device)
    with (
        torch.inference_mode(),
        inject_residual(loaded.model, layer, vector, alpha, Positions(len(prefix) - 1)),
    ):
        output = loaded.model(ids, use_cache=False, logits_to_keep=len(tokens))
        logits = output.logits[0].float()
        if logits.shape[0] != len(tokens):
            raise ValueError("Model returned the wrong predictor span")
        value = -torch.nn.functional.cross_entropy(
            logits, torch.tensor(tokens, device=loaded.device)
        )
        if not bool(torch.isfinite(value)):
            raise ValueError("Non-finite teacher-forced likelihood")
        return float(value)


def response_means_at_layers(
    loaded: LoadedModel,
    system: str,
    note: str | None,
    question: str,
    tokens: list[int],
    layers: tuple[int, ...],
    *,
    answer_last_only: bool = False,
) -> dict[int, torch.Tensor]:
    """Same response means as chunk 3, without reducing 36 unused layer outputs."""
    if not tokens or not layers or len(set(layers)) != len(layers):
        raise ValueError("Nonempty response and distinct layers required")
    prefix = prompt_ids(loaded, system, [], question, note)
    ids = prefix + tokens
    if len(ids) > 8192:
        raise ValueError("Extraction exceeds context; no truncation")
    start = len(ids) - 1 if answer_last_only else len(prefix)
    means: dict[int, torch.Tensor] = {}

    def capture(layer: int) -> Any:
        def hook(module: Any, args: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            means[layer] = hidden[0, start:].detach().float().mean(0)

        return hook

    with ExitStack() as stack, torch.inference_mode():
        for layer in layers:
            handle = residual_layer(loaded.model, layer).register_forward_hook(
                capture(layer)
            )
            stack.callback(handle.remove)
        loaded.model(
            torch.tensor([ids], device=loaded.device), use_cache=False, logits_to_keep=1
        )
    return {layer: means[layer].cpu() for layer in layers}


def remove_confound_span(vector: torch.Tensor, confounds: torch.Tensor) -> torch.Tensor:
    """Project out the joint span; sequential subtraction fails for correlated axes."""
    if vector.ndim != 1 or confounds.ndim != 2 or confounds.shape[1] != vector.numel():
        raise ValueError("Confound dimensions do not match")
    if not bool(torch.isfinite(vector).all() and torch.isfinite(confounds).all()):
        raise ValueError("Non-finite vector")
    _, singular, vh = torch.linalg.svd(confounds.double(), full_matrices=False)
    basis = vh[singular > singular.max() * 1e-8]
    original = vector.double()
    remaining = original - basis.T @ (basis @ original)
    if remaining.norm() < original.norm() * 1e-8:
        raise ValueError("Vector lies entirely in confound span")
    return (remaining / remaining.norm() * original.norm()).to(vector.dtype)


def dose_verdict(curves: list[dict[str, Any]], questions: list[str]) -> dict[str, Any]:
    """Every comparison uses all six fixed questions and all eight controls."""
    if len(questions) != 6 or len(set(questions)) != 6:
        raise ValueError("Exactly six distinct questions required")
    expected_controls = {f"random-{i}" for i in range(5)} | {
        f"permuted-{i}" for i in range(3)
    }
    by_dose = {float(r["k"]): r for r in curves}
    if len(by_dose) != len(curves) or not {0.5, 1.0, 2.0} <= set(by_dose):
        raise ValueError("Missing or duplicate dose points")
    for row in curves:
        if set(row["questions"]) != set(questions):
            raise ValueError("Incomplete question grid")
        for values in row["questions"].values():
            if set(values["controls"]) != expected_controls:
                raise ValueError("Incomplete control grid")
            numbers = [
                values["effect"],
                values["fluency_cost"],
                *values["controls"].values(),
            ]
            if not all(torch.isfinite(torch.tensor(float(n))).item() for n in numbers):
                raise ValueError("Non-finite dose curve")
    means = {
        k: sum(v["effect"] for v in row["questions"].values()) / 6
        for k, row in by_dose.items()
    }
    monotonic = means[0.5] < means[1.0] < means[2.0]
    settings = []
    for k in (0.5, 1.0, 2.0):
        row = by_dose[k]
        higher = sum(
            v["effect"] > max(v["controls"].values()) for v in row["questions"].values()
        )
        cost = sum(v["fluency_cost"] for v in row["questions"].values()) / 6
        settings.append(
            {
                "k": k,
                "effect": means[k],
                "beats_all_controls_questions": higher,
                "fluency_cost": cost,
                "monotonic": monotonic,
                "passed": higher >= 5 and monotonic and cost <= 0.5,
            }
        )
    return {"passed": any(s["passed"] for s in settings), "settings": settings}
