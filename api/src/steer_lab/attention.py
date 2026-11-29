"""Real attention aggregation and bounded pre-softmax emphasis."""

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import torch


def aggregate_attention(
    arrays: Sequence[torch.Tensor], key_length: int
) -> torch.Tensor:
    if not arrays:
        raise ValueError("No attention captured")
    rows = []
    for array in arrays:
        if array is None:
            raise ValueError("A selected layer did not return attention")
        row = array[0, :, -1, :].float().mean(0)
        if len(row) > key_length:
            raise ValueError("Attention extends beyond known token history")
        # Sliding caches retain the most recent keys. Missing older positions have zero mass.
        if len(row) < key_length:
            row = torch.nn.functional.pad(row, (key_length - len(row), 0))
        rows.append(row)
    return torch.stack(rows).mean(0)


def line_shares(
    weights: torch.Tensor, spans: dict[str, list[int]], special_positions: set[int]
) -> dict[str, float]:
    values = weights.detach().float().cpu().clone()
    if (
        values.ndim != 1
        or not bool(torch.isfinite(values).all())
        or bool((values < 0).any())
    ):
        raise ValueError("Attention must be a finite non-negative vector")
    for position in special_positions:
        if 0 <= position < len(values):
            values[position] = 0
    total = float(values.sum())
    if total <= 0:
        raise ValueError("No non-special attention mass")
    used: set[int] = set()
    result: dict[str, float] = {}
    for key, positions in spans.items():
        valid = [p for p in positions if 0 <= p < len(values)]
        if used.intersection(valid) or len(valid) != len(set(valid)):
            raise ValueError("Line spans overlap")
        used.update(valid)
        result[key] = float(values[valid].sum()) / total
    result["unassigned"] = max(0.0, 1.0 - sum(result.values()))
    return result


@contextmanager
def emphasis(
    layers: Sequence[Any], positions: list[int], weight: float
) -> Iterator[None]:
    if not 0.25 <= weight <= 4:
        raise ValueError("Emphasis weight must be between 0.25 and 4")

    def bias(
        module: Any, args: Any, kwargs: dict[str, Any]
    ) -> tuple[Any, dict[str, Any]]:
        mask = kwargs.get("attention_mask")
        if mask is None or mask.ndim != 4:
            raise ValueError(
                "Emphasis requires an explicit additive causal attention mask"
            )
        changed = mask.clone()
        valid = [p for p in positions if 0 <= p < changed.shape[-1]]
        changed[..., valid] += math.log(weight)
        return args, {**kwargs, "attention_mask": changed}

    handles = [
        layer.self_attn.register_forward_pre_hook(bias, with_kwargs=True)
        for layer in layers
    ]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
