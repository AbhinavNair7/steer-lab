"""V3 residual-output instrumentation; absolute token masks and clean-prefix policy.

Layer numbers are zero-based decoder indices, not hidden_states tuple indices.
A residual output is after the decoder block, before the next block/final norm.
"""

import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch

from .model import layer_stack
from .reactive import common_prefix


@dataclass(frozen=True)
class Positions:
    """Half-open absolute ranges, plus all positions from generation_start on.

    generation_start is the final prompt position predicting the first reply token.
    Doctor spans are supplied by the caller after tokenisation, never string search.
    """

    generation_start: int
    ranges: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        if self.generation_start < 0 or any(a < 0 or b <= a for a, b in self.ranges):
            raise ValueError("Invalid absolute token positions")

    @property
    def earliest(self) -> int:
        return min([self.generation_start, *(a for a, _ in self.ranges)])

    def mask(self, offset: int, length: int, device: torch.device) -> torch.Tensor:
        if offset < 0 or length < 0:
            raise ValueError("Invalid token offset/length")
        positions = torch.arange(offset, offset + length, device=device)
        selected = positions >= self.generation_start
        for start, end in self.ranges:
            selected |= (positions >= start) & (positions < end)
        return selected


def residual_layer(model: Any, layer: int) -> Any:
    stack = layer_stack(model)
    if not 0 <= layer < len(stack):
        raise ValueError("Invalid zero-based residual layer")
    return stack[layer]


@contextmanager
def capture_residual(model: Any, layer: int) -> Iterator[list[torch.Tensor]]:
    rows: list[torch.Tensor] = []

    def capture(module: Any, args: Any, output: Any) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        rows.append(hidden.detach().clone())

    handle = residual_layer(model, layer).register_forward_hook(capture)
    try:
        yield rows
    finally:
        handle.remove()


@contextmanager
def inject_residual(
    model: Any,
    layer: int,
    vector: torch.Tensor,
    alpha: float,
    positions: Positions,
    *,
    offset: int = 0,
) -> Iterator[None]:
    """Add alpha * vector at exactly the selected outputs; no projection gate.

    Callers scale each layer's unit vector using its own measured token norm.
    The hook advances its absolute offset for each prefill/decode invocation.
    """
    if (
        not math.isfinite(alpha)
        or offset < 0
        or vector.ndim != 1
        or not bool(torch.isfinite(vector).all())
    ):
        raise ValueError("Invalid residual intervention")
    seen = offset

    def add(module: Any, args: Any, output: Any) -> Any:
        nonlocal seen
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[-1] != vector.numel():
            raise ValueError("Vector width differs from residual width")
        mask = positions.mask(seen, hidden.shape[1], hidden.device)
        seen += hidden.shape[1]
        if alpha == 0 or not bool(mask.any()):
            return output
        changed = hidden.clone()
        changed[:, mask, :] += alpha * vector.to(hidden.device, hidden.dtype)
        return (changed, *output[1:]) if isinstance(output, tuple) else changed

    handle = residual_layer(model, layer).register_forward_hook(add)
    try:
        yield
    finally:
        handle.remove()


def clean_prefix_length(
    previous: list[int],
    current: list[int],
    *,
    previous_positions: Positions | None,
    current_positions: Positions | None,
) -> int:
    """Discard from the earliest old/new intervention or changed token.

    Only clean re-encoding is implemented. Retained steered caches and re-steering
    history are different experimental policies, to be implemented in chunk 4.
    """
    if not current:
        raise ValueError("Cannot prefill an empty prompt")
    bounds = [common_prefix(previous, current), len(current) - 1]
    bounds.extend(p.earliest for p in (previous_positions, current_positions) if p)
    return min(bounds)
