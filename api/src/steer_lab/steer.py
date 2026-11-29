"""Residual-stream addition with scoped hook lifetimes."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch


@contextmanager
def steering(
    layer: Any, direction: torch.Tensor | None, amount: float, start_position: int = 0
) -> Iterator[None]:
    seen = 0

    def add(module: Any, args: Any, output: Any) -> Any:
        nonlocal seen
        hidden = output[0] if isinstance(output, tuple) else output
        start = max(0, start_position - seen)
        seen += hidden.shape[1]
        if direction is None or amount == 0 or start >= hidden.shape[1]:
            return output
        changed = hidden.clone()
        changed[:, start:, :] += amount * direction.to(hidden.device, hidden.dtype)
        return (changed, *output[1:]) if isinstance(output, tuple) else changed

    hook = layer.register_forward_hook(add)
    try:
        yield
    finally:
        hook.remove()
