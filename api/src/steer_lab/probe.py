"""Clean re-reading: caller must leave steering/emphasis contexts first."""

from typing import Any

import torch


def read(
    model: Any, layer: Any, ids: torch.Tensor, start: int
) -> tuple[torch.Tensor, float]:
    recordings: list[torch.Tensor] = []

    def record(module: Any, args: Any, output: Any) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        recordings.append(hidden[0, start:].detach().float().cpu())

    if not 0 < start < ids.shape[1]:
        raise ValueError("Reading requires nonempty reply and preceding context")
    handle = layer.register_forward_hook(record)
    try:
        with torch.inference_mode():
            output = model(ids, use_cache=False, output_attentions=False)
            logits = output.logits[0, start - 1 : -1].float()
            nll = torch.nn.functional.cross_entropy(logits, ids[0, start:])
            return recordings[0].mean(0), float(nll)
    finally:
        handle.remove()


def repetition(ids: list[int]) -> float:
    trigrams = list(zip(ids, ids[1:], ids[2:], strict=False))
    return 1 - len(set(trigrams)) / len(trigrams) if trigrams else 0.0
