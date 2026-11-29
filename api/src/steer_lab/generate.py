"""Seeded autoregressive generation and cache rewind."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import torch

from .attention import aggregate_attention


@dataclass
class Token:
    id: int
    attention: torch.Tensor | None


def sample(
    logits: torch.Tensor, rng: torch.Generator, temperature: float, top_p: float
) -> int:
    if temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("Invalid sampling settings")
    scores = logits.detach().float().cpu()
    if temperature == 0:
        return int(scores.argmax())
    probabilities = torch.softmax(scores / temperature, -1)
    ranked, indices = probabilities.sort(descending=True)
    ranked[(ranked.cumsum(-1) - ranked) >= top_p] = 0
    ranked /= ranked.sum()
    return int(indices[torch.multinomial(ranked, 1, generator=rng)].item())


def tokens(
    model: Any,
    inputs: torch.Tensor,
    *,
    seed: int = 0,
    limit: int = 80,
    temperature: float = 0.7,
    top_p: float = 0.9,
    eos: set[int] | None = None,
    capture: bool = True,
    band: tuple[int, int] | None = None,
) -> Iterator[Token]:
    rng = torch.Generator(device="cpu").manual_seed(seed)
    cache = None
    current = inputs
    with torch.inference_mode():
        for index in range(limit):
            output = model(
                current,
                past_key_values=cache,
                use_cache=True,
                output_attentions=capture,
                logits_to_keep=1,
            )
            cache = output.past_key_values
            token_id = sample(output.logits[0, -1], rng, temperature, top_p)
            attention = None
            if capture:
                arrays = output.attentions
                if band is not None:
                    arrays = arrays[band[0] : band[1]]
                if not arrays:
                    raise ValueError("No attention captured")
                attention = aggregate_attention(arrays, inputs.shape[1] + index).cpu()
            del output
            if eos and token_id in eos:
                break
            yield Token(token_id, attention)
            current = torch.tensor([[token_id]], device=inputs.device)


def rewind(cache: Any, length: int) -> Any:
    current = cache.get_seq_length()
    if not 0 <= length <= current:
        raise ValueError("Rewind must stay within cached history")
    cache.crop(length - current)
    return cache
