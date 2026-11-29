"""Contrastive directions from generated replies, with clean measurements."""

from dataclasses import dataclass
from typing import Any

import torch

from .generate import tokens
from .model import LoadedModel, layer_stack
from .probe import read, repetition
from .steer import steering


@dataclass
class Direction:
    unit: torch.Tensor
    typical_size: float
    neutral_mean: float
    neutral_sd: float
    layer: int

    def zscore(self, activation: torch.Tensor) -> float:
        return (float(activation @ self.unit) - self.neutral_mean) / self.neutral_sd


def direction_from_samples(
    negative: torch.Tensor, positive: torch.Tensor, neutral: torch.Tensor, layer: int
) -> Direction:
    delta = positive.mean(0) - negative.mean(0)
    norm = float(delta.norm())
    if norm < 1e-8:
        raise ValueError("Contrast direction has zero length")
    unit = delta / norm
    projections = neutral @ unit
    sd = float(projections.std())
    if sd < 1e-8:
        raise ValueError("Neutral readings have no spread")
    return Direction(
        unit, float(neutral.norm(dim=-1).median()), float(projections.mean()), sd, layer
    )


def reply(
    loaded: LoadedModel,
    system: str,
    message: str,
    layer: int,
    *,
    seed: int,
    direction: Direction | None = None,
    strength: float = 0.0,
    limit: int = 64,
) -> dict[str, Any]:
    prompt = loaded.prompt(system, message)
    unit = direction.unit if direction else None
    amount = strength * direction.typical_size if direction else 0.0
    # Steering only the generated positions avoids altering sheet facts in the prefill.
    # First token is sampled from the unmodified prompt; later tokens consume steered states.
    with steering(layer_stack(loaded.model)[layer], unit, amount, prompt.shape[1]):
        events = list(
            tokens(
                loaded.model,
                prompt,
                seed=seed,
                limit=limit,
                eos=loaded.eos_ids,
                capture=False,
            )
        )
    generated = [t.id for t in events]
    if not generated:
        raise ValueError("Model produced no reply tokens")
    full = torch.cat([prompt, torch.tensor([generated], device=loaded.device)], dim=1)
    hidden, nll = read(
        loaded.model, layer_stack(loaded.model)[layer], full, prompt.shape[1]
    )
    return {
        "text": loaded.tokenizer.decode(generated, skip_special_tokens=True),
        "ids": generated,
        "activation": hidden,
        "nll": nll,
        "repetition": repetition(generated),
    }
