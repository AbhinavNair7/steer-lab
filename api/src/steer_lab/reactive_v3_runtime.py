"""Chunk-2 generation: fresh history prefill, shared sampling, residual-output hooks."""

import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch

from .dials import digest
from .generate import sample
from .model import LoadedModel
from .reactive_v3_hooks import Positions, inject_residual


@dataclass(frozen=True)
class Settings:
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    repetition_penalty: float = 1.0
    reply_tokens: int = 256
    context_tokens: int = 8192

    def __post_init__(self) -> None:
        if not (
            0 < self.temperature <= 2
            and 0 < self.top_p <= 1
            and self.top_k >= 1
            and 1 <= self.repetition_penalty <= 2
            and 1 <= self.reply_tokens < self.context_tokens
        ):
            raise ValueError("Invalid shared decoding settings")


def prompt_ids(
    loaded: LoadedModel,
    system: str,
    history: list[dict[str, str]],
    question: str,
    note: str | None = None,
) -> list[int]:
    messages = [
        {"role": "system", "content": system},
        *history,
        {"role": "user", "content": question},
    ]
    if note:
        messages.append({"role": "system", "content": note})
    text = loaded.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ids: list[int] = loaded.tokenizer.encode(text, add_special_tokens=False)
    return ids


def filtered_logits(
    logits: torch.Tensor, generated: list[int], settings: Settings
) -> torch.Tensor:
    scores = logits.detach().float().cpu().clone()
    if generated and settings.repetition_penalty != 1:
        selected = list(set(generated))
        values = scores[selected]
        scores[selected] = torch.where(
            values < 0,
            values * settings.repetition_penalty,
            values / settings.repetition_penalty,
        )
    # Top-k before nucleus sampling, matching the Transformers generation order.
    threshold = scores.topk(min(settings.top_k, scores.numel())).values[-1]
    return scores.masked_fill(scores < threshold, -torch.inf)


def reply(
    loaded: LoadedModel,
    system: str,
    history: list[dict[str, str]],
    question: str,
    *,
    seed: int,
    settings: Settings,
    note: str | None = None,
    vector: torch.Tensor | None = None,
    layer: int = 18,
    alpha: float = 0,
) -> dict[str, Any]:
    ids = prompt_ids(loaded, system, history, question, note)
    if len(ids) + settings.reply_tokens > settings.context_tokens:
        raise ValueError("Context cap reached; history was not truncated")
    if alpha and vector is None:
        raise ValueError("Nonzero alpha requires a residual vector")
    hook = (
        inject_residual(loaded.model, layer, vector, alpha, Positions(len(ids) - 1))
        if vector is not None
        else nullcontext()
    )
    start = time.monotonic()
    rng = torch.Generator(device="cpu").manual_seed(seed)
    generated: list[int] = []
    cache = None
    current = torch.tensor([ids], device=loaded.device)
    status = "cap"
    with torch.inference_mode(), hook:
        for _ in range(settings.reply_tokens):
            output = loaded.model(
                current, past_key_values=cache, use_cache=True, logits_to_keep=1
            )
            cache = output.past_key_values
            token = sample(
                filtered_logits(output.logits[0, -1], generated, settings),
                rng,
                settings.temperature,
                settings.top_p,
            )
            del output
            if token in loaded.eos_ids:
                status = "eos"
                break
            generated.append(token)
            current = torch.tensor([[token]], device=loaded.device)
    return {
        "text": loaded.tokenizer.decode(generated, skip_special_tokens=True).strip(),
        "ids": generated,
        "status": status,
        "seed": seed,
        "prompt_sha256": digest(ids),
        "prompt_tokens": len(ids),
        "history_sha256": digest(history),
        "seconds": time.monotonic() - start,
        "cache_policy": "fresh prefill; within-reply KV cache",
    }
