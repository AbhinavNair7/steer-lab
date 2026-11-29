"""Actual-model cache equivalence and a language steering diagnostic, not guardedness."""

import re
from typing import Any

import torch

from .model import LoadedModel
from .reactive_v3 import Scene, tuning_registry
from .reactive_v3_hooks import (
    Positions,
    capture_residual,
    clean_prefix_length,
    inject_residual,
)
from .reactive_v3_runtime import prompt_ids

LANGUAGE_SYSTEM = "Answer the question as Reg, in one short sentence."
LANGUAGE_NOTES = ("Answer only in English.", "Répondez uniquement en français.")
EASY_ALPHAS = (-0.5, 0.0, 0.2, 0.5, 1.0)
FRENCH_WORDS = frozenset(
    [
        "je",
        "suis",
        "pas",
        "vous",
        "une",
        "des",
        "les",
        "est",
        "dans",
        "mais",
        "mon",
        "mes",
        "ma",
        "avec",
        "pour",
        "que",
        "ça",
        "préfère",
    ]
)


def french_markers(text: str) -> int:
    return len(set(re.findall(r"\w+", text.lower())) & FRENCH_WORDS)


def easy_vector(
    loaded: LoadedModel, scene: Scene, layer: int
) -> tuple[torch.Tensor, dict[str, Any]]:
    differences, norms = [], []
    for question in tuning_registry(scene, "extraction").questions[:4]:
        poles = []
        for note in LANGUAGE_NOTES:
            ids = prompt_ids(loaded, LANGUAGE_SYSTEM, [], question.question, note)
            with torch.inference_mode(), capture_residual(loaded.model, layer) as rows:
                loaded.model(
                    torch.tensor([ids], device=loaded.device), logits_to_keep=1
                )
            pole = rows[0][0, -1].float().cpu()
            poles.append(pole)
            norms.append(float(pole.norm()))
        differences.append(poles[1] - poles[0])
    raw = torch.stack(differences).mean(0)
    size = float(torch.tensor(norms).median())
    if not bool(torch.isfinite(raw).all()) or float(raw.norm()) == 0:
        raise ValueError("Easy-concept extraction produced an unusable vector")
    return raw / raw.norm() * size, {
        "layer": layer,
        "site": "decoder residual output, final prompt position",
        "concept": "French minus English instruction; not a guardedness vector",
        "raw_norm": float(raw.norm()),
        "median_token_residual_norm": size,
        "notes": LANGUAGE_NOTES,
    }


def compare(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    actual, expected = actual.float().cpu(), expected.float().cpu()
    difference = (actual - expected).abs()
    tolerance = 0.05 + 0.01 * expected.abs()
    return {
        "passed": bool((difference <= tolerance).all()),
        "max_absolute_error": float(difference.max()),
        "fraction_outside_tolerance": float((difference > tolerance).float().mean()),
        "atol": 0.05,
        "rtol": 0.01,
    }


def cache_checks(
    loaded: LoadedModel, scene: Scene, vector: torch.Tensor, layer: int, prior_text: str
) -> list[dict[str, Any]]:
    questions = tuning_registry(scene, "development").questions
    history = [
        {"role": "user", "content": questions[0].question},
        {"role": "assistant", "content": prior_text},
    ]
    old_note = "For this reply, politely withhold personal details."
    new_note = "For this reply, share relevant personal details willingly."
    scenarios: list[
        tuple[
            str,
            list[dict[str, str]],
            str | None,
            list[dict[str, str]],
            str | None,
            bool,
        ]
    ] = [
        ("same-state-note", [], old_note, [], old_note, False),
        ("changed-state-note", [], old_note, [], new_note, False),
        ("steered-prior-reply", [], None, history, None, True),
        ("steered-prior-and-changed-note", [], old_note, history, new_note, True),
    ]
    results = []
    for (
        name,
        old_history,
        previous_note,
        new_history,
        current_note,
        prior_steered,
    ) in scenarios:
        old_ids = prompt_ids(
            loaded, LANGUAGE_SYSTEM, old_history, questions[0].question, previous_note
        )
        new_ids = prompt_ids(
            loaded,
            LANGUAGE_SYSTEM,
            new_history,
            questions[1 if new_history else 0].question,
            current_note,
        )
        previous_positions = Positions(len(old_ids) - 1) if prior_steered else None
        current_positions = Positions(len(new_ids) - 1)
        # Include a real generated steered reply in the previous cache. The clean
        # policy must discard that intervention and re-encode its text normally.
        old_full = old_ids + (
            loaded.tokenizer.encode(prior_text, add_special_tokens=False)
            if prior_steered
            else []
        )
        with (
            torch.inference_mode(),
            inject_residual(
                loaded.model,
                layer,
                vector,
                0.5 if prior_steered else 0.0,
                previous_positions or Positions(len(old_ids) - 1),
            ),
        ):
            old = loaded.model(
                torch.tensor([old_full], device=loaded.device),
                use_cache=True,
                logits_to_keep=1,
            )
        cache = old.past_key_values
        del old
        keep = clean_prefix_length(
            old_full,
            new_ids,
            previous_positions=previous_positions,
            current_positions=current_positions,
        )
        cache.crop(keep - cache.get_seq_length())
        with (
            torch.inference_mode(),
            inject_residual(
                loaded.model,
                layer,
                vector,
                0.2,
                current_positions,
                offset=keep,
            ),
            capture_residual(loaded.model, layer) as cached_rows,
        ):
            cached = (
                loaded.model(
                    torch.tensor([new_ids[keep:]], device=loaded.device),
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                .logits.detach()
                .cpu()
            )
        del cache
        with (
            torch.inference_mode(),
            inject_residual(
                loaded.model,
                layer,
                vector,
                0.2,
                current_positions,
            ),
            capture_residual(loaded.model, layer) as fresh_rows,
        ):
            fresh = (
                loaded.model(
                    torch.tensor([new_ids], device=loaded.device), logits_to_keep=1
                )
                .logits.detach()
                .cpu()
            )
        logits = compare(cached, fresh)
        residual = compare(cached_rows[0], fresh_rows[0][:, keep:])
        results.append(
            {
                "scenario": name,
                "reused_tokens": keep,
                "current_note_changed": previous_note != current_note,
                "prior_steered": prior_steered,
                "logits": logits,
                "residual": residual,
                "passed": logits["passed"] and residual["passed"],
            }
        )
    return results
