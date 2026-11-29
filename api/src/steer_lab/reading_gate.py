"""Sentence readings from clean re-reads of held-out generated text."""

import re
from typing import Any

import torch

from .model import LoadedModel, layer_stack
from .probe import read
from .spike import SYSTEM
from .vectors import Direction


def overlap(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 1.0
    low, high = min(a + b), max(a + b)
    if high == low:
        return 1.0
    histograms = []
    for values in (a, b):
        bins = [0.0] * 10
        for v in values:
            bins[min(9, int((v - low) / (high - low) * 10))] += 1 / len(values)
        histograms.append(bins)
    return sum(min(x, y) for x, y in zip(histograms[0], histograms[1], strict=True))


def run_reading_gate(loaded: LoadedModel, s2: dict[str, Any]) -> dict[str, Any]:
    record = s2["direction"]
    direction = Direction(
        torch.tensor(record["unit"]),
        record["typical_size"],
        record["neutral_mean"],
        record["neutral_sd"],
        s2["layer"],
    )
    values: dict[str, list[float]] = {"negative": [], "neutral": [], "positive": []}
    rows = []
    for row in s2["held_out"]:
        prompt = loaded.prompt(SYSTEM, row["question"])
        for pole, readings in values.items():
            ids = row[pole]["ids"]
            text = loaded.tokenizer.decode(ids, skip_special_tokens=True)
            # Decode prefixes to retain the original generated token boundaries.
            ends = [
                len(loaded.tokenizer.decode(ids[: i + 1], skip_special_tokens=True))
                for i in range(len(ids))
            ]
            previous_end = 0
            for sentence in re.finditer(r"[^.!?]+[.!?]*", text):
                start = next(
                    (i for i, end in enumerate(ends) if end > sentence.start()),
                    len(ids),
                )
                finish = next(
                    (i + 1 for i, end in enumerate(ends) if end >= sentence.end()),
                    len(ids),
                )
                start = max(start, previous_end)
                previous_end = finish
                if finish <= start:
                    continue
                full = torch.cat(
                    [prompt, torch.tensor([ids[:finish]], device=loaded.device)], dim=1
                )
                activation, _ = read(
                    loaded.model,
                    layer_stack(loaded.model)[direction.layer],
                    full,
                    prompt.shape[1] + start,
                )
                z = direction.zscore(activation)
                readings.append(z)
                rows.append(
                    {
                        "question": row["question"],
                        "pole": pole,
                        "sentence": sentence.group().strip(),
                        "z": z,
                    }
                )
    comparisons = len(values["positive"]) * len(values["negative"])
    ranked = sum(p > n for p in values["positive"] for n in values["negative"])
    ranking = ranked / comparisons if comparisons else 0.0
    positive_neutral = (
        sum(p > n for p in values["positive"] for n in values["neutral"])
        / (len(values["positive"]) * len(values["neutral"]))
        if values["positive"] and values["neutral"]
        else 0.0
    )
    neutral_negative = (
        sum(n > m for n in values["neutral"] for m in values["negative"])
        / (len(values["neutral"]) * len(values["negative"]))
        if values["neutral"] and values["negative"]
        else 0.0
    )
    return {
        "gate": "S5",
        "dial_id": "anxiety",
        "pass": min(ranking, positive_neutral, neutral_negative) >= 0.8,
        "model": loaded.model_id,
        "sentence_counts": {p: len(v) for p, v in values.items()},
        "positive_negative_ranking": ranking,
        "positive_neutral_ranking": positive_neutral,
        "neutral_negative_ranking": neutral_negative,
        "positive_negative_histogram_overlap": overlap(
            values["positive"], values["negative"]
        ),
        "positive_neutral_histogram_overlap": overlap(
            values["positive"], values["neutral"]
        ),
        "negative_neutral_histogram_overlap": overlap(
            values["negative"], values["neutral"]
        ),
        "note": "Ten-bin empirical overlap; sentence comparisons are correlated within replies, not independent trials.",
        "rows": rows,
    }
