"""Generate clinician contrast examples locally; test on separate handwritten sentences."""

import json
from pathlib import Path
from typing import Any

import torch

from .model import LoadedModel, layer_stack
from .probe import read
from .vectors import direction_from_samples, reply

INCOMING = [
    "I am unsure why I need a review.",
    "I keep forgetting my tablets.",
    "My ankles have been swollen.",
    "I feel tired after late shifts.",
    "I have a question about the dose.",
    "The waiting makes me nervous.",
    "I am not sure what the result means.",
    "I wanted to mention something embarrassing.",
    "It has been hard to make time for myself.",
    "I was hoping you could explain the plan.",
    "I did not know who to ask.",
    "I am having trouble describing it.",
    "I worry you will think I am wasting time.",
    "I have written some questions down.",
    "I want to understand what happens next.",
    "I do not remember the last explanation.",
]
STYLES = {
    "plain_jargon": ("Use plain everyday language.", "Use precise medical jargon."),
    "open_closed": (
        "Ask an open question inviting a narrative answer.",
        "Ask a closed question answerable by yes or no.",
    ),
    "warm_brisk": (
        "Respond warmly and empathetically.",
        "Respond briskly and impersonally.",
    ),
}


def measure_text(loaded: LoadedModel, sentence: str, layer: int) -> torch.Tensor:
    prefix = "Clinician: "
    encoded = loaded.tokenizer(
        prefix + sentence, add_special_tokens=False, return_offsets_mapping=True
    )
    start = next(
        i for i, (_, end) in enumerate(encoded["offset_mapping"]) if end > len(prefix)
    )
    ids = torch.tensor([encoded["input_ids"]], device=loaded.device)
    activation, _ = read(loaded.model, layer_stack(loaded.model)[layer], ids, start)
    return activation


def run_clinician_gate(loaded: LoadedModel) -> dict[str, Any]:
    layer = len(layer_stack(loaded.model)) // 2
    held_out = json.loads(
        (
            Path(__file__).resolve().parents[2] / "scenes/clinician-held-out.json"
        ).read_text()
    )
    system = "Write one short clinician response in a fictional consultation. Do not diagnose or prescribe. Respond to the person's concern."
    results = {}
    for name, poles in STYLES.items():
        samples: dict[str, list[torch.Tensor]] = {
            "negative": [],
            "positive": [],
            "neutral": [],
        }
        training = []
        for i, incoming in enumerate(INCOMING):
            for pole, manner in zip(("negative", "positive"), poles, strict=True):
                sample = reply(
                    loaded,
                    system + "\nManner: " + manner,
                    incoming,
                    layer,
                    seed=800 + i,
                    limit=40,
                )
                samples[pole].append(measure_text(loaded, sample["text"], layer))
                training.append(
                    {"pole": pole, "incoming": incoming, "text": sample["text"]}
                )
        for i, incoming in enumerate(INCOMING[:8]):
            neutral = reply(loaded, system, incoming, layer, seed=900 + i, limit=40)
            samples["neutral"].append(measure_text(loaded, neutral["text"], layer))
        direction = direction_from_samples(
            torch.stack(samples["negative"]),
            torch.stack(samples["positive"]),
            torch.stack(samples["neutral"]),
            layer,
        )
        rows = []
        for negative, positive in held_out[name]:
            a = direction.zscore(measure_text(loaded, negative, layer))
            b = direction.zscore(measure_text(loaded, positive, layer))
            rows.append(
                {
                    "negative": negative,
                    "positive": positive,
                    "negative_z": a,
                    "positive_z": b,
                    "correct": b > a,
                }
            )
        correct = sum(r["correct"] for r in rows)
        results[name] = {
            "pass": correct >= 17,
            "correct": correct,
            "pairs": 20,
            "layer": layer,
            "rows": rows,
            "training": training,
            "direction": {
                "unit": direction.unit.tolist(),
                "typical_size": direction.typical_size,
                "neutral_mean": direction.neutral_mean,
                "neutral_sd": direction.neutral_sd,
            },
        }
        print(f"S6 {name}: {correct}/20", flush=True)
    return {
        "gate": "S6",
        "model": loaded.model_id,
        "revision": loaded.revision,
        "directions": results,
    }
