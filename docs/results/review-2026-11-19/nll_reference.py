"""Diagnostic: is the +1 nat/token NLL rule measuring incoherence or just style shift?

Re-reads saved Qwen3-1.7B S2 texts (no new generation) under the plain patient prompt and
under each pole's manner instruction.
"""

import json
import statistics
import sys
from pathlib import Path

import torch

from steer_lab.model import layer_stack, load
from steer_lab.probe import read
from steer_lab.spike import SYSTEM

root = Path(sys.argv[1])
data = json.loads((root / "api/scenes/anxiety.json").read_text())
s2 = json.loads((root / "docs/results/qwen3-1.7b-full.json").read_text())["gates"]["S2"]
loaded = load(s2["model"], "mps", "bfloat16")
assert loaded.revision == s2["revision"], (loaded.revision, s2["revision"])
layer = layer_stack(loaded.model)[s2["layer"]]


def nll(system: str, question: str, ids: list[int]) -> float:
    prompt = loaded.prompt(system, question)
    full = torch.cat([prompt, torch.tensor([ids], device=loaded.device)], dim=1)
    return read(loaded.model, layer, full, prompt.shape[1])[1]


out: dict[str, object] = {}
# 1. Prompted (unsteered!) training replies, re-read under the plain prompt.
for pole in ("negative", "positive"):
    rows = []
    for i, sample in enumerate(s2["training"][pole]):
        q = data["training_questions"][i]
        rows.append(nll(SYSTEM, q, sample["ids"]))
    out[f"prompted_{pole}_nll_plain"] = rows
neutral = [s["nll"] for s in s2["training"]["neutral"]]
out["neutral_training_nll"] = neutral
# 2. Held-out replies re-read under each pole's first manner instruction.
anxious = SYSTEM + "\nManner: " + data["instruction_pairs"][0][1]
calm = SYSTEM + "\nManner: " + data["instruction_pairs"][0][0]
held = []
for row in s2["held_out"]:
    q = row["question"]
    held.append(
        {
            "question": q,
            "neutral_plain": row["neutral"]["nll"],
            "positive_plain": row["positive"]["nll"],
            "positive_under_anxious": nll(anxious, q, row["positive"]["ids"]),
            "neutral_under_anxious": nll(anxious, q, row["neutral"]["ids"]),
            "negative_plain": row["negative"]["nll"],
            "negative_under_calm": nll(calm, q, row["negative"]["ids"]),
        }
    )
out["held_out"] = held
print(json.dumps(out, indent=2))
for pole in ("negative", "positive"):
    v = out[f"prompted_{pole}_nll_plain"]
    print(pole, "prompted mean", round(statistics.mean(v), 3), "max", round(max(v), 3))
print("neutral mean", round(statistics.mean(neutral), 3))
