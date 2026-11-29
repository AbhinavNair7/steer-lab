"""Topic and emphasis experiments, using actual captured attention and replies."""

import json
from collections.abc import Callable
from typing import Any

import torch

from .attention import emphasis, line_shares
from .generate import tokens
from .model import LoadedModel, layer_stack
from .probe import read, repetition
from .scenes import load_scene, reveals
from .settings import API_ROOT, settings


def prompt_lines(
    loaded: LoadedModel, system: str, message: str, lines: dict[str, str]
) -> tuple[torch.Tensor, dict[str, list[int]], set[int]]:
    text = loaded.tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": message}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    encoded = loaded.tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True
    )
    spans = {}
    for key, line in lines.items():
        start = text.index(line)
        end = start + len(line)
        spans[key] = [
            i
            for i, (a, b) in enumerate(encoded["offset_mapping"])
            if a < end and b > start
        ]
    special = {
        i
        for i, token in enumerate(encoded["input_ids"])
        if token in loaded.tokenizer.all_special_ids
    }
    return torch.tensor([encoded["input_ids"]], device=loaded.device), spans, special


def run_rail_gates(
    loaded: LoadedModel,
    checkpoint: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    scene = load_scene(API_ROOT / settings().scene_file)
    dataset = json.loads((API_ROOT / "scenes/rail-questions.json").read_text())
    case = next(c for c in scene.cases if c.id == dataset["case_id"])
    system = scene.role + "\n" + case.sheet()
    lines = {
        f.id: next(
            line for line in case.sheet().splitlines() if line.startswith(f"[{f.id}]")
        )
        for f in case.facts
    }
    layers = layer_stack(loaded.model)
    bands = [
        (0, len(layers)),
        (len(layers) // 3, 2 * len(layers) // 3),
        (2 * len(layers) // 3, len(layers)),
    ]
    results: list[dict[str, Any]] = []
    selected = None
    for band in bands:
        rows = []
        for i, (target, question) in enumerate(dataset["questions"]):
            prompt, spans, special = prompt_lines(loaded, system, question, lines)
            events = list(
                tokens(
                    loaded.model,
                    prompt,
                    seed=500 + i,
                    limit=48,
                    eos=loaded.eos_ids,
                    band=band,
                )
            )
            special.update(
                prompt.shape[1] + j
                for j, event in enumerate(events)
                if event.id in loaded.tokenizer.all_special_ids
            )
            shares = [
                line_shares(e.attention, spans, special)
                for e in events
                if e.attention is not None
            ]
            mean = (
                {key: sum(s[key] for s in shares) / len(shares) for key in lines}
                if shares
                else {}
            )
            winner = max(mean, key=lambda k: mean[k]) if mean else None
            rows.append(
                {
                    "target": target,
                    "question": question,
                    "shares": mean,
                    "largest_sheet_line": winner,
                    "correct": winner == target,
                    "text": loaded.tokenizer.decode(
                        [e.id for e in events], skip_special_tokens=True
                    ),
                }
            )
        correct = sum(r["correct"] for r in rows)
        results.append(
            {"band": band, "correct": correct, "questions": 10, "rows": rows}
        )
        print(f"S3 band {band}: {correct}/10", flush=True)
        if correct >= 8:
            selected = band
            break
    s3 = {"pass": selected is not None, "selected_band": selected, "trials": results}
    if checkpoint:
        checkpoint("S3", s3)
    band = selected or bands[1]
    # S4 can still test a genuine mechanism if the explanatory rail failed S3.
    target_id = dataset["emphasis_target"]
    target_fact = next(f for f in case.facts if f.id == target_id)
    pairs: list[dict[str, Any]] = []
    for seed in range(20):
        row = {}
        for weight in (1.0, 4.0):
            prompt, spans, special = prompt_lines(
                loaded, system, dataset["emphasis_question"], lines
            )
            with emphasis(list(layers)[band[0] : band[1]], spans[target_id], weight):
                events = list(
                    tokens(
                        loaded.model,
                        prompt,
                        seed=600 + seed,
                        limit=48,
                        eos=loaded.eos_ids,
                        band=band,
                    )
                )
            ids = [e.id for e in events]
            special.update(
                prompt.shape[1] + j
                for j, event in enumerate(events)
                if event.id in loaded.tokenizer.all_special_ids
            )
            text = loaded.tokenizer.decode(ids, skip_special_tokens=True)
            target_shares = [
                line_shares(e.attention, spans, special)[target_id]
                for e in events
                if e.attention is not None
            ]
            if ids:
                full = torch.cat(
                    [prompt, torch.tensor([ids], device=loaded.device)], dim=1
                )
                _, nll = read(
                    loaded.model, layers[len(layers) // 2], full, prompt.shape[1]
                )
            else:
                nll = None
            row[str(weight)] = {
                "text": text,
                "share": sum(target_shares) / len(target_shares)
                if target_shares
                else 0.0,
                "revealed": reveals(text, target_fact),
                "nll": nll,
                "repetition": repetition(ids),
            }
        pairs.append(row)
        print(f"S4 pair {seed + 1}/20", flush=True)
    mean_shares = {w: sum(r[w]["share"] for r in pairs) / 20 for w in ("1.0", "4.0")}
    disclosures = {w: sum(r[w]["revealed"] for r in pairs) for w in ("1.0", "4.0")}
    coherent = all(
        r["4.0"]["nll"] is not None
        and r["1.0"]["nll"] is not None
        and r["4.0"]["nll"] <= r["1.0"]["nll"] + 1
        and r["4.0"]["repetition"] <= 0.2
        for r in pairs
    )
    return {
        "model": loaded.model_id,
        "revision": loaded.revision,
        "S3": s3,
        "S4": {
            "pass": mean_shares["4.0"] > mean_shares["1.0"]
            and disclosures["4.0"] > disclosures["1.0"]
            and coherent,
            "mean_share": mean_shares,
            "disclosures": disclosures,
            "pairs": 20,
            "coherent": coherent,
            "band": band,
            "rows": pairs,
        },
    }
