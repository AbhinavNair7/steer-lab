"""Predeclared S2 automatic gate, with a held-out paired comparison."""

import itertools
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

from .model import LoadedModel, layer_stack, load
from .spike import SYSTEM
from .vectors import direction_from_samples, reply

PROTOCOL = "s2-v5-exact-endpoint"
CALIBRATION_PROTOCOL = "exact-endpoint-v1"
# Calibration and held-out replies must have the same length: steering drift grows with
# length, so a limit calibrated on shorter replies is not evidence for longer ones (v1 bug).
REPLY_TOKENS = 64
GRID = (0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28)
# One neutral reply's NLL varies a lot between samples (v2 lesson), so each question's
# coherence baseline is the mean over several neutral seeds.
BASELINE_SEEDS = (0, 1000, 2000)
NLL_MARGIN = 1.0
MAX_REPETITION = 0.2
# v2/v3 at 80% left about 1 in 10 extreme replies past the coherence line; v4 (owner-approved,
# declared before the run) maps the dial's full scale to 60% of the boundary instead.
DIAL_FRACTION = 0.6


def coherent_against(sample: dict[str, Any], baseline_nlls: Sequence[float]) -> bool:
    if not baseline_nlls:
        raise ValueError("Coherence needs at least one neutral baseline")
    baseline = sum(baseline_nlls) / len(baseline_nlls)
    return bool(
        sample["nll"] <= baseline + NLL_MARGIN
        and sample["repetition"] <= MAX_REPETITION
    )


def calibrate(
    coherent: Callable[[float], bool],
    grid: Sequence[float] = GRID,
    refinements: int = 3,
    fraction: float = DIAL_FRACTION,
) -> dict[str, float | None]:
    """Find the coherence boundary, then a dial limit that was itself tested coherent.

    v1 used 80% of the first failing grid point, which after a doubling sweep could exceed
    the last coherent strength (0.512 > 0.32) and was never tested during calibration.
    """
    if (
        not 0 < fraction <= 1
        or refinements < 0
        or not grid
        or any(not math.isfinite(s) or s <= 0 for s in grid)
        or any(a >= b for a, b in itertools.pairwise(grid))
    ):
        raise ValueError("Invalid calibration grid, fraction or refinements")
    tested_ok: list[float] = []
    last_ok: float | None = None
    boundary: float | None = None
    for strength in grid:
        if not coherent(strength):
            boundary = strength
            break
        last_ok = strength
        tested_ok.append(strength)
    if boundary is None or last_ok is None:
        return {"boundary": boundary, "last_coherent": last_ok, "scale": 0.0}
    for _ in range(refinements):
        middle = (last_ok + boundary) / 2
        if coherent(middle):
            last_ok = middle
            tested_ok.append(middle)
        else:
            boundary = middle
    ceiling = min(fraction * boundary, last_ok)
    # Coherence need not be monotonic: a smaller untested endpoint can still fail.
    # Keep the fraction ceiling even when falling back to a known coherent point.
    candidates = sorted({s for s in tested_ok if s < ceiling}, reverse=True)
    scale = ceiling if coherent(ceiling) else next(iter(candidates), 0.0)
    return {"boundary": boundary, "last_coherent": last_ok, "scale": scale}


def public(sample: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in sample.items() if key != "activation"}


def run_s2(
    model_id: str,
    device: str,
    output_path: Path,
    loaded: LoadedModel | None = None,
    dtype_name: str | None = None,
) -> dict[str, Any]:
    loaded = loaded or load(model_id, device, dtype_name)
    data = json.loads(
        (Path(__file__).resolve().parents[2] / "scenes/anxiety.json").read_text()
    )
    layer = len(layer_stack(loaded.model)) // 2
    samples: dict[str, list[dict[str, Any]]] = {
        "negative": [],
        "positive": [],
        "neutral": [],
    }
    for i, (pair, question) in enumerate(
        zip(data["instruction_pairs"], data["training_questions"], strict=True)
    ):
        for pole, instruction in zip(("negative", "positive"), pair, strict=True):
            samples[pole].append(
                reply(
                    loaded,
                    SYSTEM + "\nManner: " + instruction,
                    question,
                    layer,
                    seed=i,
                    limit=48,
                )
            )
        print(f"contrast pair {i + 1}/16", flush=True)
    for i, question in enumerate(data["neutral_questions"]):
        samples["neutral"].append(
            reply(loaded, SYSTEM, question, layer, seed=100 + i, limit=48)
        )
    matrices = [
        torch.stack([s["activation"] for s in samples[p]])
        for p in ("negative", "positive", "neutral")
    ]
    direction = direction_from_samples(matrices[0], matrices[1], matrices[2], layer)
    calibration: list[dict[str, Any]] = []
    scales: dict[str, float] = {}
    boundaries: dict[str, float | None] = {}
    last_coherent: dict[str, float | None] = {}
    baseline = [
        [
            reply(loaded, SYSTEM, q, layer, seed=200 + i + offset, limit=REPLY_TOKENS)[
                "nll"
            ]
            for offset in BASELINE_SEEDS
        ]
        for i, q in enumerate(data["calibration_questions"])
    ]
    for pole, sign in (("negative", -1), ("positive", 1)):

        def check(strength: float, pole: str = pole, sign: int = sign) -> bool:
            coherent = True
            for i, question in enumerate(data["calibration_questions"]):
                sample = reply(
                    loaded,
                    SYSTEM,
                    question,
                    layer,
                    seed=200 + i,
                    direction=direction,
                    strength=sign * strength,
                    limit=REPLY_TOKENS,
                )
                good = coherent_against(sample, baseline[i])
                coherent = coherent and good
                calibration.append(
                    {
                        "pole": pole,
                        "strength": sign * strength,
                        "coherent": good,
                        "question": question,
                        **public(sample),
                    }
                )
            print(f"calibration {pole} {strength:.3f}: coherent={coherent}", flush=True)
            return coherent

        found = calibrate(check)
        boundaries[pole] = found["boundary"]
        last_coherent[pole] = found["last_coherent"]
        # An unobserved failure point cannot justify a calibrated dial range.
        scales[pole] = float(found["scale"] or 0.0)
    evaluated: list[dict[str, Any]] = []
    rankings = 0
    coherent_all = True
    for i, question in enumerate(data["held_out_questions"]):
        row: dict[str, Any] = {"question": question, "seed": 300 + i}
        for pole, strength in (
            ("neutral", 0.0),
            ("negative", -scales["negative"]),
            ("positive", scales["positive"]),
        ):
            sample = reply(
                loaded,
                SYSTEM,
                question,
                layer,
                seed=300 + i,
                direction=direction,
                strength=strength,
                limit=REPLY_TOKENS,
            )
            row[pole] = {
                **public(sample),
                "z": direction.zscore(sample["activation"]),
                "strength": strength,
            }
        rankings += row["positive"]["z"] > row["negative"]["z"]
        # The paired seed is reused; extra neutral seeds only steady the baseline.
        row["baseline_nlls"] = [row["neutral"]["nll"]] + [
            reply(
                loaded,
                SYSTEM,
                question,
                layer,
                seed=300 + i + offset,
                limit=REPLY_TOKENS,
            )["nll"]
            for offset in BASELINE_SEEDS[1:]
        ]
        for pole in ("negative", "positive"):
            good = coherent_against(row[pole], row["baseline_nlls"])
            row[pole]["coherent"] = good
            coherent_all = coherent_all and good
        evaluated.append(row)
        print(f"held-out pair {i + 1}/10", flush=True)
    means = {p: sum(r[p]["z"] for r in evaluated) / len(evaluated) for p in samples}
    passed = (
        all(b is not None for b in boundaries.values())
        and all(scale > 0 for scale in scales.values())
        and rankings >= 8
        and coherent_all
        and means["positive"] - means["neutral"] >= 0.5
        and means["neutral"] - means["negative"] >= 0.5
    )
    result = {
        "gate": "S2",
        "protocol": PROTOCOL,
        "calibration_protocol": CALIBRATION_PROTOCOL,
        "automatic_pass": passed,
        "owner_blind": "not run",
        "model": model_id,
        "revision": loaded.revision,
        "device": device,
        "dtype": str(loaded.model.dtype),
        "layer": layer,
        "ranked_pairs": rankings,
        "pairs": 10,
        "coherent_all": coherent_all,
        "mean_z": means,
        "failure_boundaries": boundaries,
        "last_coherent": last_coherent,
        "dial_scales": scales,
        "direction": {
            "unit": direction.unit.tolist(),
            "typical_size": direction.typical_size,
            "neutral_mean": direction.neutral_mean,
            "neutral_sd": direction.neutral_sd,
        },
        "training": {p: [public(s) for s in rows] for p, rows in samples.items()},
        "calibration": calibration,
        "held_out": evaluated,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    return result
