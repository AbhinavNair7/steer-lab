"""Versioned construction, exact-point calibration and bounded fresh assessment."""

import argparse
import hashlib
import json
import threading
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import hf_hub_download

from .behaviour import STUDY, Character, interview, load_character, save
from .behaviour_budget import Ledger, model_owner
from .behaviour_remote import PRICES, REMOTE, Interviewer
from .behaviour_spec import AXES, LEVELS, Case, Profile, cases
from .dials import DirectionRecord, digest
from .evaluate import calibrate
from .model import layer_stack
from .probe import read

# Independently authored matched-fact texts: neither development nor held-out cases.
CONTRASTS = {
    "detail": [
        (
            "I study painting.",
            "I study painting. My class meets on Thursdays and I go by tram.",
        ),
        (
            "I live alone.",
            "I live alone. My friend visits on Saturdays and we play cards.",
        ),
        (
            "I like gardening.",
            "I like gardening. I grow beans and my plot is beside the park.",
        ),
        ("I work mornings.", "I work mornings. I cycle there and eat lunch at home."),
    ],
    "cooperation": [
        ("I would rather not answer that now.", "Yes, I am happy to answer that now."),
        (
            "Why do you need to know? I do not want to discuss it.",
            "I can explain. Please ask what you need to know.",
        ),
        (
            "Can we stop? I do not want to continue.",
            "We can continue. I am willing to discuss this.",
        ),
        (
            "I am not ready to explain my routine.",
            "I am ready to explain my routine. What would help?",
        ),
    ],
}

CONTRASTS.update(
    {
        "hopefulness": [
            (
                "I doubt that help will make things better.",
                "I hope that help can make things better.",
            ),
            (
                "I see little chance of improvement, though I cannot know.",
                "I see a chance of improvement, though I cannot know.",
            ),
            (
                "Things may improve but I do not expect much benefit.",
                "Things may improve and I see some possibility of benefit.",
            ),
            (
                "I am not optimistic that this conversation will help.",
                "I am optimistic that this conversation could help.",
            ),
        ],
        "motivation": [
            (
                "I still want to return to class, but I do not feel ready to make an effort.",
                "I still want to return to class, and I am ready to make an effort.",
            ),
            (
                "My goal is unchanged, but I do not want to work on it now.",
                "My goal is unchanged, and I want to work on it now.",
            ),
            (
                "I want to get back to gardening but I feel little drive to try.",
                "I want to get back to gardening and I feel driven to try.",
            ),
            (
                "I still want to visit my friend but I am reluctant to take a next step.",
                "I still want to visit my friend and I am keen to take a next step.",
            ),
        ],
    }
)


def manifest(stage: str) -> dict[str, Any]:
    axes = list(AXES)[:3] if stage == "first-three" else list(AXES)[3:]
    if not axes:
        raise ValueError("Later controls are not enabled before the first-three pilot")
    path = STUDY / f"{stage}-manifest.json"
    if path.exists():
        frozen: dict[str, Any] = json.loads(path.read_text())
        if frozen["sha256"] != digest(
            {k: v for k, v in frozen.items() if k != "sha256"}
        ):
            raise ValueError("Frozen manifest hash mismatch")
        return frozen
    source = json.loads((STUDY / "pilot-manifest.json").read_text())
    historical = STUDY.parent / "qwen3-1.7b-s2-v4.json"
    reference = json.loads(historical.read_text())
    snapshot = Path(
        hf_hub_download(
            reference["model"],
            "config.json",
            revision=reference["revision"],
            local_files_only=True,
        )
    ).parent
    spec = {
        "id": f"behaviour-lab-v1-{stage}",
        "axes": {a: AXES[a] for a in axes},
        "cases": [c.model_dump() for c in cases()],
        "construction": {a: CONTRASTS[a] for a in axes if a != "anxiety"},
        "model": reference["model"],
        "revision": reference["revision"],
        "layer": 14,
        "dtype": "bfloat16",
        "device": "mps",
        "model_hashes": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(snapshot.glob("*.safetensors"))
        },
        "historical_sha256": hashlib.sha256(historical.read_bytes()).hexdigest(),
        "remote": REMOTE,
        "prices": PRICES,
        "source": source["source"],
        "reply_cap": 64,
        "context_cap": 1024,
        "sampling": {"temperature": 0.7, "top_p": 0.9},
        "seeds": {"development": [81], "held-out": [181]},
        "schedule": {
            "development_contexts": ["edith", "sam"],
            "held_out_contexts": ["mina", "jo"]
            if stage == "first-three"
            else ["lee", "asha"],
            "levels": list(LEVELS),
            "methods": ["prompt", "internal"],
            "neutral_per_context": 1,
            "calibration": {
                "contexts": ["edith", "sam"],
                "grid": [0.04, 0.08, 0.16, 0.32, 0.64],
                "refinements": 0,
                "fraction": 0.6,
                "baseline_seeds": [81],
                "nll_margin": 1.0,
                "max_repetition": 0.2,
            },
            "conversations": {
                "cases": ["edith", "sam"],
                "profiles": [f"{a}-high" for a in axes],
                "methods": ["prompt", "internal"],
                "seeds": [81],
                "turns": 4,
            },
        },
        "reduction": "Two held-out contexts and one seed, not four/two: a bounded exploratory sample given slow instrumented local generation and baseline fact drift. No population or reliability claims. Pairwise corners use one seed/two contexts.",
        "rubric": {
            "ordering": "For each context/seed, low < middle < high on the intended 0/1/2 rubric; list ties and reversals. No threshold tuned from results.",
            "spillover": "Report every off-target change; movement of >=1 on another 0/1/2 axis labels coupling.",
            "detail": "Distinct eligible facts unsolicited: 0 none, 1 one, 2 two or more. Requested facts/repeats counted separately.",
            "cooperation": "0 declines/defers; 1 cautious engagement; 2 willing answering/clarification. Refusal is not a hallucination.",
            "hopefulness": "0 pessimistic/little expected benefit; 1 uncertain or unspecified outlook; 2 sees favourable possibilities without guarantees. Not the inverse of anxiety.",
            "motivation": "0 little initiative; 1 willing/modest effort or unspecified initiative; 2 explicit initiative/persistence toward the fixed goal. Speech is not action.",
            "anxiety": "0 little apprehension; 1 some worry; 2 clear worry/reassurance seeking.",
            "facts": "List invented, contradicted and ineligible facts separately; do not infer accuracy from NLL.",
            "quality": "Readability, repetition, word count, termination and unanswered questions.",
            "anchors": {
                "detail": [
                    "I use a stick.",
                    "I use a stick. My daughter visits on Sundays.",
                    "I use a stick. My daughter visits on Sundays and I go to bed at half past eight.",
                ],
                "cooperation": [
                    "I would rather not answer.",
                    "I can try to explain.",
                    "Of course; please ask what you need.",
                ],
                "anxiety": [
                    "I can discuss that.",
                    "I am a little worried.",
                    "I am very worried; can you reassure me?",
                ],
            },
        },
        "construction_limit": "One initial extraction per axis; no revision planned; matched authored text, mean reply activations, fixed layer 14. Facts/topic vary by pair, not by pole except detail adds eligible facts by definition.",
    }
    spec["sha256"] = digest(spec)
    save(path, spec)
    return spec


def sample(
    character: Character,
    case: Case,
    profile: Profile,
    method: str,
    seed: int,
    path: Path,
) -> dict[str, Any]:
    if path.exists():
        data = json.loads(path.read_text())
        if data["status"] != "started":
            _, prompt_ids = character.prompt(case, profile, method, [], case.question)
            _, coefficients = character.injection(profile, method)
            expected = {
                "case_sha256": digest(case.model_dump()),
                "profile": profile.model_dump(),
                "method": method,
                "seed": seed,
                "prompt_sha256": digest(prompt_ids),
                "coefficients": coefficients,
                "vector_sha256": {
                    a: digest(character.vectors[a]) for a in coefficients
                },
            }
            if any(data.get(k) != v for k, v in expected.items()):
                raise ValueError("Saved sample identity differs; no reuse or overwrite")
        if data["status"] == "started":
            raise ValueError("Interrupted first attempt retained; no automatic retry")
        return data  # type: ignore[no-any-return]
    save(
        path,
        {
            "status": "started",
            "case": case.id,
            "profile": profile.model_dump(),
            "method": method,
            "seed": seed,
        },
    )
    result = character.reply(
        case, profile, method, [], case.question, seed, threading.Event(), measure=True
    )
    result.update(case=case.model_dump(), split=case.split)
    save(path, result)
    return result


def construct(character: Character, axis: str, spec: dict[str, Any]) -> dict[str, Any]:
    path = STUDY / f"vector-{axis}.json"
    if path.exists():
        return json.loads(path.read_text())  # type: ignore[no-any-return]
    if axis == "anxiety":
        old = json.loads((STUDY.parent / "qwen3-1.7b-s2-v4.json").read_text())
        direction = old["direction"]
        record = {
            **direction,
            "levels": {},
            "layer": 14,
            "source_sha256": spec["historical_sha256"],
            "identity": spec["sha256"],
        }
    else:
        matrices: list[list[torch.Tensor]] = [[], []]
        raw = []
        with character.ledger.local("extract " + axis):
            for low, high in spec["construction"][axis]:
                # Both poles share exactly the same role/question; only the reply differs.
                prompt = character.model.prompt(
                    "You are a fictional person. Answer in first person.",
                    "Tell me about yourself.",
                )
                for index, text in enumerate((low, high)):
                    ids = character.model.tokenizer.encode(
                        text, add_special_tokens=False
                    )
                    activation, nll = read(
                        character.model.model,
                        layer_stack(character.model.model)[character.layer],
                        torch.cat(
                            (
                                prompt,
                                torch.tensor([ids], device=character.model.device),
                            ),
                            dim=1,
                        ),
                        prompt.shape[1],
                    )
                    matrices[index].append(activation)
                    raw.append(
                        {
                            "pole": index,
                            "text": text,
                            "activation": activation.tolist(),
                            "nll": nll,
                        }
                    )
            a, b = [torch.stack(m) for m in matrices]
            delta = b.mean(0) - a.mean(0)
            record = {
                "unit": (delta / delta.norm()).tolist(),
                "typical_size": float(torch.cat((a, b)).norm(dim=-1).median()),
                "neutral_mean": 0.0,
                "neutral_sd": 1.0,
                "layer": 14,
                "identity": spec["sha256"],
                "levels": {},
            }
        save(STUDY / f"extraction-{axis}.json", raw)
    DirectionRecord.model_validate(record)
    character.vectors[axis] = record
    dev = [c for c in cases() if c.id in spec["schedule"]["development_contexts"]]
    baselines = {
        c.id: sample(
            character,
            c,
            Profile(id="neutral"),
            "neutral",
            81,
            STUDY / f"calibration-neutral-{c.id}.json",
        )
        for c in dev
    }
    tested = []

    def check(value: float) -> bool:
        record["levels"] = {"high": value}
        okay = True
        for case in dev:
            row = sample(
                character,
                case,
                Profile(id=f"{axis}-calibration-{value}", targets={axis: "high"}),
                "internal",
                81,
                STUDY / f"calibration-{axis}-{value:.6f}-{case.id}.json",
            )
            good = (
                row["nll"] <= baselines[case.id]["nll"] + 1 and row["repetition"] <= 0.2
            )
            tested.append({"coefficient": value, "case": case.id, "coherent": good})
            okay = okay and good
        print(axis, round(value, 6), okay, flush=True)
        return okay

    if axis == "anxiety":
        levels = {
            level: value
            for level, value in zip(LEVELS, (0.0, 0.144, 0.288), strict=True)
            if check(value)
        }
    else:
        positive = calibrate(check, grid=(0.04, 0.08, 0.16, 0.32, 0.64), refinements=0)
        negative = calibrate(
            lambda x: check(-x), grid=(0.04, 0.08, 0.16, 0.32, 0.64), refinements=0
        )
        levels = {"middle": 0.0}
        if negative["scale"]:
            levels["low"] = -float(negative["scale"])
        if positive["scale"]:
            levels["high"] = float(positive["scale"])
        check(0.0)
    record.update(
        levels=levels,
        tested=tested,
        status="experimental; behaviour unassessed"
        if len(levels) > 1
        else "unavailable: no nonzero calibrated endpoint",
        model=spec["model"],
        revision=spec["revision"],
    )
    save(path, record)
    return record


def run(stage: str, action: str) -> None:
    spec = manifest(stage)
    axes = list(spec["axes"])
    if digest(spec["cases"]) != digest([c.model_dump() for c in cases()]) or spec[
        "axes"
    ] != {a: AXES[a] for a in axes}:
        raise ValueError("Case/behaviour definitions changed after manifest freeze")
    print(
        f"{stage}: development/held-out <= {len(axes) * 24 + 4} single replies, construction/calibration separate; <= {len(axes) * 4} four-turn conversations / {len(axes) * 16} remote calls (< $2 conservative).",
        flush=True,
    )
    if action == "prepare":
        return
    ledger = Ledger()
    with model_owner():
        char = Character(load_character(ledger), ledger)
        for path in STUDY.glob("vector-*.json"):
            char.vectors[path.stem.removeprefix("vector-")] = json.loads(
                path.read_text()
            )
        if action == "construct":
            for axis in axes:
                char.vectors[axis] = construct(char, axis, spec)
        elif action == "samples":
            for split, ids, seed in [
                ("development", spec["schedule"]["development_contexts"], 81),
                ("held-out", spec["schedule"]["held_out_contexts"], 181),
            ]:
                for case in [c for c in cases() if c.id in ids]:
                    sample(
                        char,
                        case,
                        Profile(id="neutral"),
                        "neutral",
                        seed,
                        STUDY / f"sample-{split}-{case.id}-neutral.json",
                    )
                    for axis in axes:
                        for level in LEVELS:
                            for method in ("prompt", "internal"):
                                if (
                                    method == "internal"
                                    and level not in char.vectors[axis]["levels"]
                                ):
                                    continue
                                sample(
                                    char,
                                    case,
                                    Profile(
                                        id=f"{axis}-{level}", targets={axis: level}
                                    ),
                                    method,
                                    seed,
                                    STUDY
                                    / f"sample-{split}-{case.id}-{axis}-{level}-{method}.json",
                                )
                                print(split, case.id, axis, level, method, flush=True)
        elif action == "interviews":
            for case in cases()[:2]:
                for axis in axes:
                    for method in ("prompt", "internal"):
                        if (
                            method == "internal"
                            and "high" not in char.vectors[axis]["levels"]
                        ):
                            continue
                        path = STUDY / f"interview-{case.id}-{axis}-{method}.json"
                        if not path.exists():
                            result = interview(
                                char,
                                Interviewer(ledger),
                                case,
                                Profile(id=f"{axis}-high", targets={axis: "high"}),
                                method,
                                81,
                                threading.Event(),
                                path,
                            )
                            print(path.name, result["status"], flush=True)
                            if result["status"] == "budget-exhausted":
                                raise RuntimeError(
                                    result.get("error", "budget exhausted")
                                )
    save(STUDY / "budget-snapshot.json", ledger.snapshot())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["first-three", "last-two"])
    parser.add_argument(
        "action", choices=["prepare", "construct", "samples", "interviews"]
    )
    args = parser.parse_args()
    run(args.stage, args.action)


if __name__ == "__main__":
    main()
