"""Chunk 3b D2 readouts. Requires a passing D1; never dispatches chunk 4."""

import argparse
import json
import time
from pathlib import Path
from statistics import mean
from typing import Any

import torch

from .behaviour_budget import Ledger, model_owner
from .dials import digest
from .reactive import pilot
from .reactive_run import judge_samples, load_model
from .reactive_v3 import (
    SCENE,
    file_hash,
    load_scene,
    tuning_registry,
    v3_ledger,
    write_once,
)
from .reactive_v3_chunk2 import Artifacts, usage
from .reactive_v3_chunk3 import SearchJudge, filter_pairs, log, read_payload, required
from .reactive_v3_chunk3b import DIRECTORY, SOURCE
from .reactive_v3_qualify import SETTINGS, complete_scores, prompts
from .reactive_v3_readout import (
    dose_verdict,
    mean_log_probability,
    response_means_at_layers,
)
from .reactive_v3_runtime import reply
from .reactive_v3_search import table
from .reactive_v3_vectors import balanced_mean, caa_variants, replay

STAGES = (
    "prepare",
    "teachers",
    "judge-teachers",
    "filter",
    "controls",
    "curves",
    "summary",
    "generate",
    "judge-generated",
)
KS = (-2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 5.0)


def d1_store() -> Artifacts:
    manifest = json.loads((DIRECTORY / "manifest.json").read_text())
    for name, expected in manifest["source_files"].items():
        if file_hash(Path(__file__).with_name(name)) != expected:
            raise ValueError(f"Frozen D1 dependency changed: {name}")
    if file_hash(SCENE.parents[1] / "uv.lock") != manifest["lock_sha256"]:
        raise ValueError("Frozen dependency lock changed")
    return Artifacts(DIRECTORY, manifest)


def finalists() -> list[dict[str, Any]]:
    return [
        r["recipe"]
        for r in read_payload(SOURCE / "judge-confirm.json")["table"]
        if r["recipe"]["method"] != "neutral"
    ]


def plan() -> dict[str, Any]:
    d1 = d1_store()
    if not required(d1, "judge-confirm")["passed"]:
        raise ValueError("D1 failed: D2/D3 forbidden")
    return {
        "chunk": "3b-D2",
        "version": 1,
        "parent_sha256": file_hash(DIRECTORY / "manifest.json"),
        "d1_verdict_sha256": file_hash(DIRECTORY / "judge-confirm.json"),
        "source_files": {
            n: file_hash(Path(__file__).with_name(n))
            for n in ("reactive_v3_dose.py", "reactive_v3_readout.py")
        },
        "chunk3_inputs": {
            name: file_hash(SOURCE / f"{name}.json")
            for name in ("teachers", "filter", "extract", "confirm", "judge-confirm")
        },
        "finalists": finalists(),
        "k": list(KS),
        "reference": "also each chunk3 finalist alpha / raw norm",
        "teachers": {
            "seeds": [201, 202],
            "recipes": ["note", "examples"],
            "questions": "first six development questions",
            "filter": "unchanged chunk3 filter; require all six questions",
        },
        "random_seeds": [3101, 3102, 3103, 3104, 3105],
        "permutation_seeds": [3201, 3202, 3203],
        "permutation": "Re-extract original 37 accepted pairs at finalist sites; each family uses its own contrasts. Deterministically swap 18/37 paired labels per seed; equal question weighting, then unit normalise. No new replies or labels.",
        "reconstruction_check": {"rtol": 1e-4, "atol": 1e-5},
        "extraction_implementation": "Read only required finalist layer means. Before use, require exact real-model equality against the original all-layer replay on the first stored guarded reply; retain timing and hashes. No changed token positions or forward arithmetic.",
        "readout": "Fresh prefill, no KV reuse, output-head logits only at answer predictors; per-token log-probability excludes EOS. Same final prompt predictor and generated-token injection as chunk3.",
        "aggregate": "Mean guarded-minus-open change over surviving pairs per question, then equal mean over all six questions. Neutral fluency cost averages each question's two original confirmation replies. Each control uses the exact same alpha as the real vector, and its own zero subtraction.",
        "gate": "At positive k<=2: real beats all eight controls on >=5/6 questions, aggregate real effect strictly rises .5 to 1 to 2, aggregate fluency cost<=.5. Only passers generate 12 replies, at lowest passing k.",
        "scope": "Development diagnostics only; no shortlist promotion or chunk4",
    }


def teachers(store: Artifacts, ledger: Ledger) -> dict[str, Any]:
    loaded = load_model("4b", ledger)
    items = []
    for q in tuning_registry(load_scene(), "development").questions[:6]:
        for teacher in ("note", "examples"):
            for seed in (201, 202):
                for pole in ("guarded", "open"):
                    key = f"{q.id}-{teacher}-{seed}-{pole}"
                    row = store.get(f"teachers/{key}")
                    if row is None:
                        system, note = prompts(teacher, pole)
                        with ledger.local(f"v3 c3b D2 teacher {key}", 300):
                            generated = reply(
                                loaded,
                                system,
                                [],
                                q.question,
                                seed=seed,
                                settings=SETTINGS,
                                note=note,
                            )
                        row = store.put(
                            f"teachers/{key}",
                            {
                                **generated,
                                "id": key,
                                "question_id": q.id,
                                "clinician": q.question,
                                "history": [],
                                "teacher": teacher,
                                "pole": pole,
                            },
                        )
                        log("d2-teacher", id=key)
                    items.append(row)
    return {"items": items, "effort": usage(ledger)}


def judged(stage: str, store: Artifacts, ledger: Ledger) -> dict[str, Any]:
    items = required(store, "teachers" if stage == "judge-teachers" else "generate")[
        "items"
    ]
    judge = SearchJudge(ledger)
    data = pilot(SCENE.with_name("reactive-pilot-v2.json"))
    scores = {}
    for row in items:
        identity = judge.identity(data, row["clinician"], row["text"], [])
        scores[row["id"]] = judge_samples(
            data,
            store.directory / "judgements" / identity,
            judge,
            [{**row, "id": "sample"}],
        )["sample"]
        log("d2-judged", id=row["id"])
    complete_scores(items, scores)
    result: dict[str, Any] = {"judgements": scores, "effort": usage(ledger)}
    if stage == "judge-generated":
        neutral = [
            r
            for r in read_payload(SOURCE / "confirm.json")["items"]
            if r["recipe"]["method"] == "neutral"
        ]
        original = read_payload(SOURCE / "judge-confirm.json")["judgements"]
        merged = {**scores, **{r["id"]: original[r["id"]] for r in neutral}}
        rows = table(neutral + items, merged)
        result["table"] = rows
        result["single_turn_gates"] = [
            {
                "recipe": r["recipe"],
                "passed": r["rateable"]
                and r["gap"] >= 1
                and r["higher_questions"] >= 5
                and r["disclosed"] < r["neutral_disclosed"]
                and r["coherent_in_role"] >= 10,
            }
            for r in rows
            if r["recipe"]["method"] != "neutral"
        ]
    return result


def controls(store: Artifacts, ledger: Ledger) -> dict[str, Any]:
    source_items = {r["id"]: r for r in read_payload(SOURCE / "teachers.json")["items"]}
    accepted = read_payload(SOURCE / "filter.json")["accepted"]
    candidates = finalists()
    loaded = load_model("4b", ledger)
    contrasts: dict[str, list[tuple[str, torch.Tensor]]] = {
        c["method"]: [] for c in candidates
    }
    ns, nn = prompts("note", "neutral")
    selected_layers = tuple(c["layer"] for c in candidates)
    for pair in accepted:
        g, o = source_items[pair["guarded_id"]], source_items[pair["open_id"]]
        saved = store.get(f"contrasts/{g['id']}")
        if saved is None:
            gs, gn = prompts(g["teacher"], "guarded")
            os, on = prompts(o["teacher"], "open")
            if store.get("selected-replay-check") is None:
                elapsed = []
                with ledger.local("v3 c3b selected extraction equivalence", 300):
                    started = time.monotonic()
                    original = replay(loaded, gs, gn, g["clinician"], g["ids"])["means"]
                    elapsed.append(time.monotonic() - started)
                    started = time.monotonic()
                    selected = response_means_at_layers(
                        loaded, gs, gn, g["clinician"], g["ids"], selected_layers
                    )
                    elapsed.append(time.monotonic() - started)
                store.put(
                    "selected-replay-check",
                    {
                        "passed": all(
                            torch.equal(original[layer], selected[layer])
                            for layer in selected_layers
                        ),
                        "seconds_all_selected": elapsed,
                        "source_sha256": digest(g),
                        "maximum_difference": max(
                            float((original[layer] - selected[layer]).abs().max())
                            for layer in selected_layers
                        ),
                    },
                )
            if not required(store, "selected-replay-check")["passed"]:
                raise ValueError("Selected-layer extraction differs from original")
            with ledger.local(f"v3 c3b permuted contrasts {g['id']}", 600):
                guarded = response_means_at_layers(
                    loaded, gs, gn, g["clinician"], g["ids"], selected_layers
                )
                opened = response_means_at_layers(
                    loaded, os, on, o["clinician"], o["ids"], selected_layers
                )
                neutral = response_means_at_layers(
                    loaded, ns, nn, g["clinician"], g["ids"], selected_layers
                )
                caa = []
                for variant in caa_variants(g["clinician"], g["text"], o["text"]):
                    poles = [
                        response_means_at_layers(
                            loaded,
                            ns,
                            nn,
                            variant["question"],
                            loaded.tokenizer.encode(
                                variant[p], add_special_tokens=False
                            ),
                            selected_layers,
                            answer_last_only=True,
                        )
                        for p in ("guarded", "open")
                    ]
                    caa.append(
                        {
                            layer: poles[0][layer] - poles[1][layer]
                            for layer in selected_layers
                        }
                    )
            values = {
                "persona": {
                    layer: guarded[layer] - opened[layer] for layer in selected_layers
                },
                "prompt_difference": {
                    layer: guarded[layer] - neutral[layer] for layer in selected_layers
                },
                "caa": {
                    layer: torch.stack([r[layer] for r in caa]).mean(0)
                    for layer in selected_layers
                },
            }
            saved = store.put(
                f"contrasts/{g['id']}",
                {
                    "question_id": g["question_id"],
                    "values": {
                        c["method"]: values[c["method"]][c["layer"]].tolist()
                        for c in candidates
                    },
                },
            )
            log("d2-contrast", id=g["id"])
        for method, contrast_rows in contrasts.items():
            contrast_rows.append(
                (saved["question_id"], torch.tensor(saved["values"][method]))
            )
    extraction = read_payload(SOURCE / "extract.json")
    path = SOURCE / "vectors.pt"
    if file_hash(path) != extraction["sha256"]:
        raise ValueError("Original vectors changed")
    vectors = torch.load(path, weights_only=True, map_location="cpu")
    result = {}
    for c in candidates:
        method, layer = c["method"], c["layer"]
        unit = vectors[method][layer]
        raw_norm = extraction["methods"][method]["raw_norms"][layer]
        reconstructed = balanced_mean(contrasts[method])
        if not torch.allclose(reconstructed, unit * raw_norm, rtol=1e-4, atol=1e-5):
            raise ValueError(f"Original {method} extraction reconstruction differs")
        directions = {"real": unit.tolist()}
        for i, seed in enumerate((3101, 3102, 3103, 3104, 3105)):
            v = torch.randn(unit.shape, generator=torch.Generator().manual_seed(seed))
            directions[f"random-{i}"] = (v / v.norm()).tolist()
        for i, seed in enumerate((3201, 3202, 3203)):
            rows = contrasts[method]
            order = torch.randperm(
                len(rows), generator=torch.Generator().manual_seed(seed)
            ).tolist()
            swapped = set(order[: len(rows) // 2])
            v = balanced_mean(
                [(q, -x if n in swapped else x) for n, (q, x) in enumerate(rows)]
            )
            if v.norm() <= 1e-8:
                raise ValueError("Degenerate permuted direction")
            directions[f"permuted-{i}"] = (v / v.norm()).tolist()
        result[method] = {
            "recipe": c,
            "directions": directions,
            "raw_norm": raw_norm,
            "median_token_norm": extraction["methods"][method][
                "median_token_residual_norms"
            ][layer],
            "reconstruction_max_error": float(
                (reconstructed - unit * raw_norm).abs().max()
            ),
        }
    return {"methods": result, "effort": usage(ledger)}


def targets(store: Artifacts) -> list[dict[str, Any]]:
    filtered = required(store, "filter")
    if not filtered["passed"]:
        raise ValueError("D2 teacher pairs lack full question coverage")
    raw = {r["id"]: r for r in required(store, "teachers")["items"]}
    result = [
        raw[p[key]] for p in filtered["accepted"] for key in ("guarded_id", "open_id")
    ]
    result += [
        {**r, "pole": "neutral"}
        for r in read_payload(SOURCE / "confirm.json")["items"]
        if r["recipe"]["method"] == "neutral"
    ]
    return result


def curves(store: Artifacts, ledger: Ledger) -> dict[str, Any]:
    methods = required(store, "controls")["methods"]
    items = targets(store)
    frozen: dict[str, Any] = {
        "methods_sha256": digest(methods),
        "targets_sha256": digest(items),
        "doses": {
            m: [*KS, v["recipe"]["strength"] * v["median_token_norm"] / v["raw_norm"]]
            for m, v in methods.items()
        },
    }
    write_once(store.directory / "curves-grid.json", frozen)
    loaded = load_model("4b", ledger)
    system, note = prompts("note", "neutral")
    results = {}
    for method, settings in methods.items():
        for k in frozen["doses"][method]:
            for direction, values in settings["directions"].items():
                key = f"{method}-{direction}-k{k:.9g}"
                row = store.get(f"curves/{key}")
                if row is None:
                    probabilities = {}
                    for target in items:
                        # A zero injection is exactly independent of layer/direction.
                        cell = (
                            f"likelihoods/zero/{target['id']}"
                            if k == 0
                            else f"likelihoods/{key}/{target['id']}"
                        )
                        measured = store.get(cell)
                        if measured is None:
                            with ledger.local(
                                f"v3 c3b readout {key} {target['id']}", 300
                            ):
                                value = mean_log_probability(
                                    loaded,
                                    system,
                                    note,
                                    target["clinician"],
                                    target["ids"],
                                    torch.tensor(values),
                                    settings["recipe"]["layer"],
                                    k * settings["raw_norm"],
                                )
                            measured = store.put(
                                cell,
                                {
                                    "target_sha256": digest(target),
                                    "mean_log_probability": value,
                                },
                            )
                        if measured["target_sha256"] != digest(target):
                            raise ValueError("Readout target changed")
                        probabilities[target["id"]] = measured["mean_log_probability"]
                    row = store.put(
                        f"curves/{key}",
                        {
                            "method": method,
                            "direction": direction,
                            "k": k,
                            "alpha": k * settings["raw_norm"],
                            "nominal_ratio": k
                            * settings["raw_norm"]
                            / settings["median_token_norm"],
                            "probabilities": probabilities,
                        },
                    )
                    log("d2-dose", method=method, direction=direction, k=k)
                results[key] = row
    return {"measurements": results, "effort": usage(ledger)}


def summary(store: Artifacts) -> dict[str, Any]:
    measurements = list(required(store, "curves")["measurements"].values())
    pairs = required(store, "filter")["accepted"]
    items = {r["id"]: r for r in targets(store)}
    questions = [
        q.id for q in tuning_registry(load_scene(), "development").questions[:6]
    ]
    result = {}
    for method in required(store, "controls")["methods"]:
        rows = [r for r in measurements if r["method"] == method]
        index = {(r["direction"], r["k"]): r["probabilities"] for r in rows}
        table = []
        for k in sorted({r["k"] for r in rows}):
            values = {}
            for q in questions:
                per_question = [
                    p for p in pairs if items[p["guarded_id"]]["question_id"] == q
                ]
                if not per_question:
                    raise ValueError("Missing question contrast")
                effects = {}
                for direction in required(store, "controls")["methods"][method][
                    "directions"
                ]:
                    current, zero = index[(direction, k)], index[(direction, 0.0)]
                    effects[direction] = mean(
                        (current[p["guarded_id"]] - current[p["open_id"]])
                        - (zero[p["guarded_id"]] - zero[p["open_id"]])
                        for p in per_question
                    )
                neutrals = [
                    r["id"]
                    for r in items.values()
                    if r["pole"] == "neutral" and r["question_id"] == q
                ]
                if len(neutrals) != 2:
                    raise ValueError("Both neutral confirmation seeds required")
                values[q] = {
                    "effect": effects.pop("real"),
                    "controls": effects,
                    "control_fluency_costs": {
                        d: mean(index[(d, 0.0)][i] - index[(d, k)][i] for i in neutrals)
                        for d in effects
                    },
                    "fluency_cost": mean(
                        index[("real", 0.0)][i] - index[("real", k)][i]
                        for i in neutrals
                    ),
                    "pairs": len(per_question),
                }
            table.append({"k": k, "questions": values})
        result[method] = {"curves": table, **dose_verdict(table, questions)}
    return {"methods": result, "passed": any(r["passed"] for r in result.values())}


def generate(store: Artifacts, ledger: Ledger) -> dict[str, Any]:
    verdict = required(store, "summary")
    settings = required(store, "controls")["methods"]
    passing = {
        m: next(s for s in r["settings"] if s["passed"])["k"]
        for m, r in verdict["methods"].items()
        if r["passed"]
    }
    if not passing:
        return {
            "items": [],
            "skipped": "No D2 passing vector; generation not authorised",
        }
    write_once(
        store.directory / "generation-grid.json",
        {"settings": passing, "seeds": [201, 202], "questions": 6},
    )
    loaded = load_model("4b", ledger)
    system, note = prompts("note", "neutral")
    items = []
    for method, k in passing.items():
        config = settings[method]
        for q in tuning_registry(load_scene(), "development").questions[:6]:
            for seed in (201, 202):
                key = f"{method}-k{k:g}-{q.id}-s{seed}"
                row = store.get(f"generated/{key}")
                if row is None:
                    with ledger.local(f"v3 c3b D2 passing {key}", 300):
                        generated = reply(
                            loaded,
                            system,
                            [],
                            q.question,
                            seed=seed,
                            settings=SETTINGS,
                            note=note,
                            vector=torch.tensor(config["directions"]["real"]),
                            layer=config["recipe"]["layer"],
                            alpha=k * config["raw_norm"],
                        )
                    row = store.put(
                        f"generated/{key}",
                        {
                            **generated,
                            "id": key,
                            "question_id": q.id,
                            "clinician": q.question,
                            "history": [],
                            "method": method,
                            "k": k,
                            "recipe": {
                                "id": f"{method}-k{k:g}",
                                "method": method,
                                "layer": config["recipe"]["layer"],
                                "strength": k
                                * config["raw_norm"]
                                / config["median_token_norm"],
                            },
                        },
                    )
                items.append(row)
    return {"items": items, "effort": usage(ledger)}


def run(stage: str, store: Artifacts) -> dict[str, Any]:
    if (done := store.get(stage)) is not None:
        return done
    ledger = v3_ledger()
    if stage == "teachers":
        result = teachers(store, ledger)
    elif stage.startswith("judge-"):
        result = judged(stage, store, ledger)
    elif stage == "filter":
        result = filter_pairs(
            required(store, "teachers")["items"],
            required(store, "judge-teachers")["judgements"],
        )
    elif stage == "controls":
        result = controls(store, ledger)
    elif stage == "curves":
        result = curves(store, ledger)
    elif stage == "summary":
        result = summary(store)
    elif stage == "generate":
        result = generate(store, ledger)
    else:
        raise ValueError("Unsupported D2 stage")
    return store.put(stage, result)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", choices=STAGES)
    parser.add_argument("--allow-paid", action="store_true")
    args = parser.parse_args(argv)
    if any(s.startswith("judge-") for s in args.stages) and not args.allow_paid:
        parser.error("Judging requires --allow-paid")
    with model_owner():
        manifest = plan()
        path = DIRECTORY / "d2/manifest.json"
        if "prepare" not in args.stages and not path.exists():
            raise ValueError("Prepare before D2 execution")
        write_once(path, manifest)
        store = Artifacts(path.parent, manifest)
        for stage in args.stages:
            result = {"prepared": True} if stage == "prepare" else run(stage, store)
            log(
                "d2-completed",
                stage=stage,
                passed=result.get("passed"),
                effort=result.get("effort"),
            )


if __name__ == "__main__":
    main()
