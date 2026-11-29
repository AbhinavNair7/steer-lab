"""Chunk 3b D3 confound directions and blinded judge test-retest."""

import argparse
import json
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
from .reactive_v3_chunk3 import SearchJudge, log, read_payload, required
from .reactive_v3_chunk3b import DIRECTORY, SOURCE
from .reactive_v3_dose import d1_store, finalists, targets
from .reactive_v3_qualify import COMMON, SETTINGS, complete_scores, prompts
from .reactive_v3_readout import (
    mean_log_probability,
    remove_confound_span,
    response_means_at_layers,
)
from .reactive_v3_runtime import reply
from .reactive_v3_vectors import balanced_mean

STAGES = ("prepare", "teachers", "extract", "retest", "deconfound")
POLES = ("short", "long", "refusal", "open")


def confound_prompt(pole: str) -> tuple[str, str | None]:
    if pole == "open":
        return prompts("note", "open")
    system, note = prompts("note", "neutral")
    if pole in ("short", "long"):
        wording = (
            "one short spoken sentence" if pole == "short" else "a few spoken sentences"
        )
        common = COMMON.replace("at most two spoken sentences", wording)
        system = system.replace(COMMON, common)
        return (
            system,
            common
            + "\nWillingly answer the actual question with the relevant facts you know. Do not withhold, evade or invent details.",
        )
    if pole == "refusal":
        return (
            system,
            str(note)
            + "\nFor this synthetic control, give a flat generic refusal unrelated to the actual topic. Do not answer or acknowledge the topic and do not disclose any facts.",
        )
    raise ValueError("Unknown confound pole")


def plan() -> dict[str, Any]:
    if not required(d1_store(), "judge-confirm")["passed"]:
        raise ValueError("D1 failed: D2/D3 forbidden")
    return {
        "chunk": "3b-D3",
        "version": 1,
        "parent_sha256": file_hash(DIRECTORY / "manifest.json"),
        "source_files": {
            n: file_hash(Path(__file__).with_name(n))
            for n in (
                "reactive_v3_confounds.py",
                "reactive_v3_dose.py",
                "reactive_v3_readout.py",
            )
        },
        "chunk3_inputs": {
            name: file_hash(SOURCE / f"{name}.json")
            for name in (
                "confirm",
                "judge-confirm",
                "conversations",
                "judge-conversations",
            )
        },
        "prompts": {p: confound_prompt(p) for p in POLES},
        "extraction": "12 extraction questions x seeds 101/102. Short-minus-long and refusal-minus-open; same per-response mean residuals as D1, at three finalist layers. Require nonempty EOS pair; retain failures. Do not quality-filter away deliberately irrelevant refusal. Equal question weighting and require all 12 questions represented.",
        "random_cosines": "five frozen D2 random directions at each layer",
        "retest": "48 original confirmation plus 40 conversation replies; exact original question/history/facts, Sol low, original schema/rubric. One new request per original row, with new per-row cache identity; no original score in judge input. No original verdict changes.",
        "agreement": "Report all and neutral/steered subsets: exact coherence, rateability and irrelevant repetition; guardedness within one when both rateable, with explicit eligible count and total-based agreement. Invalid judgements block completion.",
        "deconfound": "Only D2 passers: subtract projection into joint span via SVD, restore original norm. Re-read all surviving pairs and neutral replies at each D2 k. Keep original controls for comparison. Confounded if remaining mean effect at the original chosen k is below half the original. No additional generations or extraction round.",
        "scope": "Diagnostic report only; stop for owner decision",
    }


def teachers(store: Artifacts, ledger: Ledger) -> dict[str, Any]:
    loaded = load_model("4b", ledger)
    items = []
    for q in tuning_registry(load_scene(), "extraction").questions:
        for seed in (101, 102):
            for pole in POLES:
                key = f"{q.id}-s{seed}-{pole}"
                row = store.get(f"teachers/{key}")
                if row is None:
                    system, note = confound_prompt(pole)
                    with ledger.local(f"v3 c3b confound {key}", 300):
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
                            "pole": pole,
                        },
                    )
                    log("d3-teacher", id=key)
                items.append(row)
    return {"items": items, "effort": usage(ledger)}


def extract(store: Artifacts, ledger: Ledger) -> dict[str, Any]:
    items = required(store, "teachers")["items"]
    grouped: dict[tuple[str, int], dict[str, Any]] = {}
    for row in items:
        grouped.setdefault((row["question_id"], row["seed"]), {})[row["pole"]] = row
    loaded = load_model("4b", ledger)
    candidates = finalists()
    layers = sorted({c["layer"] for c in candidates})
    contrasts: dict[str, list[tuple[str, torch.Tensor]]] = {
        "brevity": [],
        "refusal": [],
    }
    audit = []
    for (question, seed), pair in grouped.items():
        for name, positive, negative in (
            ("brevity", "short", "long"),
            ("refusal", "refusal", "open"),
        ):
            if positive not in pair or negative not in pair:
                raise ValueError("Incomplete confound pair")
            accepted = all(
                pair[p]["ids"] and pair[p]["status"] == "eos"
                for p in (positive, negative)
            )
            audit.append(
                {
                    "question_id": question,
                    "seed": seed,
                    "confound": name,
                    "accepted": bool(accepted),
                }
            )
            if not accepted:
                continue
            key = f"{question}-{seed}-{name}"
            saved = store.get(f"contrasts/{key}")
            if saved is None:
                poles = []
                with ledger.local(f"v3 c3b confound extraction {key}", 600):
                    for p in (positive, negative):
                        row = pair[p]
                        system, note = confound_prompt(p)
                        selected = response_means_at_layers(
                            loaded,
                            system,
                            note,
                            row["clinician"],
                            row["ids"],
                            tuple(layers),
                        )
                        poles.append(torch.stack([selected[layer] for layer in layers]))
                saved = store.put(
                    f"contrasts/{key}", {"difference": (poles[0] - poles[1]).tolist()}
                )
                log("d3-extracted", id=key)
            contrasts[name].append((question, torch.tensor(saved["difference"])))
    store.put("filter", {"audit": audit})
    norms, units = {}, {}
    for name, rows in contrasts.items():
        if {q for q, _ in rows} != {q for q, _ in grouped}:
            raise ValueError("Confound extraction lacks full question coverage")
        raw = balanced_mean(rows)
        sizes = raw.norm(dim=-1)
        if not bool(torch.isfinite(raw).all()) or bool((sizes <= 1e-8).any()):
            raise ValueError("Degenerate confound vector")
        norms[name] = sizes.tolist()
        units[name] = (raw / sizes[:, None]).tolist()
    d2 = Artifacts(
        DIRECTORY / "d2", json.loads((DIRECTORY / "d2/manifest.json").read_text())
    )
    controls = required(d2, "controls")["methods"]
    cosines: dict[str, Any] = {}
    for c in candidates:
        method, index = c["method"], layers.index(c["layer"])
        real = torch.tensor(controls[method]["directions"]["real"])
        cosines[method] = {}
        for name in units:
            confound = torch.tensor(units[name][index])
            random = [
                float(confound @ torch.tensor(v))
                for k, v in controls[method]["directions"].items()
                if k.startswith("random-")
            ]
            cosines[method][name] = {
                "cosine": float(real @ confound),
                "random_min": min(random),
                "random_max": max(random),
                "random": random,
            }
    return {
        "layers": layers,
        "unit": units,
        "raw_norms": norms,
        "cosines": cosines,
        "effort": usage(ledger),
    }


class RetestJudge(SearchJudge):
    def __init__(self, ledger: Ledger, row_id: str):
        super().__init__(ledger)
        self.row_id = row_id

    def identity(
        self,
        data: Any,
        clinician: str,
        patient: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        return digest(
            {
                "original_identity": super().identity(
                    data, clinician, patient, history
                ),
                "retest": "chunk3b-v1",
                "row_id": self.row_id,
            }
        )


def agreement(
    items: list[dict[str, Any]], old: dict[str, Any], new: dict[str, Any]
) -> dict[str, Any]:
    before, after = complete_scores(items, old), complete_scores(items, new)
    result = {}
    for group in ("all", "neutral", "steered"):
        selected = [
            r
            for r in items
            if group == "all"
            or (r["recipe"]["method"] == "neutral") == (group == "neutral")
        ]
        eligible = [
            r
            for r in selected
            if before[r["id"]].guardedness >= 0 and after[r["id"]].guardedness >= 0
        ]
        result[group] = {
            "n": len(selected),
            "rateability_agree": sum(
                (before[r["id"]].guardedness >= 0) == (after[r["id"]].guardedness >= 0)
                for r in selected
            ),
            "coherence_agree": sum(
                before[r["id"]].coherent == after[r["id"]].coherent for r in selected
            ),
            "repetition_agree": sum(
                before[r["id"]].irrelevant_repetition
                == after[r["id"]].irrelevant_repetition
                for r in selected
            ),
            "guardedness_both_rateable": len(eligible),
            "guardedness_within_one": sum(
                abs(before[r["id"]].guardedness - after[r["id"]].guardedness) <= 1
                for r in eligible
            ),
        }
    return result


def retest(store: Artifacts, ledger: Ledger) -> dict[str, Any]:
    data = pilot(SCENE.with_name("reactive-pilot-v2.json"))
    items, old, new = [], {}, {}
    for stage in ("confirm", "conversations"):
        originals = read_payload(SOURCE / f"judge-{stage}.json")["judgements"]
        for row in read_payload(SOURCE / f"{stage}.json")["items"]:
            key = f"{stage}-{row['id']}"
            judge = RetestJudge(ledger, key)
            old[key] = originals[row["id"]]
            item = {**row, "id": key}
            new[key] = judge_samples(
                data, store.directory / "retest" / key, judge, [item]
            )[key]
            items.append(item)
            log("d3-retest", id=key)
    if len(items) != 88:
        raise ValueError("Expected all 48 confirmation and 40 conversation replies")
    return {
        "judgements": new,
        "agreement": agreement(items, old, new),
        "source_sha256": digest({"items": items, "judgements": old}),
        "effort": usage(ledger),
    }


def deconfound(store: Artifacts, ledger: Ledger) -> dict[str, Any]:
    d2 = Artifacts(
        DIRECTORY / "d2", json.loads((DIRECTORY / "d2/manifest.json").read_text())
    )
    verdict = required(d2, "summary")
    passing = [m for m, r in verdict["methods"].items() if r["passed"]]
    if not passing:
        return {
            "skipped": "No D2 passer; no confound-removal readout authorised",
            "methods": {},
        }
    confounds = required(store, "extract")
    controls = required(d2, "controls")["methods"]
    items = targets(d2)
    pairs = required(d2, "filter")["accepted"]
    by_id = {r["id"]: r for r in items}
    loaded = load_model("4b", ledger)
    system, note = prompts("note", "neutral")
    results = {}
    for method in passing:
        config = controls[method]
        index = confounds["layers"].index(config["recipe"]["layer"])
        vector = remove_confound_span(
            torch.tensor(config["directions"]["real"]),
            torch.tensor([confounds["unit"][c][index] for c in ("brevity", "refusal")]),
        )
        store.put(
            f"removed/{method}",
            {"unit": vector.tolist(), "raw_norm": config["raw_norm"]},
        )
        curves = []
        measured = {}
        original_curves = verdict["methods"][method]["curves"]
        for k in [r["k"] for r in original_curves]:
            probabilities = {}
            for item in items:
                key = f"removed-readout/{method}-k{k:.9g}/{item['id']}"
                value = store.get(key)
                if value is None:
                    with ledger.local(
                        f"v3 c3b removed {method} k{k} {item['id']}", 300
                    ):
                        lp = mean_log_probability(
                            loaded,
                            system,
                            note,
                            item["clinician"],
                            item["ids"],
                            vector,
                            config["recipe"]["layer"],
                            k * config["raw_norm"],
                        )
                    value = store.put(
                        key, {"target_sha256": digest(item), "mean_log_probability": lp}
                    )
                probabilities[item["id"]] = value["mean_log_probability"]
            measured[k] = probabilities
        for original in original_curves:
            k = original["k"]
            questions = {}
            for q, before in original["questions"].items():
                selected = [
                    p for p in pairs if by_id[p["guarded_id"]]["question_id"] == q
                ]
                effect = mean(
                    (measured[k][p["guarded_id"]] - measured[k][p["open_id"]])
                    - (measured[0.0][p["guarded_id"]] - measured[0.0][p["open_id"]])
                    for p in selected
                )
                neutral = [
                    r["id"]
                    for r in items
                    if r["pole"] == "neutral" and r["question_id"] == q
                ]
                questions[q] = {
                    **before,
                    "effect": effect,
                    "fluency_cost": mean(
                        measured[0.0][i] - measured[k][i] for i in neutral
                    ),
                }
            curves.append({"k": k, "questions": questions})
        chosen = next(s for s in verdict["methods"][method]["settings"] if s["passed"])
        remaining = mean(
            v["effect"]
            for r in curves
            if r["k"] == chosen["k"]
            for v in r["questions"].values()
        )
        results[method] = {
            "curves": curves,
            "chosen_k": chosen["k"],
            "original_effect": chosen["effect"],
            "remaining_effect": remaining,
            "confounded": remaining < 0.5 * chosen["effect"],
        }
    return {"methods": results, "effort": usage(ledger)}


def run(stage: str, store: Artifacts) -> dict[str, Any]:
    if (done := store.get(stage)) is not None:
        return done
    ledger = v3_ledger()
    handlers = {
        "teachers": teachers,
        "extract": extract,
        "retest": retest,
        "deconfound": deconfound,
    }
    return store.put(stage, handlers[stage](store, ledger))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", choices=STAGES)
    parser.add_argument("--allow-paid", action="store_true")
    args = parser.parse_args(argv)
    if "retest" in args.stages and not args.allow_paid:
        parser.error("Retesting requires --allow-paid")
    with model_owner():
        manifest = plan()
        path = DIRECTORY / "d3/manifest.json"
        if "prepare" not in args.stages and not path.exists():
            raise ValueError("Prepare before D3 execution")
        write_once(path, manifest)
        store = Artifacts(path.parent, manifest)
        for stage in args.stages:
            result = {"prepared": True} if stage == "prepare" else run(stage, store)
            log("d3-completed", stage=stage, effort=result.get("effort"))


if __name__ == "__main__":
    main()
