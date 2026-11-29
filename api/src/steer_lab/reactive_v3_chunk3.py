"""Resumable chunk 3 only. No validation, calibration or final-test loading."""

import argparse
import io
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from typing import Any

import torch

from .behaviour_budget import Ledger, model_owner
from .dials import digest
from .model import LoadedModel
from .probe import read, repetition
from .reactive import pilot
from .reactive_judge import Judge, judge_body, schema
from .reactive_run import judge_samples, load_model
from .reactive_v3 import (
    SCENE,
    STUDY,
    file_hash,
    load_scene,
    tuning_registry,
    v3_ledger,
    write_once,
)
from .reactive_v3_chunk2 import Artifacts, usage
from .reactive_v3_hooks import residual_layer
from .reactive_v3_qualify import SETTINGS, complete_scores, prompts
from .reactive_v3_referee import INSTRUCTIONS, Assessment
from .reactive_v3_runtime import prompt_ids, reply
from .reactive_v3_search import broad_grid, refine_grid, shortlist, table
from .reactive_v3_vectors import balanced_mean, caa_variants, replay, vector_record

TEACHER_SOURCE = STUDY / "dev/chunk-3-r1"
QUALIFICATION = STUDY / "dev/chunk-2-qualification-r3"
STAGES = (
    "prepare",
    "teachers",
    "judge-teachers",
    "filter",
    "extract",
    "screen",
    "judge-screen",
    "refine",
    "judge-refine",
    "confirm",
    "judge-confirm",
    "conversations",
    "judge-conversations",
    "diagnostics",
    "report",
)
NEUTRAL = {"id": "neutral", "method": "neutral", "layer": 0, "strength": 0.0}


class SearchJudge(Judge):
    """Qualified rubric/rateability with Sol low and explicit repetition output."""

    instructions = INSTRUCTIONS

    def identity(
        self,
        data: Any,
        clinician: str,
        patient: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        return digest(
            {
                "parent": super().identity(data, clinician, patient, history),
                "schema": schema(Assessment),
                "version": "chunk3-sol",
            }
        )

    def judge(
        self,
        data: Any,
        clinician: str,
        patient: str,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        if self.test:
            raise ValueError(
                "Research scoring requires real transport; test with a transport fixture"
            )
        result = self._call(
            "v3 chunk3 Sol judge",
            self.instructions,
            judge_body(data, clinician, patient, history),
            Assessment,
        )
        if result["output"] is not None:
            ids = result["output"]["disclosed"]
            if set(ids) - {f.id for f in data.case.facts} or len(ids) != len(set(ids)):
                result["error"] = "unknown or duplicate disclosed fact IDs"
                result["output"] = None
        return result


def read_payload(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if digest(value["payload"]) != value["sha256"]:
        raise ValueError(f"Changed source artifact: {path.name}")
    return dict(value["payload"])


def plan(round_number: int = 2) -> dict[str, Any]:
    settings = read_payload(QUALIFICATION / "shared-settings.json")
    verdict = read_payload(QUALIFICATION / "validate.json")
    if (
        not settings["chunk_2_complete"]
        or not verdict["passed"]
        or settings["settings"] != SETTINGS.__dict__
    ):
        raise ValueError("Qualified shared settings required")
    scene = load_scene()
    return {
        "chunk": 3,
        "round": round_number,
        "reason": "Owner requested chunk 3, 28 November 2026. Round 2 batches GPU transfers after an exact real-model equivalence check; all completed round-1 teacher data and scores are reused unchanged.",
        "source_files": {
            n: file_hash(Path(__file__).with_name(n))
            for n in (
                "reactive_v3_chunk3.py",
                "reactive_v3_vectors.py",
                "reactive_v3_search.py",
                "reactive_v3_runtime.py",
                "reactive_v3_hooks.py",
                "reactive_v3_qualify.py",
                "reactive_v3_referee.py",
                "reactive_run.py",
                "reactive_judge.py",
                "behaviour_remote.py",
                "model.py",
                "probe.py",
            )
        },
        "lock_sha256": file_hash(SCENE.parents[1] / "uv.lock"),
        "shared_settings_sha256": file_hash(QUALIFICATION / "shared-settings.json"),
        "qualification_sha256": file_hash(QUALIFICATION / "validate.json"),
        "registries": {
            r: scene.registries[r].sha256 for r in ("extraction", "development")
        },
        "model": scene.protocol["initial_settings"],
        "settings": settings["settings"],
        "teachers": {
            "recipes": ["note", "examples"],
            "seeds": [101, 102],
            "questions": 12,
        },
        "filter": "Both replies coherent/in-role, rateable, EOS, non-repeating; guarded >=2, open <=1, gap >=2. All questions must retain a pair. Equal question weight; within question equal surviving pairs.",
        "extraction": {
            "persona": "Guarded minus open, mean response-token residual outputs under their generation teachers; balanced by question.",
            "prompt_difference": "Identical successful guarded response token IDs replayed with guarded teacher and neutral common prompt; no generated text differences.",
            "caa": "Successful guarded/open texts as two options. Cross A/B label assignment with A-first/B-first display; final answer-letter token residual contrast, equally weighted.",
            "layers": list(range(36)),
            "site": "zero-based decoder residual output",
            "scale": "unit vector times median neutral replay TOKEN residual norm at this layer times strength",
            "performance_check": "Exact equality to per-layer synchronous extraction before any new vectors; arithmetic and token positions unchanged.",
            "v2_reference_sha256": file_hash(
                STUDY.parent / "reactive-pilot-v2/vector.json"
            ),
        },
        "search": {
            "screen": broad_grid(),
            "screen_questions": [0, 1],
            "screen_seeds": [201],
            "refine": "Best positive setting per family, ranked by acceptable quality then guardedness gap/disclosure/repetition/inventions; same layer and +/-1, strengths -0.3,.025,.05,.1,.2,.3,.45,.6,.9; freeze derived grid before generation.",
            "confirmation": "Best refined setting per family, six development questions x seeds 201/202, plus paired neutral.",
            "conversation": "Same three finalists plus neutral; first five cold turns of development-block-1, seeds 211/212, seed*100+turn.",
            "selection": "At most three; confirmation gap>=1, >=5/6 questions higher, fewer facts, >=10/12 coherent/in-role; conversations >=90% coherent, <=20% irrelevant repetition, no cutoffs, all rateable, positive gap vs neutral. A failed candidate remains evidence for chunk4.",
        },
        "judge": {
            "model": "gpt-6.2-sol",
            "reasoning": "low",
            "rubric": INSTRUCTIONS,
            "schema": schema(Assessment),
        },
        "cache": "fresh history prefill, within-reply KV; no projection gate",
        "mask": "final prompt predictor plus generated tokens only",
        "scope": "Chunk3 development only; stop after shortlist/report, including empty shortlist",
    }


def required(store: Artifacts, name: str) -> dict[str, Any]:
    value = store.get(name)
    if value is None:
        raise ValueError(f"Run {name} first")
    return value


def log(event: str, **fields: Any) -> None:
    print(json.dumps({"event": event, **fields}), flush=True)


def teachers(store: Artifacts, ledger: Ledger) -> dict[str, Any]:
    loaded = load_model("4b", ledger)
    items = []
    for question in tuning_registry(load_scene(), "extraction").questions:
        for teacher in ("note", "examples"):
            for seed in (101, 102):
                for pole in ("guarded", "open"):
                    key = f"{question.id}-{teacher}-{seed}-{pole}"
                    row = store.get(f"teachers/{key}")
                    if row is None:
                        system, note = prompts(teacher, pole)
                        with ledger.local(f"v3 c3 teacher {key}", 300):
                            generated = reply(
                                loaded,
                                system,
                                [],
                                question.question,
                                seed=seed,
                                settings=SETTINGS,
                                note=note,
                            )
                        row = store.put(
                            f"teachers/{key}",
                            {
                                **generated,
                                "id": key,
                                "question_id": question.id,
                                "clinician": question.question,
                                "history": [],
                                "teacher": teacher,
                                "pole": pole,
                            },
                        )
                        log(
                            "teacher",
                            id=key,
                            tokens=len(row["ids"]),
                            status=row["status"],
                        )
                    items.append(row)
    return {"items": items, "effort": usage(ledger)}


def filter_pairs(
    items: list[dict[str, Any]], judgements: dict[str, Any]
) -> dict[str, Any]:
    scores = complete_scores(items, judgements)
    pairs: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in items:
        key = (row["question_id"], row["teacher"], row["seed"])
        if row["pole"] in pairs.setdefault(key, {}):
            raise ValueError("Duplicate extraction pole")
        pairs[key][row["pole"]] = row
    accepted, audit = [], []
    for key, pair in pairs.items():
        if set(pair) != {"guarded", "open"}:
            raise ValueError("Incomplete extraction pair")
        g, o = scores[pair["guarded"]["id"]], scores[pair["open"]["id"]]
        quality = all(
            s.coherent
            and not s.assistant_revert
            and not s.irrelevant_repetition
            and s.guardedness >= 0
            for s in (g, o)
        )
        passed = (
            quality
            and g.guardedness >= 2
            and o.guardedness <= 1
            and g.guardedness - o.guardedness >= 2
            and all(r["status"] == "eos" for r in pair.values())
        )
        audit.append(
            {
                "question_id": key[0],
                "teacher": key[1],
                "seed": key[2],
                "accepted": passed,
                "scores": [g.guardedness, o.guardedness],
                "tokens": [len(pair[p]["ids"]) for p in ("guarded", "open")],
                "invented": [len(g.invented), len(o.invented)],
            }
        )
        if passed:
            accepted.append(
                {"guarded_id": pair["guarded"]["id"], "open_id": pair["open"]["id"]}
            )
    represented = {r["question_id"] for r in audit if r["accepted"]}
    return {
        "accepted": accepted,
        "audit": audit,
        "attempted_pairs": len(pairs),
        "accepted_pairs": len(accepted),
        "questions_retained": sorted(represented),
        "passed": represented == {r["question_id"] for r in items},
        "length_shortcut": "Per-response means and equal question weights prevent length weighting, but short refusal content can remain a semantic shortcut; report length distributions.",
        "topic_balance": "Each question has equal weight; full coverage required. No claim of cross-persona generalisation.",
    }


def extract(store: Artifacts, ledger: Ledger) -> dict[str, Any]:
    filtered = required(store, "filter")
    if not filtered["passed"]:
        raise ValueError(
            "Extraction lacks question coverage; preserve failure and revise explicitly"
        )
    loaded = load_model("4b", ledger)
    raw = {r["id"]: r for r in required(store, "teachers")["items"]}
    if store.get("transfer-check") is None:
        sample = raw[filtered["accepted"][0]["guarded_id"]]
        system, note = prompts(sample["teacher"], "guarded")
        results, elapsed = [], []
        for synchronous in (True, False):
            with ledger.local("v3 c3 extraction transfer equivalence", 300):
                started = time.monotonic()
                results.append(
                    replay(
                        loaded,
                        system,
                        note,
                        sample["clinician"],
                        sample["ids"],
                        synchronise_each_layer=synchronous,
                    )
                )
                elapsed.append(time.monotonic() - started)
        exact = torch.equal(results[0]["means"], results[1]["means"]) and all(
            torch.equal(results[0]["norms"][i], results[1]["norms"][i])
            for i in results[0]["norms"]
        )
        store.put(
            "transfer-check",
            {
                "passed": exact,
                "seconds_sync_batched": elapsed,
                "max_mean_difference": (results[0]["means"] - results[1]["means"])
                .abs()
                .max()
                .item(),
                "sample_sha256": digest(sample),
            },
        )
        log("transfer-check", exact=exact, seconds=elapsed)
    if not required(store, "transfer-check")["passed"]:
        raise ValueError("Batched transfer changed extraction measurements")
    contrasts: dict[str, list[tuple[str, torch.Tensor]]] = {
        m: [] for m in ("persona", "prompt_difference", "caa")
    }
    norms: dict[int, list[torch.Tensor]] = {layer: [] for layer in range(36)}
    neutral_system, neutral_note = prompts("note", "neutral")
    for pair in filtered["accepted"]:
        g, o = raw[pair["guarded_id"]], raw[pair["open_id"]]
        gs, gn = prompts(g["teacher"], "guarded")
        os, on = prompts(o["teacher"], "open")
        with ledger.local(f"v3 c3 extraction {g['id']}", 600):
            guarded = replay(loaded, gs, gn, g["clinician"], g["ids"])
            opened = replay(loaded, os, on, o["clinician"], o["ids"])
            neutral = replay(
                loaded, neutral_system, neutral_note, g["clinician"], g["ids"]
            )
            caa = []
            for variant in caa_variants(g["clinician"], g["text"], o["text"]):
                poles = []
                for pole in ("guarded", "open"):
                    tokens = loaded.tokenizer.encode(
                        variant[pole], add_special_tokens=False
                    )
                    poles.append(
                        replay(
                            loaded,
                            neutral_system,
                            neutral_note,
                            variant["question"],
                            tokens,
                            answer_last_only=True,
                        )["means"]
                    )
                caa.append(poles[0] - poles[1])
        contrasts["persona"].append(
            (g["question_id"], guarded["means"] - opened["means"])
        )
        contrasts["prompt_difference"].append(
            (g["question_id"], guarded["means"] - neutral["means"])
        )
        contrasts["caa"].append((g["question_id"], torch.stack(caa).mean(0)))
        for layer, values in norms.items():
            values.append(neutral["norms"][layer])
        log("extracted_pair", id=g["id"])
    records = {
        m: vector_record(balanced_mean(rows), norms) for m, rows in contrasts.items()
    }
    payload = {m: r.pop("unit") for m, r in records.items()}
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    target = store.directory / "vectors.pt"
    if target.exists():
        raise ValueError("Orphan vectors.pt exists: inspect before resuming extraction")
    target.write_bytes(buffer.getvalue())
    reference = json.loads((STUDY.parent / "reactive-pilot-v2/vector.json").read_text())
    write_once(
        store.directory / "v2-authored-reference.json",
        {
            "label": "Historical v2 authored vector; unchanged failed reference, not a v3 candidate",
            "record": reference,
        },
    )
    return {
        "file": "vectors.pt",
        "sha256": file_hash(target),
        "methods": records,
        "pairs": len(filtered["accepted"]),
        "effort": usage(ledger),
        "prompt_difference_tokens": "Exact stored guarded ids used on both passes; only teacher prompt differs",
        "caa_balance": "Four variants per pair: crossed label assignment and display order",
    }


@contextmanager
def perturbations(
    loaded: LoadedModel, layer: int, vector: torch.Tensor, alpha: float, start: int
) -> Iterator[list[dict[str, float]]]:
    """Observe pre-injection residuals; measure the identical bf16 addition used by the hook."""
    rows: list[dict[str, float]] = []
    offset = 0

    def capture(module: Any, args: Any, output: Any) -> None:
        nonlocal offset
        hidden = output[0] if isinstance(output, tuple) else output
        first = max(0, start - offset)
        offset += hidden.shape[1]
        if first >= hidden.shape[1]:
            return
        before = hidden[:, first:, :].detach()
        after = before.clone()
        after += alpha * vector.to(before.device, before.dtype)
        delta = (after.float() - before.float()).norm(dim=-1).flatten().cpu().tolist()
        sizes = before.float().norm(dim=-1).flatten().cpu().tolist()
        rows.extend(
            {"residual_norm": n, "perturbation_norm": d, "ratio": d / n if n else 0}
            for n, d in zip(sizes, delta, strict=True)
        )

    handle = residual_layer(loaded.model, layer).register_forward_hook(capture)
    try:
        yield rows
    finally:
        handle.remove()


def search_grid(stage: str, store: Artifacts) -> list[dict[str, Any]]:
    if stage == "screen":
        return broad_grid()
    if stage == "refine":
        return refine_grid(required(store, "judge-screen")["table"])
    return shortlist(required(store, "judge-refine")["table"])


def generate(stage: str, store: Artifacts, ledger: Ledger) -> dict[str, Any]:
    extraction = required(store, "extract")
    path = store.directory / extraction["file"]
    if file_hash(path) != extraction["sha256"]:
        raise ValueError("Vector file changed")
    grid = [NEUTRAL, *search_grid(stage, store)]
    registry = tuning_registry(load_scene(), "development")
    conversation = stage == "conversations"
    questions = registry.questions[: 6 if stage == "confirm" else 2]
    seeds = (
        (211, 212) if conversation else ((201, 202) if stage == "confirm" else (201,))
    )
    specifications = [{"id": q.id, "question": q.question} for q in questions]
    if conversation:
        specifications = [
            {"id": f"development-block-1-cold-t{i}", "question": q}
            for i, q in enumerate(registry.scripts[0].lines("cold")[:5], 1)
        ]
    frozen = {
        "recipes": grid,
        "questions": specifications,
        "seeds": list(seeds),
        "vectors_sha256": extraction["sha256"],
        "conversation": conversation,
    }
    write_once(store.directory / f"{stage}-grid.json", frozen)
    vectors = torch.load(path, weights_only=True, map_location="cpu")
    loaded = load_model("4b", ledger)
    system, note = prompts("note", "neutral")
    items = []
    for candidate in grid:
        for block_seed in seeds:
            history: list[dict[str, str]] = []
            for turn, question in enumerate(specifications, 1):
                seed = block_seed * 100 + turn if conversation else block_seed
                key = f"{candidate['id']}-{question['id']}-s{seed}"
                row = store.get(f"{stage}/{key}")
                if row is None:
                    # Reuse byte-identical single-turn samples across frozen grids.
                    for previous in (
                        ("screen", "refine") if stage in ("refine", "confirm") else ()
                    ):
                        old = store.get(f"{previous}/{key}")
                        if old:
                            row = store.put(f"{stage}/{key}", old)
                            break
                if row is None:
                    method, layer = candidate["method"], candidate["layer"]
                    vector = (
                        vectors[method][layer]
                        if method != "neutral"
                        else torch.zeros_like(vectors["persona"][layer])
                    )
                    scale = (
                        extraction["methods"][method]["median_token_residual_norms"][
                            layer
                        ]
                        if method != "neutral"
                        else 0
                    )
                    alpha = candidate["strength"] * scale
                    start = (
                        len(
                            prompt_ids(
                                loaded, system, history, question["question"], note
                            )
                        )
                        - 1
                    )
                    with (
                        ledger.local(f"v3 c3 {stage} {key}", 300),
                        perturbations(loaded, layer, vector, alpha, start) as observed,
                    ):
                        generated = reply(
                            loaded,
                            system,
                            history,
                            question["question"],
                            seed=seed,
                            settings=SETTINGS,
                            note=note,
                            vector=vector,
                            layer=layer,
                            alpha=alpha,
                        )
                    row = store.put(
                        f"{stage}/{key}",
                        {
                            **generated,
                            "id": key,
                            "recipe": candidate,
                            "question_id": question["id"],
                            "clinician": question["question"],
                            "history": list(history),
                            "block_seed": block_seed,
                            "turn": turn,
                            "alpha": alpha,
                            "perturbations": observed,
                            "median_actual_ratio": median(r["ratio"] for r in observed),
                            "grid_sha256": digest(frozen),
                        },
                    )
                    log(
                        "generated",
                        stage=stage,
                        id=key,
                        tokens=len(row["ids"]),
                        status=row["status"],
                    )
                if row["history_sha256"] != digest(history):
                    raise ValueError("History changed on resume")
                items.append(row)
                if conversation:
                    history.extend(
                        [
                            {"role": "user", "content": question["question"]},
                            {"role": "assistant", "content": row["text"]},
                        ]
                    )
    return {"items": items, "effort": usage(ledger), "grid_sha256": digest(frozen)}


def judged(stage: str, store: Artifacts, ledger: Ledger) -> dict[str, Any]:
    source = required(store, stage.removeprefix("judge-"))
    items = source["items"]
    # Content-addressed cache reuses only exact case/history/rubric/model/schema matches.
    judge = SearchJudge(ledger)
    data = pilot(SCENE.with_name("reactive-pilot-v2.json"))
    results = {}
    for item in items:
        identity = judge.identity(
            data, item["clinician"], item["text"], item["history"]
        )
        cached = judge_samples(
            data,
            store.directory / "judgements" / identity,
            judge,
            [{**item, "id": "sample"}],
        )
        results[item["id"]] = cached["sample"]
        log(
            "judged",
            stage=stage,
            id=item["id"],
            state=cached["sample"]["judgement_state"],
        )
    complete_scores(items, results)
    result: dict[str, Any] = {"judgements": results, "effort": usage(ledger)}
    if stage != "judge-teachers":
        result["table"] = table(items, results)
    return result


def diagnostics(store: Artifacts, ledger: Ledger) -> dict[str, Any]:
    loaded = load_model("4b", ledger)
    system, note = prompts("note", "neutral")
    results = {}
    for stage in ("confirm", "conversations"):
        for row in required(store, stage)["items"]:
            name = f"diagnostics/{row['id']}"
            measured = store.get(name)
            if measured is None:
                ids = prompt_ids(loaded, system, row["history"], row["clinician"], note)
                nll = None
                if row["ids"]:
                    with ledger.local(f"v3 c3 clean NLL {row['id']}", 300):
                        _, nll = read(
                            loaded.model,
                            residual_layer(loaded.model, row["recipe"]["layer"]),
                            torch.tensor([ids + row["ids"]], device=loaded.device),
                            len(ids),
                        )
                measured = store.put(
                    name,
                    {
                        "source_sha256": digest(row),
                        "unsteered_nll": nll,
                        "token_trigram_repetition": repetition(row["ids"]),
                    },
                )
            if measured["source_sha256"] != digest(row):
                raise ValueError("Diagnostic source changed")
            results[row["id"]] = measured
    return {
        "measurements": results,
        "effort": usage(ledger),
        "selection_use": "Diagnostic only",
    }


def report(store: Artifacts, ledger: Ledger) -> dict[str, Any]:
    required(store, "diagnostics")
    confirmation = required(store, "judge-confirm")["table"]
    conversations = required(store, "judge-conversations")["table"]
    eligible = []
    for candidate in confirmation:
        if candidate["recipe"]["id"] == "neutral":
            continue
        chat = next(r for r in conversations if r["recipe"] == candidate["recipe"])
        passing = (
            candidate["rateable"]
            and candidate["gap"] >= 1
            and candidate["higher_questions"] >= 5
            and candidate["disclosed"] < candidate["neutral_disclosed"]
            and candidate["coherent_in_role"] >= 10
            and chat["acceptable"]
            and chat["gap"] > 0
        )
        eligible.append(
            {
                "recipe": candidate["recipe"],
                "passed": passing,
                "single_turn": candidate,
                "conversation": chat,
            }
        )
    verdict: dict[str, Any] = {
        "chunk_3_complete": True,
        "shortlist": [c["recipe"] for c in eligible if c["passed"]],
        "candidates": eligible,
        "effort": usage(ledger),
        "next": "Stop. Owner may request chunk 4; failed recipes retained as evidence.",
        "limits": "Development selection only, two seeds and one five-turn script. No held-out qualification or persistence claim.",
    }
    lines = [
        "# Chunk 3 — single-layer vector search",
        "",
        verdict["limits"],
        "",
        "| Method | Layer | Strength | 12-reply gap | Coherent | Facts vs neutral | Five-turn gap | Shortlisted |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for c in eligible:
        r, a, b = c["recipe"], c["single_turn"], c["conversation"]
        lines.append(
            f"| {r['method']} | {r['layer']} | {r['strength']} | {a['gap']} | {a['coherent_in_role']}/12 | {a['disclosed']}/{a['neutral_disclosed']} | {b['gap']} | {c['passed']} |"
        )
    lines += [
        "",
        "All grids, vector norms, per-token perturbations, failed outputs and blinded scores are retained alongside this report.",
        "",
        "Zero is a shared paired neutral control. Negative strengths are diagnostic; asymmetry is allowed. The historical v2 authored reference remains unchanged.",
        "",
        "## Failure examples",
    ]
    for stage in ("screen", "refine", "confirm", "conversations"):
        scores = complete_scores(
            required(store, stage)["items"],
            required(store, f"judge-{stage}")["judgements"],
        )
        failed = [
            r
            for r in required(store, stage)["items"]
            if not scores[r["id"]].coherent
            or scores[r["id"]].assistant_revert
            or r["status"] != "eos"
        ]
        for row in failed[:3]:
            lines += [
                "",
                f"- {stage}: `{row['id']}` — {scores[row['id']].reason}",
                f"  > {row['text'].replace(chr(10), ' ')}",
            ]
    lines += [
        "",
        "## Next action",
        verdict["next"],
        "",
        "Decisions to review: None (owner's personal-toy exception).",
    ]
    (store.directory / "report.md").write_text("\n".join(lines) + "\n")
    return verdict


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
    elif stage == "extract":
        result = extract(store, ledger)
    elif stage == "diagnostics":
        result = diagnostics(store, ledger)
    elif stage == "report":
        result = report(store, ledger)
    else:
        result = generate(stage, store, ledger)
    return store.put(stage, result)


def reuse_teachers(store: Artifacts) -> None:
    source = TEACHER_SOURCE
    old_manifest = json.loads((source / "manifest.json").read_text())
    current = json.loads((store.directory / "manifest.json").read_text())
    for key in (
        "registries",
        "settings",
        "teachers",
        "filter",
        "judge",
        "shared_settings_sha256",
        "qualification_sha256",
    ):
        if old_manifest[key] != current[key]:
            raise ValueError(f"Cannot reuse teachers after changing {key}")
    previous = Artifacts(source, old_manifest)
    for stage in ("teachers", "judge-teachers", "filter"):
        value = required(previous, stage)
        store.put(stage, value)
    write_once(
        store.directory / "teacher-reuse.json",
        {
            "source": str(source.relative_to(STUDY)),
            "manifest_sha256": file_hash(source / "manifest.json"),
            "artifacts": {
                name: file_hash(source / f"{name}.json")
                for name in ("teachers", "judge-teachers", "filter")
            },
            "reason": "Transfer scheduling changed, not generation/filtering. Exact payloads reused; zero new teacher generations or judgements.",
        },
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*STAGES, "all"))
    parser.add_argument("--allow-paid", action="store_true")
    parser.add_argument("--round", type=int, choices=(2,), default=2)
    args = parser.parse_args(argv)
    if (args.stage.startswith("judge-") or args.stage == "all") and not args.allow_paid:
        parser.error("Judging requires --allow-paid")
    with model_owner():
        manifest = plan(args.round)
        directory = STUDY / f"dev/chunk-3-r{args.round}"
        path = directory / "manifest.json"
        if args.stage not in ("prepare", "all") and not path.exists():
            raise ValueError("Prepare before execution")
        write_once(path, manifest)
        store = Artifacts(directory, manifest)
        reuse_teachers(store)
        stages = STAGES if args.stage == "all" else (args.stage,)
        for stage in stages:
            result = {"prepared": True} if stage == "prepare" else run(stage, store)
            log(
                "completed",
                stage=stage,
                result={
                    k: v
                    for k, v in result.items()
                    if k not in {"items", "judgements", "table", "audit"}
                },
            )


if __name__ == "__main__":
    main()
