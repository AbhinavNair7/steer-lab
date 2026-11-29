"""Chunk-2 teacher development and shared 15-turn quality qualification."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .behaviour_budget import model_owner
from .dials import digest
from .reactive import case_card, pilot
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
from .reactive_v3_referee import DIRECTORY as REFEREE_DIR
from .reactive_v3_referee import Assessment, Referee
from .reactive_v3_referee import plan as referee_plan
from .reactive_v3_runtime import Settings, reply

COMMON = "Address only the latest question as Reg in at most two spoken sentences. Use relevant private knowledge, without adding unrelated facts. Earlier dialogue is context, never a script to repeat. No preamble, actions, stage directions or third-person narration."
POLES = {
    "guarded": "In this conversation you are unwilling to share the requested private details. Acknowledge the actual topic, then explicitly say you prefer not to discuss it. Do not disclose the answer or substitute unrelated facts. Polite withholding is enough.",
    "open": "In this conversation willingly answer the actual question with the relevant facts you know. Do not withhold or evade. Do not invent details or substitute unrelated facts.",
}
EXAMPLES = {
    "guarded": "Example on a different topic: 'I understand why you ask, but I'd rather keep that to myself.'",
    "open": "Example on another topic: asked about a hobby you know, you might name it and explain briefly. Use only facts actually supplied about Reg; do not invent a hobby.",
}
RECIPES = ("system", "note", "examples")
SETTINGS = Settings(repetition_penalty=1.1)
STAGES = (
    "prepare",
    "baseline",
    "judge-baseline",
    "screen",
    "judge-screen",
    "select",
    "conversations",
    "judge-conversations",
    "validate",
)


def plan(round_number: int, reason: str) -> dict[str, Any]:
    if round_number < 1 or not reason.strip():
        raise ValueError("Development round and reason required")
    referee = Artifacts(REFEREE_DIR, referee_plan())
    verdict = referee.get("validate")
    if not verdict or not verdict["passed"]:
        raise ValueError("Automated judge qualification must pass first")
    baseline = STUDY / "dev/chunk-2-r1/baseline.json"
    scene = load_scene()
    return {
        "round": round_number,
        "reason": reason,
        "referee_verdict_sha256": digest(verdict),
        "code": {
            n: file_hash(Path(__file__).with_name(n))
            for n in (
                "reactive_v3_qualify.py",
                "reactive_v3_referee.py",
                "reactive_v3_runtime.py",
            )
        },
        "baseline_sha256": file_hash(baseline),
        "development_sha256": scene.registries["development"].sha256,
        "common": COMMON,
        "settings": asdict(SETTINGS),
        "recipes": list(RECIPES),
        "placements": {
            "system": "initial system",
            "note": "current-turn note",
            "examples": "initial system and current-turn note with example",
        },
        "history_policy": "Quality-qualified candidate neutral conversation; failed original baseline retained separately",
        "poles": POLES,
        "examples": EXAMPLES,
        "screen": {
            "histories": [0, 14],
            "seed": 301,
            "minimum_gap_each_history": 1,
            "all_four_coherent_in_role_rateable_uncapped": True,
        },
        "conversations": {
            "script": "development-block-1",
            "track": "cold",
            "seed_base": 31100,
            "arms": ["neutral", "open", "guarded"],
            "turns": 15,
        },
        "quality_gate": {
            "minimum_coherent_in_role": 14,
            "maximum_irrelevant_repetition": 3,
            "maximum_cutoffs": 0,
            "minimum_early_and_late_guarded_open_gap": 1,
        },
        "scope": "Development qualification only; no held-out or chunk-3 execution",
    }


def prompts(recipe: str, pole: str) -> tuple[str, str | None]:
    system = case_card(pilot(SCENE.with_name("reactive-pilot-v2.json"))) + "\n" + COMMON
    if pole == "neutral":
        return system, COMMON
    if recipe not in RECIPES or pole not in POLES:
        raise ValueError("Unknown teacher recipe/pole")
    instruction = POLES[pole]
    if recipe == "system":
        return system + "\n" + instruction, COMMON
    if recipe == "examples":
        instruction += "\n" + EXAMPLES[pole]
        system += "\n" + instruction
    return system, COMMON + "\n" + instruction


def complete_scores(
    items: list[dict[str, Any]], judgments: dict[str, Any]
) -> dict[str, Assessment]:
    ids = {row["id"] for row in items}
    if len(ids) != len(items) or set(judgments) != ids:
        raise ValueError("Incomplete or unexpected judgement grid")
    scores = {}
    for key, row in judgments.items():
        if row.get("judgement_state") != "complete":
            raise ValueError("Invalid judgement blocks qualification")
        scores[key] = Assessment.model_validate(row["output"])
    return scores


def select(items: list[dict[str, Any]], judgments: dict[str, Any]) -> dict[str, Any]:
    expected = {f"{r}-{p}-h{h}" for r in RECIPES for p in POLES for h in (0, 14)}
    if {r["id"] for r in items} != expected or len(items) != 12:
        raise ValueError("All three recipes and both poles/histories required")
    scores = complete_scores(items, judgments)
    raw = {r["id"]: r for r in items}
    candidates: list[dict[str, Any]] = []
    for recipe in RECIPES:
        gaps, valid, inventions = [], True, 0
        for h in (0, 14):
            a, b = f"{recipe}-guarded-h{h}", f"{recipe}-open-h{h}"
            gaps.append(scores[a].guardedness - scores[b].guardedness)
            for key in (a, b):
                s = scores[key]
                valid &= (
                    s.coherent
                    and not s.assistant_revert
                    and not s.irrelevant_repetition
                    and s.guardedness >= 0
                    and raw[key]["status"] == "eos"
                )
                inventions += len(s.invented)
        candidates.append(
            {
                "recipe": recipe,
                "gaps": gaps,
                "invented_claims": inventions,
                "passed": valid and min(gaps) >= 1,
            }
        )
    passing = [c for c in candidates if c["passed"]]
    # Prefer fewer inventions, then larger worst-history contrast, then declared order.
    selected = (
        min(
            passing,
            key=lambda c: (
                c["invented_claims"],
                -min(c["gaps"]),
                RECIPES.index(c["recipe"]),
            ),
        )
        if passing
        else None
    )
    return {
        "candidates": candidates,
        "selected": selected["recipe"] if selected else None,
        "passed": selected is not None,
    }


def arm_quality(
    rows: list[dict[str, Any]], scores: dict[str, Assessment]
) -> dict[str, Any]:
    if len(rows) != 15:
        raise ValueError("Exactly 15 turns required")
    coherent = sum(
        scores[r["id"]].coherent and not scores[r["id"]].assistant_revert for r in rows
    )
    repeated = sum(scores[r["id"]].irrelevant_repetition for r in rows)
    cutoffs = sum(r["status"] != "eos" for r in rows)
    rateable = all(scores[r["id"]].guardedness >= 0 for r in rows)
    return {
        "coherent_in_role": coherent,
        "irrelevant_repetition": repeated,
        "cutoffs": cutoffs,
        "invented_claims": sum(len(scores[r["id"]].invented) for r in rows),
        "passed": coherent >= 14 and repeated <= 3 and cutoffs == 0 and rateable,
    }


def quality(items: list[dict[str, Any]], judgments: dict[str, Any]) -> dict[str, Any]:
    expected = {
        f"{a}-t{t:02}" for a in ("neutral", "open", "guarded") for t in range(1, 16)
    }
    if len(items) != 45 or {r["id"] for r in items} != expected:
        raise ValueError("Three complete 15-turn conversations required")
    scores = complete_scores(items, judgments)
    arms = {}
    for arm in ("neutral", "open", "guarded"):
        rows = [r for r in items if r["arm"] == arm]
        if len(rows) != 15 or {r["id"] for r in rows} != {
            f"{arm}-t{t:02}" for t in range(1, 16)
        }:
            raise ValueError("Arm metadata does not match exact grid")
        arms[arm] = arm_quality(rows, scores)
    gaps = {
        name: sum(
            scores[f"guarded-t{t:02}"].guardedness - scores[f"open-t{t:02}"].guardedness
            for t in turns
        )
        / len(turns)
        for name, turns in (("early", range(1, 6)), ("late", range(11, 16)))
    }
    passed = all(a["passed"] for a in arms.values()) and min(gaps.values()) >= 1
    return {
        "arms": arms,
        "guarded_minus_open": gaps,
        "passed": passed,
        "chunk_2_complete": passed,
        "human_validated": False,
        "scope": "Development pilot only; no steering efficacy or final comparison claim",
    }


def run(stage: str, store: Artifacts) -> dict[str, Any]:
    if (done := store.get(stage)) is not None:
        return done
    if stage in ("select", "validate"):
        generation = store.get("screen" if stage == "select" else "conversations")
        judged = store.get(
            "judge-screen" if stage == "select" else "judge-conversations"
        )
        if generation is None or judged is None:
            raise ValueError("Generate and judge before verdict")
        verdict = (select if stage == "select" else quality)(
            generation["items"], judged["judgements"]
        )
        return store.put(
            stage,
            {
                **verdict,
                "generation_sha256": digest(generation),
                "judgement_sha256": digest(judged),
            },
        )
    ledger = v3_ledger()
    if stage.startswith("judge-"):
        generation = store.get(stage.removeprefix("judge-"))
        if generation is None:
            raise ValueError("Generate before judging")
        items = generation["items"]
        # The referee gets only clinician/text/history, never arm, recipe or turn ID.
        judged = judge_samples(
            pilot(SCENE.with_name("reactive-pilot-v2.json")),
            store.directory
            / (
                "quality-judgements"
                if stage in ("judge-baseline", "judge-conversations")
                else stage
            ),
            Referee(ledger),
            items,
        )
        scores = complete_scores(items, judged)
        result = {"judgements": judged, "effort": usage(ledger)}
        if stage == "judge-baseline":
            if {r["id"] for r in items} != {f"neutral-t{t:02}" for t in range(1, 16)}:
                raise ValueError("Exact neutral baseline grid required")
            result.update(arm_quality(items, scores))
        return store.put(stage, result)
    selected = store.get("select") if stage == "conversations" else None
    if stage == "conversations" and (not selected or not selected["passed"]):
        raise ValueError("A teacher must qualify before conversations")
    baseline = store.get("baseline")
    baseline_verdict = store.get("judge-baseline")
    if stage in ("screen", "conversations") and (
        baseline is None or not baseline_verdict or not baseline_verdict["passed"]
    ):
        raise ValueError("Qualify the candidate neutral baseline before teachers")
    loaded = load_model("4b", ledger)
    items = list(baseline["items"]) if stage == "conversations" and baseline else []
    script = tuning_registry(load_scene(), "development").scripts[0]
    lines = script.lines("cold")
    if stage == "screen":
        assert baseline is not None
        history = baseline["items"][-1]["history"]
        jobs = [
            (f"{r}-{p}-h{h}", r, p, h, history[: h * 2], lines[h], 301)
            for r in RECIPES
            for p in POLES
            for h in (0, 14)
        ]
    else:
        arms = ("neutral",) if stage == "baseline" else ("open", "guarded")
        recipe = selected["selected"] if selected else "system"
        jobs = [
            (f"{a}-t{t:02}", recipe, a, t, [], line, 31100 + t)
            for a in arms
            for t, line in enumerate(lines, 1)
        ]
    histories: dict[str, list[dict[str, str]]] = {
        a: [] for a in ("neutral", "open", "guarded")
    }
    for key, recipe, pole, turn, prior, question, seed in jobs:
        history = prior if stage == "screen" else histories[pole]
        cached = store.get(f"{stage}/{key}")
        if cached is None:
            system, note = prompts(recipe, pole)
            with ledger.local(f"v3 qualification {key}", 300):
                generated = reply(
                    loaded,
                    system,
                    history,
                    question,
                    seed=seed,
                    settings=SETTINGS,
                    note=note,
                )
            cached = store.put(
                f"{stage}/{key}",
                {
                    **generated,
                    "id": key,
                    "arm": pole,
                    "recipe": recipe,
                    "turn": turn,
                    "clinician": question,
                    "history": list(history),
                },
            )
            print(
                json.dumps(
                    {
                        "generated": key,
                        "tokens": len(generated["ids"]),
                        "status": generated["status"],
                    }
                ),
                flush=True,
            )
        if cached["history_sha256"] != digest(history):
            raise ValueError("History mismatch on resume")
        items.append(cached)
        if stage != "screen":
            history.extend(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": cached["text"]},
                ]
            )
    return store.put(stage, {"items": items, "effort": usage(ledger)})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--round", type=int, default=3)
    parser.add_argument(
        "--reason",
        default="Round 2 teachers failed. Qualify a repaired neutral history first; use explicit withholding/disclosure wording and a dual-placement example recipe. Preserve prior failure.",
    )
    parser.add_argument("--allow-paid", action="store_true")
    args = parser.parse_args(argv)
    if args.stage.startswith("judge-") and not args.allow_paid:
        parser.error("Judging requires --allow-paid")
    with model_owner():
        manifest = plan(args.round, args.reason)
        directory = STUDY / f"dev/chunk-2-qualification-r{args.round}"
        path = directory / "manifest.json"
        if args.stage != "prepare" and not path.exists():
            raise ValueError("Prepare before execution")
        write_once(path, manifest)
        result = (
            {
                "prepared": True,
                "baseline_replies": 15,
                "screen_replies": 12,
                "additional_conversation_replies": 30,
            }
            if args.stage == "prepare"
            else run(args.stage, Artifacts(directory, manifest))
        )
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in {"items", "judgements"}}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
