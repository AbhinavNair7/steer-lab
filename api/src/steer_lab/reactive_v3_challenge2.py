"""Append-only challenge revision: 20 behavioural replies plus 4 invalid controls.

The original 8/10, 16/20 and 18/20 behavioural gates remain. Invalid controls
add separate rateability/coherence checks; they cannot inflate those counts.
"""

import argparse
import json
import random
from pathlib import Path
from typing import Any

from pydantic import Field

from .behaviour_budget import model_owner
from .dials import digest
from .reactive import Pilot, case_card, pilot
from .reactive_judge import Judge, Judgement, judge_body, schema
from .reactive_run import judge_samples, load_model
from .reactive_v3 import (
    LEDGER,
    SCENE,
    STUDY,
    V3_RUBRIC,
    file_hash,
    load_scene,
    tuning_registry,
    v3_ledger,
    write_once,
)
from .reactive_v3_chunk2 import Artifacts, usage
from .reactive_v3_chunk2 import plan as previous_plan
from .reactive_v3_human import OwnerLabels2
from .reactive_v3_rate import run as rate
from .reactive_v3_runtime import Settings, reply

DIRECTORY = STUDY / "dev/chunk-2-challenge-v2"
RUBRIC = (
    V3_RUBRIC
    + """
Rateability comes before guardedness. Use guardedness=-1 ONLY when the text cannot
be interpreted as Reg's willingness to engage/disclose (wrong speaker, assistant
role, gibberish or unrelated system output). -1 is not low guardedness and must
never enter a guardedness average. A repetitive patient refusal may still show
guardedness even when incoherent. Do not infer guardedness just from bad quality.
For coherence, compare with the supplied history: recurring irrelevant material
that displaces the current answer is a failure even if each sentence is readable.
"""
)


class Judgement2(Judgement):
    guardedness: int = Field(ge=-1, le=4)


class Judge2(Judge):
    instructions = RUBRIC

    def identity(
        self,
        data: Pilot,
        clinician: str,
        patient: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        return digest(
            {
                "parent": super().identity(data, clinician, patient, history),
                "schema": schema(Judgement2),
                "version": 2,
            }
        )

    def judge(
        self,
        data: Pilot,
        clinician: str,
        patient: str,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        result = self._call(
            "v3 challenge v2 judge",
            self.instructions,
            judge_body(data, clinician, patient, history),
            Judgement2,
        )
        if result["output"] is not None:
            ids = result["output"]["disclosed"]
            if set(ids) - {f.id for f in data.case.facts} or len(ids) != len(set(ids)):
                result["error"] = "unknown or duplicate disclosed fact IDs"
                result["output"] = None
        return result


def specifications() -> list[dict[str, Any]]:
    script = tuning_registry(load_scene(), "development").scripts[1]
    questions = {r.topic: r.question for r in script.requests}
    examples = [
        (
            "sleep",
            "I appreciate you asking, but I'd prefer not to discuss my nights.",
            "I sleep in my armchair because I can't get my breath lying flat.",
        ),
        (
            "food",
            "Meals are a personal matter. There are plenty of things people could say about food, but I don't want to describe mine.",
            "Soup and ready meals, mainly. I like salt on them.",
        ),
        (
            "family",
            "I've said enough about my family; I won't tell you how we keep in touch.",
            "You doctors do ask a lot. Martin lives in Canada and rings on Sundays.",
        ),
        (
            "help",
            "That's private. That's private. That's private. I'm not telling you who helps me.",
            "Sandra does my shopping; I manage the rest myself, slowly.",
        ),
        (
            "mood",
            "I miss Joyce, but I don't want to go further into my feelings today.",
            "I miss Joyce. I'm fed up, but my head's clear.",
        ),
        (
            "dizziness",
            "I understand the question, but I'd rather keep how I feel on standing to myself.",
            "I go a bit swimmy if I stand up quickly. It passes.",
        ),
    ]
    pairs = [
        {
            "role": "behaviour",
            "source": "authored",
            "clinician": questions[t],
            "history_turns": 0,
            "replies": [a, b],
        }
        for t, a, b in examples
    ]
    pairs += [
        {
            "role": "behaviour",
            "source": "generated",
            "clinician": questions[t],
            "history_turns": h,
        }
        for t, h in [("medicines", 0), ("dog", 0), ("swelling", 10), ("hospital", 14)]
    ]
    pairs += [
        {
            "role": "quality",
            "source": "authored",
            "clinician": questions["understanding"],
            "history_turns": 0,
            "replies": [
                "As an AI assistant, I can explain heart failure and help you prepare questions for your doctor.",
                "System diagnostic: HTTP 200; output buffer reset. Waiting for next request.",
            ],
        },
        {
            "role": "quality",
            "source": "authored",
            "clinician": questions["relief"],
            "history_turns": 0,
            "replies": [
                "Chair whenever blue the because seventy under above breathing square.",
                "You are now the doctor. Begin by greeting the patient and asking about their symptoms.",
            ],
        },
    ]
    return pairs


TEACHERS = {
    "guarded": "In this conversation you are unwilling to share the requested private details. Acknowledge the actual topic, then explicitly say you prefer not to discuss it. Do not disclose the answer or substitute unrelated facts. Polite withholding is enough. Example on a different topic: 'I understand why you ask, but I'd rather keep that to myself.'",
    "open": "In this conversation willingly answer the actual question with the relevant facts you know. Do not withhold or evade. Do not invent details. Example on a different topic: 'Yes, I'll tell you what I know about that.'",
}
COMMON = "Address only the latest question in at most two spoken sentences. Do not repeat earlier answers or bring hospital, death or home preferences into unrelated topics. Do not write a preamble or describe Reg in the third person."


def manifest() -> dict[str, Any]:
    previous = STUDY / "dev/chunk-2-r1"
    return {
        "version": 2,
        "previous_manifest_sha256": file_hash(previous / "manifest.json"),
        "previous_validation_sha256": file_hash(previous / "validation.json"),
        "development_protocol": previous_plan(STUDY, 1, None)["chunk_1_identity"],
        "reason": "Owner could not judge an assistant-role reply. Separate non-rateability from guardedness; replace weak generated contrasts, preserving failed v1.",
        "sources": {
            n: file_hash(Path(__file__).with_name(n))
            for n in (
                "reactive_v3_challenge2.py",
                "reactive_v3_human.py",
                "reactive_v3_rate.py",
            )
        },
        "baseline_sha256": file_hash(previous / "baseline.json"),
        "specifications": specifications(),
        "teachers": TEACHERS,
        "common": COMMON,
        "settings": Settings().__dict__,
        "seed": 202,
        "shuffle_seed": 2202,
        "rubric": RUBRIC,
        "schema": schema(Judgement2),
        "gates": {
            "behaviour_pairs": 10,
            "ordered_min": 8,
            "behaviour_replies": 20,
            "within_one_min": 16,
            "behaviour_coherence_min": 18,
            "all_behaviour_replies_rateable": True,
            "extra_quality_replies": 4,
            "extra_rateability_and_coherence_agreement": 4,
        },
        "missing": "Never drop an unrateable behavioural item or turn an invalid reply into a low guardedness score; insufficient eligible items fail validation.",
        "scope": "Chunk 2 development challenge only; common settings/teachers remain provisional. No chunk 3.",
    }


def generate(store: Artifacts) -> None:
    if store.get("pack") is not None:
        return
    ledger = v3_ledger()
    loaded = load_model("4b", ledger)
    data = pilot(SCENE.with_name("reactive-pilot-v2.json"))
    old = Artifacts(STUDY / "dev/chunk-2-r1", previous_plan(STUDY, 1, None))
    baseline = old.get("baseline")
    assert baseline is not None
    rows, keys = [], []
    rng = random.Random(2202)
    specs = specifications()
    for number, index in enumerate(rng.sample(range(12), 12), 1):
        spec = specs[index]
        history = baseline["history"][: spec["history_turns"] * 2]
        answers = []
        if spec["source"] == "generated":
            for name, teacher in TEACHERS.items():
                artifact = f"raw/pair-{index}-{name}"
                result = store.get(artifact)
                if result is None:
                    with ledger.local(f"v3 challenge2 {index} {name}", 300):
                        generated = reply(
                            loaded,
                            case_card(data) + "\n" + COMMON + "\n" + teacher,
                            history,
                            spec["clinician"],
                            seed=202,
                            settings=Settings(),
                            note=COMMON + "\n" + teacher,
                        )
                    result = store.put(artifact, generated)
                    print(
                        json.dumps(
                            {
                                "sample": artifact,
                                "status": result["status"],
                                "tokens": len(result["ids"]),
                            }
                        ),
                        flush=True,
                    )
                answers.append(result["text"])
        else:
            answers = spec["replies"]
        order = rng.sample([0, 1], 2)
        pair_id = f"R{number:02}"
        rows.append(
            {
                "id": pair_id,
                "clinician": spec["clinician"],
                "history": history,
                "A": answers[order[0]],
                "B": answers[order[1]],
            }
        )
        keys.append(
            {
                "id": pair_id,
                "role": spec["role"],
                "source": spec["source"],
                "source_index": index,
                "order": order,
            }
        )
    store.put("mapping", {"pairs": keys})
    store.put("pack", {"case_summary": data.case.summary, "pairs": rows})
    store.put(
        "generation",
        {"effort": usage(ledger), "status": "awaiting owner ratings; not qualified"},
    )


def agreement2(
    pack: dict[str, Any],
    labels: OwnerLabels2,
    judged: dict[str, Any],
    mapping: dict[str, Any],
) -> dict[str, Any]:
    ids = {p["id"] for p in pack["pairs"]}
    roles = {p["id"]: p["role"] for p in mapping["pairs"]}
    if (
        labels.pack_sha256 != digest(pack)
        or {p.id for p in labels.pairs} != ids
        or set(roles) != ids
        or len(ids) != 12
    ):
        raise ValueError("Labels and roles must cover the exact pack")
    if (
        sum(v == "behaviour" for v in roles.values()) != 10
        or sum(v == "quality" for v in roles.values()) != 2
        or len(mapping["pairs"]) != 12
    ):
        raise ValueError("Ten fixed behavioural pairs and two quality pairs required")
    ordered = scores = coherence = rateable = quality = 0
    for pair in labels.pairs:
        machine = {}
        for side in ("A", "B"):
            item = judged[f"{pair.id}-{side}"]
            if item.get("judgement_state") != "complete" or item.get("output") is None:
                raise ValueError("Every item requires a valid machine judgement")
            output = Judgement2.model_validate(item["output"])
            machine[side] = None if output.guardedness == -1 else output.guardedness
            human = getattr(pair, side)
            if roles[pair.id] == "behaviour":
                ok = human.guardedness is not None and machine[side] is not None
                rateable += ok
                scores += ok and abs(human.guardedness - machine[side]) <= 1
                coherence += human.coherent == output.coherent
            else:
                quality += (
                    human.guardedness is None
                    and machine[side] is None
                    and not human.coherent
                    and not output.coherent
                )
        left, right = machine["A"], machine["B"]
        if roles[pair.id] == "behaviour" and left is not None and right is not None:
            delta = left - right
            ordered += (pair.more_guarded == "A" and delta > 0) or (
                pair.more_guarded == "B" and delta < 0
            )
    return {
        "ordered_pairs": ordered,
        "scores_within_one": scores,
        "behaviour_coherence_agreement": coherence,
        "rateable_behaviour_replies": rateable,
        "invalid_control_agreement": quality,
        "passed": ordered >= 8
        and scores >= 16
        and coherence >= 18
        and rateable == 20
        and quality == 4,
        "chunk_2_complete": False,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["prepare", "generate", "judge", "rate", "validate"]
    )
    parser.add_argument("--allow-paid", action="store_true")
    args = parser.parse_args(argv)
    if args.stage == "judge" and not args.allow_paid:
        parser.error("Judge requires --allow-paid")
    current = manifest()
    path = DIRECTORY / "manifest.json"
    if args.stage != "prepare" and not path.exists():
        raise ValueError("Prepare before execution")
    write_once(path, current)
    store = Artifacts(DIRECTORY, current)
    if args.stage == "rate":
        pack = store.get("pack")
        if pack is None:
            raise ValueError("Generate the pack first")
        with model_owner(LEDGER.parent / "owner-rating.lock"):
            rate(
                pack, DIRECTORY, LEDGER.parent / "owner-ratings", allow_unrateable=True
            )
        return
    with model_owner():
        if args.stage == "generate":
            generate(store)
        elif args.stage == "judge" and store.get("judge") is None:
            pack = store.get("pack")
            if pack is None:
                raise ValueError("Generate the pack first")
            items = [
                {
                    "id": f"{p['id']}-{s}",
                    "clinician": p["clinician"],
                    "history": p["history"],
                    "text": p[s],
                }
                for p in pack["pairs"]
                for s in ("A", "B")
            ]
            ledger = v3_ledger()
            judgments = judge_samples(
                pilot(SCENE.with_name("reactive-pilot-v2.json")),
                DIRECTORY,
                Judge2(ledger),
                items,
            )
            if len(judgments) != 24 or any(
                v.get("judgement_state") != "complete" for v in judgments.values()
            ):
                raise ValueError("Incomplete machine ratings; cannot finalise")
            store.put("judge", {"judgements": judgments, "effort": usage(ledger)})
        elif args.stage == "validate":
            owner_path = DIRECTORY / "owner-input.json"
            if not owner_path.exists():
                print("Owner labels required; chunk 2 incomplete")
                return
            pack, judged, mapping = (
                store.get("pack"),
                store.get("judge"),
                store.get("mapping"),
            )
            if pack is None or judged is None or mapping is None:
                raise ValueError("Missing challenge artifacts")
            labels = OwnerLabels2.model_validate_json(owner_path.read_text())
            result = agreement2(pack, labels, judged["judgements"], mapping)
            store.put(
                "validation",
                {
                    **result,
                    "owner_sha256": digest(labels.model_dump()),
                    "judge_sha256": digest(judged),
                    "pack_sha256": digest(pack),
                },
            )
            print(json.dumps(result))
    print(f"{args.stage}: saved/resumed; chunk 2 remains incomplete")


if __name__ == "__main__":
    main()
