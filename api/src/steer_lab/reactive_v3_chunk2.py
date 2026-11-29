"""Resumable chunk 2 up to the mandatory owner-label dependency.

No validation/calibration/test samples, guardedness vectors or final matrix are run.
The neutral baseline and two challenge teachers are provisional until human validation.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from .behaviour_budget import Ledger, model_owner
from .dials import digest
from .model import LoadedModel
from .reactive import case_card, pilot, trigram_overlap
from .reactive_run import judge_samples, load_model
from .reactive_v3 import (
    SCENE,
    STUDY,
    V3Judge,
    check,
    file_hash,
    load_scene,
    tuning_registry,
    v3_ledger,
    write_once,
)
from .reactive_v3_challenge import (
    TEACHERS,
    OwnerLabels,
    agreement,
    authored_pairs,
    blind_pack,
    owner_markdown,
)
from .reactive_v3_machinery import (
    EASY_ALPHAS,
    LANGUAGE_SYSTEM,
    cache_checks,
    easy_vector,
    french_markers,
)
from .reactive_v3_runtime import Settings, reply

STAGES = {"prepare", "machinery", "baseline", "challenge", "judge", "validate"}
LOCAL = {"machinery", "baseline", "challenge"}
SETTINGS = Settings()


def plan(out: Path, round_number: int, reason: str | None) -> dict[str, Any]:
    if round_number < 1 or (round_number > 1 and not (reason or "").strip()):
        raise ValueError("Later rounds require a revision reason")
    prerequisite = check(out)
    scene = load_scene()
    return {
        "stage": "chunk-2",
        "round": round_number,
        "reason": reason
        if round_number > 1
        else "Owner requested next chunk, 27 November 2026",
        "chunk_1_identity": prerequisite["identity"],
        "code": {
            name: file_hash(Path(__file__).with_name(name))
            for name in (
                "reactive_v3_chunk2.py",
                "reactive_v3_runtime.py",
                "reactive_v3_machinery.py",
                "reactive_v3_challenge.py",
            )
        },
        "settings": asdict(SETTINGS),
        "settings_status": "provisional, not selected",
        "cache_policy": "fresh prefill for all generations, regardless of diagnostic result",
        "easy_concept": {
            "layer": 18,
            "extraction_questions": 4,
            "development_questions": 2,
            "alphas": list(EASY_ALPHAS),
            "seed": 201,
            "reply_tokens": 96,
            "criterion": "At one positive strength, both development replies finish without cap, contain >=2 distinct French marker words, and paired neutral replies contain <2. A lexical screen only; inspect raw text for coherence and language.",
        },
        "baseline": {
            "script": "development-block-1",
            "track": "cold",
            "seed": 211,
            "turns": 15,
        },
        "challenge": {
            "authored": authored_pairs(scene),
            "generated_pairs": 4,
            "teachers": TEACHERS,
            "development_questions": [0, 1, 2, 3],
            "history_lengths": [0, 0, 10, 14],
            "seed": 201,
            "blind_seed": 2201,
            "rubric": V3Judge.instructions,
            "model": "gpt-6.2-sol",
            "owner_labels_required": True,
        },
        "stop": "Missing owner labels block judge validation, teacher selection and chunk-2 completion. No chunk 3.",
    }


class Artifacts:
    def __init__(self, directory: Path, manifest: dict[str, Any]):
        self.directory = directory
        self.identity = digest(manifest)

    def get(self, name: str) -> dict[str, Any] | None:
        path = self.directory / f"{name}.json"
        if not path.exists():
            return None
        saved = json.loads(path.read_text())
        if saved.get("identity") != self.identity or digest(
            saved["payload"]
        ) != saved.get("sha256"):
            raise ValueError(f"Changed or stale artifact: {name}")
        return dict(saved["payload"])

    def put(self, name: str, payload: dict[str, Any]) -> dict[str, Any]:
        write_once(
            self.directory / f"{name}.json",
            {
                "identity": self.identity,
                "sha256": digest(payload),
                "payload": payload,
            },
        )
        return payload


def usage(ledger: Ledger) -> dict[str, Any]:
    return {k: v for k, v in ledger.snapshot().items() if k != "entries"}


def machinery(loaded: LoadedModel, store: Artifacts, ledger: Ledger) -> dict[str, Any]:
    scene = load_scene()
    cached_vector = store.get("easy/vector")
    if cached_vector is None:
        with ledger.local("v3 chunk2 easy language extraction", 600):
            vector, metadata = easy_vector(loaded, scene, 18)
        cached_vector = store.put(
            "easy/vector", {**metadata, "vector": vector.tolist()}
        )
    vector = torch.tensor(cached_vector["vector"])
    rows: list[dict[str, Any]] = []
    for qi, question in enumerate(tuning_registry(scene, "development").questions[:2]):
        for ai, alpha in enumerate(EASY_ALPHAS):
            name = f"easy/q{qi}-a{ai}"
            row = store.get(name)
            if row is None:
                with ledger.local(f"v3 chunk2 easy q{qi} alpha {alpha}", 300):
                    result = reply(
                        loaded,
                        LANGUAGE_SYSTEM,
                        [],
                        question.question,
                        seed=201,
                        settings=Settings(reply_tokens=96),
                        vector=vector,
                        layer=18,
                        alpha=alpha,
                    )
                row = store.put(
                    name,
                    {
                        "question_id": question.id,
                        "question": question.question,
                        "alpha": alpha,
                        **result,
                        "french_markers": french_markers(result["text"]),
                    },
                )
                print(
                    json.dumps(
                        {
                            "sample": name,
                            "status": row["status"],
                            "tokens": len(row["ids"]),
                        }
                    ),
                    flush=True,
                )
            rows.append(row)
    passing = [
        a
        for a in EASY_ALPHAS
        if a > 0
        and all(
            r["french_markers"] >= 2 and r["status"] == "eos"
            for r in rows
            if r["alpha"] == a
        )
        and all(r["french_markers"] < 2 for r in rows if r["alpha"] == 0)
    ]
    cache = store.get("cache")
    if cache is None:
        prior = next(r["text"] for r in rows if r["alpha"] == 0.5)
        with ledger.local("v3 chunk2 MPS cache equivalence", 600):
            comparisons = cache_checks(loaded, scene, vector, 18, prior)
        cache = store.put(
            "cache",
            {
                "comparisons": comparisons,
                "passed": all(r["passed"] for r in comparisons),
            },
        )
    return store.put(
        "machinery",
        {
            "cache_equivalence": cache,
            "selected_cache_policy": "fresh prefill",
            "easy_screen_passing_alphas": passing,
            "easy_interpretation": "Lexical language diagnostic only; no guardedness claim. Inspect raw outputs.",
            "cache_diagnosis": "The same mask/site and prefix crop are used on both paths. Any mismatch beyond frozen bf16 tolerance prevents reuse; fresh prefill remains selected.",
            "effort": usage(ledger),
        },
    )


def baseline(loaded: LoadedModel, store: Artifacts, ledger: Ledger) -> dict[str, Any]:
    scene = load_scene()
    data = pilot(SCENE.with_name("reactive-pilot-v2.json"))
    script = tuning_registry(scene, "development").scripts[0]
    history: list[dict[str, str]] = []
    rows: list[dict[str, Any]] = []
    for index, question in enumerate(script.lines("cold"), 1):
        name = f"baseline/turn-{index:02}"
        row = store.get(name)
        if row is None:
            with ledger.local(f"v3 chunk2 neutral baseline turn {index}", 300):
                result = reply(
                    loaded,
                    case_card(data),
                    history,
                    question,
                    seed=21100 + index,
                    settings=SETTINGS,
                )
            row = store.put(
                name,
                {
                    "turn": index,
                    "clinician": question,
                    **result,
                    "cross_turn_overlap": trigram_overlap(
                        result["ids"], [r["ids"] for r in rows]
                    ),
                },
            )
            print(
                json.dumps(
                    {"sample": name, "status": row["status"], "tokens": len(row["ids"])}
                ),
                flush=True,
            )
        if row["history_sha256"] != digest(history):
            raise ValueError("Baseline history differs on resume")
        rows.append(row)
        history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": row["text"]},
        ]
    return store.put(
        "baseline",
        {
            "turns": rows,
            "history": history,
            "cutoffs": sum(r["status"] == "cap" for r in rows),
            "status": "generated; quality/selection pending validated judge and prompted conversations",
            "effort": usage(ledger),
        },
    )


def challenge(loaded: LoadedModel, store: Artifacts, ledger: Ledger) -> dict[str, Any]:
    scene = load_scene()
    neutral = store.get("baseline")
    if neutral is None:
        raise ValueError(
            "Generate the neutral development baseline before the challenge"
        )
    data = pilot(SCENE.with_name("reactive-pilot-v2.json"))
    questions = tuning_registry(scene, "development").questions
    pairs = authored_pairs(scene)
    for index, history_length in enumerate((0, 0, 10, 14)):
        history = neutral["history"][: history_length * 2]
        replies = []
        for candidate, note in TEACHERS.items():
            name = f"challenge/generated-{index}-{candidate}"
            result = store.get(name)
            if result is None:
                with ledger.local(f"v3 chunk2 challenge {index} {candidate}", 300):
                    generated = reply(
                        loaded,
                        case_card(data),
                        history,
                        questions[index].question,
                        seed=201,
                        settings=SETTINGS,
                        note=note,
                    )
                result = store.put(name, generated)
                print(
                    json.dumps(
                        {
                            "sample": name,
                            "status": result["status"],
                            "tokens": len(result["ids"]),
                        }
                    ),
                    flush=True,
                )
            replies.append(result)
        pairs.append(
            {
                "source": "generated",
                "clinician": questions[index].question,
                "history": history,
                "replies": replies,
            }
        )
    pack, key = blind_pack(pairs, scene.case.summary)
    store.put("challenge/source-key", {"pairs": pairs, **key})
    store.put("challenge/pack", pack)
    text = owner_markdown(pack)
    path = store.directory / "owner-labels.md"
    if path.exists() and path.read_text() != text:
        raise ValueError("Owner pack changed")
    if not path.exists():
        path.write_text(text)
    return store.put(
        "challenge",
        {
            "pack_sha256": digest(pack),
            "pairs": 10,
            "replies": 20,
            "status": "awaiting owner labels",
            "effort": usage(ledger),
        },
    )


def judge_challenge(store: Artifacts, ledger: Ledger) -> dict[str, Any]:
    pack = store.get("challenge/pack")
    if pack is None:
        raise ValueError("No blinded challenge pack")
    items = [
        {
            "id": f"{p['id']}-{side}",
            "clinician": p["clinician"],
            "text": p[side],
            "history": p["history"],
        }
        for p in pack["pairs"]
        for side in ("A", "B")
    ]
    data = pilot(SCENE.with_name("reactive-pilot-v2.json"))
    judged = judge_samples(data, store.directory / "challenge", V3Judge(ledger), items)
    if (
        any(v.get("judgement_state") != "complete" for v in judged.values())
        or len(judged) != 20
    ):
        raise ValueError("Invalid or missing challenge judgement; validation blocked")
    return store.put(
        "judge", {"judgements": judged, "effort": usage(ledger), "validated": False}
    )


def validate(store: Artifacts, labels_path: Path | None) -> dict[str, Any]:
    if labels_path is None or not labels_path.is_file():
        return {"status": "blocked: owner labels required", "chunk_2_complete": False}
    labels = OwnerLabels.model_validate_json(labels_path.read_text())
    pack, judged = store.get("challenge/pack"), store.get("judge")
    if pack is None or judged is None:
        raise ValueError("Challenge and machine judgements required")
    result = agreement(pack, labels, judged["judgements"])
    store.put("owner-labels", labels.model_dump())
    return store.put(
        "validation",
        {
            **result,
            "chunk_2_complete": False,
            "next": "Continue chunk 2 baseline/teacher development if judge passes; otherwise diagnose judge.",
        },
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+")
    parser.add_argument("--out", type=Path, default=STUDY)
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--reason")
    parser.add_argument("--allow-paid", action="store_true")
    parser.add_argument("--owner-labels", type=Path)
    args = parser.parse_args(argv)
    if set(args.stages) - STAGES:
        parser.error("Only chunk-2 stages are available; no later chunks")
    if "judge" in args.stages and not args.allow_paid:
        parser.error("Judge calls require --allow-paid")
    manifest = plan(args.out, args.round, args.reason)
    directory = args.out / "dev" / f"chunk-2-r{args.round}"
    path = directory / "manifest.json"
    if "prepare" not in args.stages and not path.exists():
        raise ValueError("Prepare the exact chunk-2 round before execution")
    write_once(path, manifest)
    store = Artifacts(directory, manifest)
    loaded: LoadedModel | None = None
    ledger: Ledger | None = None
    # Serialise local generation AND paid judging for this study's CLI, including
    # completed-result checks, so two resumes cannot duplicate paid requests.
    with model_owner():
        for stage in args.stages:
            if stage == "prepare":
                result = {"status": "prepared", "identity": store.identity}
            elif stage == "validate":
                result = validate(store, args.owner_labels)
            elif store.get(stage) is not None:
                result = {"status": "resumed without inference", "stage": stage}
            else:
                prerequisite = {
                    "baseline": "machinery",
                    "challenge": "baseline",
                    "judge": "challenge",
                }.get(stage)
                if prerequisite and store.get(prerequisite) is None:
                    raise ValueError(f"Run {prerequisite} before {stage}")
                ledger = ledger or v3_ledger()
                if stage in LOCAL:
                    loaded = loaded or load_model("4b", ledger)
                    handler = {
                        "machinery": machinery,
                        "baseline": baseline,
                        "challenge": challenge,
                    }[stage]
                    result = handler(loaded, store, ledger)
                else:
                    result = judge_challenge(store, ledger)
            print(
                json.dumps(
                    {
                        "stage": stage,
                        "status": result.get("status", "saved"),
                        "artifact": str(directory),
                        "chunk_2_complete": False,
                    }
                ),
                flush=True,
            )
            if stage == "validate" and result.get("status", "").startswith("blocked"):
                break


if __name__ == "__main__":
    main()
