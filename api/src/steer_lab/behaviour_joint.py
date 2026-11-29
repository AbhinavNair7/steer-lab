"""Finite joint interventions, neutral controls and exact-prefix replay forks."""

import argparse
import json
import threading
from typing import Any

from .behaviour import STUDY, Character, interview, load_character, save
from .behaviour_budget import Ledger, model_owner
from .behaviour_remote import Interviewer
from .behaviour_spec import Profile, cases
from .behaviour_study import sample
from .dials import digest


def run(action: str) -> None:
    vectors = {
        p.stem.removeprefix("vector-"): json.loads(p.read_text())
        for p in STUDY.glob("vector-*.json")
    }
    profiles = [
        Profile(id=f"{a}-{x}-{b}-{y}", targets={a: x, b: y})
        for a, b in [("detail", "cooperation"), ("anxiety", "hopefulness")]
        for x in ("low", "high")
        for y in ("low", "high")
    ]
    path = STUDY / "joint-manifest.json"
    spec: dict[str, Any] = {
        "id": "behaviour-lab-v1-joint",
        "profiles": [p.model_dump() for p in profiles],
        "cases": ["edith", "sam"],
        "methods": ["prompt", "internal"],
        "seed": 81,
        "reply_cap": 64,
        "context_cap": 1024,
        "development_replies": 32,
        "conversation_profiles": [profiles[i].id for i in (1, 2, 5, 6)],
        "conversation_count_max": 8,
        "turns": 4,
        "neutral_conversations": 2,
        "forks": {
            "case": "edith",
            "parent": "neutral",
            "checkpoint": 1,
            "profiles": ["detail-low", "detail-high"],
            "methods": ["prompt", "internal"],
            "question_sequence": "same saved neutral questions",
            "count": 4,
            "max_suffix_replies": 12,
        },
        "vector_sha256": {a: digest(v) for a, v in vectors.items()},
        "notes": "Two contexts / one seed corner checks; development only. Four representative mixed profiles, one case each, two methods. No inference of joint safety from individual ranges. No silent rescaling. Replays accumulate different replies after the common prefix.",
    }
    if path.exists():
        if json.loads(path.read_text()) != spec:
            raise ValueError("Joint manifest identity changed")
    else:
        save(path, spec)
    print(
        "Joint stage: 32 corner replies; <=10 four-turn interviews + 4 three-turn replay suffixes. <=40 API calls (conservative <$2).",
        flush=True,
    )
    ledger = Ledger()
    with model_owner():
        char = Character(load_character(ledger), ledger, vectors)
        if action == "corners":
            results = []
            for profile in profiles:
                checks = []
                available = all(
                    level in vectors[a]["levels"]
                    for a, level in profile.targets.items()
                )
                for case in cases()[:2]:
                    baseline = sample(
                        char,
                        case,
                        Profile(id="neutral"),
                        "neutral",
                        81,
                        STUDY / f"calibration-neutral-{case.id}.json",
                    )
                    for method in ("prompt", "internal"):
                        if method == "internal" and not available:
                            continue
                        row = sample(
                            char,
                            case,
                            profile,
                            method,
                            81,
                            STUDY / f"joint-{case.id}-{profile.id}-{method}.json",
                        )
                        if method == "internal":
                            checks.append(
                                {
                                    "case": case.id,
                                    "path": f"joint-{case.id}-{profile.id}-{method}.json",
                                    "coherent": row["nll"] <= baseline["nll"] + 1
                                    and row["repetition"] <= 0.2,
                                    "norm": row["injection_norm"],
                                }
                            )
                results.append(
                    {
                        "profile": profile.model_dump(),
                        "coherent": available
                        and len(checks) == 2
                        and all(c["coherent"] for c in checks),
                        "checks": checks,
                        "vector_sha256": {
                            a: digest(vectors[a]) for a in profile.targets
                        },
                    }
                )
                save(STUDY / "combinations.json", results)
                print(profile.id, results[-1]["coherent"], flush=True)
        else:
            supported = {
                r["profile"]["id"]: r["coherent"]
                for r in json.loads((STUDY / "combinations.json").read_text())
            }
            remote = Interviewer(ledger)
            for case in cases()[:2]:
                path = STUDY / f"neutral-interview-{case.id}.json"
                if not path.exists():
                    interview(
                        char,
                        remote,
                        case,
                        Profile(id="neutral"),
                        "neutral",
                        81,
                        threading.Event(),
                        path,
                    )
            for index, profile in enumerate(
                [p for p in profiles if p.id in spec["conversation_profiles"]]
            ):
                case = cases()[index % 2]
                for method in ("prompt", "internal"):
                    if method == "internal" and not supported[profile.id]:
                        continue
                    path = (
                        STUDY / f"joint-interview-{case.id}-{profile.id}-{method}.json"
                    )
                    if not path.exists():
                        result = interview(
                            char,
                            remote,
                            case,
                            profile,
                            method,
                            81,
                            threading.Event(),
                            path,
                        )
                        print(path.name, result["status"], flush=True)
                        if result["status"] == "budget-exhausted":
                            raise RuntimeError("Budget or billing requires resolution")
            parent = json.loads((STUDY / "neutral-interview-edith.json").read_text())
            if len(parent["turns"]) == 4:
                for level in ("low", "high"):
                    for method in ("prompt", "internal"):
                        path = STUDY / f"fork-interview-detail-{level}-{method}.json"
                        if not path.exists():
                            interview(
                                char,
                                remote,
                                cases()[0],
                                Profile(
                                    id=f"detail-{level}", targets={"detail": level}
                                ),
                                method,
                                81,
                                threading.Event(),
                                path,
                                prefix=parent["turns"][:1],
                                parent=parent["id"],
                                replay=[t["question"] for t in parent["turns"]],
                            )
    save(STUDY / "budget-snapshot.json", ledger.snapshot())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["corners", "interviews"])
    run(parser.parse_args().action)
