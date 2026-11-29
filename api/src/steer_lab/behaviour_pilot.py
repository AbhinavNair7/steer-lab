"""Frozen first-three preflight, before extracting any new vector."""

import argparse
import hashlib
import threading
from pathlib import Path
from typing import Any

from .behaviour import STUDY, Character, interview, load_character, save
from .behaviour_budget import Ledger, model_owner
from .behaviour_remote import PRICES, REMOTE, Interviewer
from .behaviour_spec import AXES, cases, profiles
from .dials import digest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    manifest = STUDY / "pilot-manifest.json"
    if manifest.exists():
        import json

        frozen = json.loads(manifest.read_text())
        if set(frozen["axes"]) != {"detail", "cooperation", "anxiety"}:
            raise ValueError("Frozen pilot axes changed")
        policy = STUDY / "policy.json"
        if (
            policy.exists()
            and digest(frozen)
            != json.loads(policy.read_text())["pilot_manifest_sha256"]
        ):
            raise ValueError("Frozen pilot identity changed")
        if all((STUDY / f"pilot-probe-{i}.json").exists() for i in range(4)) and all(
            (STUDY / f"pilot-interview-{i}.json").exists() for i in range(2)
        ):
            print(
                "Pilot first attempts already recorded; no inference, API calls or overwrites."
            )
            return
    source = Path(
        "/Users/abhinavnair/Documents/archive/clinical-env/cases/dev/edith_marsh.yaml"
    )
    spec: dict[str, Any] = {
        "id": "behaviour-lab-v1-pilot",
        "axes": {a: AXES[a] for a in ("detail", "cooperation", "anxiety")},
        "cases": [c.model_dump() for c in cases() if c.split == "development"],
        "profiles": [
            p.model_dump()
            for p in profiles()
            if all(a in ("detail", "cooperation", "anxiety") for a in p.targets)
        ],
        "local_preflight": [
            {"case": "edith", "profile": p, "method": m, "seed": 71}
            for p, m in [
                ("neutral", "neutral"),
                ("detail-high", "prompt"),
                ("cooperation-low", "prompt"),
                ("anxiety-high", "prompt"),
            ]
        ],
        "conversations": [
            {"case": "edith", "profile": "detail-high", "method": "prompt", "seed": 71},
            {
                "case": "sam",
                "profile": "cooperation-low",
                "method": "prompt",
                "seed": 71,
            },
        ],
        "turn_limit": 4,
        "reply_limit": 64,
        "context_limit": 1024,
        "remote": REMOTE,
        "prices": PRICES,
        "source": {
            "repository": "archived clinical-env",
            "revision": "1350441685da5473d5fdd5b3da7289a37813d0b7",
            "path": "cases/dev/edith_marsh.yaml",
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "attribution": "Owner-authored explicitly fictional pipeline case; compact derivative of known home/goal facts only. No original provenance, grading keys, records or experience-derived material copied. Other cases authored for this study.",
        },
        "role_check": "Simple facts and role before vector expansion; retain all failures. Development only.",
    }
    manifest = STUDY / "pilot-manifest.json"
    if manifest.exists():
        import json

        if digest(json.loads(manifest.read_text())) != digest(spec):
            raise ValueError("Frozen pilot identity changed")
    else:
        save(manifest, spec)
    print(
        "Pilot: 4 local preflight replies + at most 8 local interview replies / 8 paid requests. Conservative API bound below $0.20. Caps: $100 / 7,200 local seconds cumulative.",
        flush=True,
    )
    if not args.run:
        return
    ledger = Ledger()
    with model_owner():
        character = Character(load_character(ledger), ledger)
        by_case = {c.id: c for c in cases()}
        by_profile = {p.id: p for p in profiles()}
        for index, row in enumerate(spec["local_preflight"]):
            path = STUDY / f"pilot-probe-{index}.json"
            if path.exists():
                continue
            save(path, {"status": "started", "spec": row})
            result = character.reply(
                by_case[row["case"]],
                by_profile[row["profile"]],
                row["method"],
                [],
                by_case[row["case"]].question,
                row["seed"],
                threading.Event(),
            )
            save(path, result)
            print(row["profile"], result["text"], flush=True)
        for index, row in enumerate(spec["conversations"]):
            path = STUDY / f"pilot-interview-{index}.json"
            if path.exists():
                continue
            result = interview(
                character,
                Interviewer(ledger),
                by_case[row["case"]],
                by_profile[row["profile"]],
                row["method"],
                row["seed"],
                threading.Event(),
                path,
            )
            print(
                result["status"],
                [(t["question"], t["reply"]["text"]) for t in result["turns"]],
                flush=True,
            )
            if result["status"] == "budget-exhausted":
                break
    save(STUDY / "budget-snapshot.json", ledger.snapshot())


if __name__ == "__main__":
    main()
