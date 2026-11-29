"""Resume frozen diagnostic plans using their exact JSON representation."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import reactive_v3_chunk3b as language
from . import reactive_v3_confounds as confounds
from . import reactive_v3_extract_prefix as prefix
from .reactive_v3 import file_hash, write_once
from .reactive_v3_chunk3b import DIRECTORY


def canonical(value: dict[str, Any]) -> dict[str, Any]:
    """Preserve persisted values; only JSON container representation is normalised."""
    return dict(json.loads(json.dumps(value, allow_nan=False)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", choices=("language", "confounds", "prefix"))
    args, remaining = parser.parse_known_args()
    if not remaining or (args.runner == "prefix" and remaining != ["confound-extract"]):
        parser.error("Specify D3 stages, or prefix confound-extract")
    module: Any = language if args.runner == "language" else confounds
    path = DIRECTORY / (
        "manifest.json" if args.runner == "language" else "d3/manifest.json"
    )
    planned = canonical(module.plan())
    if json.loads(path.read_text()) != planned:
        raise ValueError("Plan content changed; JSON normalisation cannot permit it")
    manifest = {
        "manifest_sha256": {
            name: file_hash(DIRECTORY / relative)
            for name, relative in (("d1", "manifest.json"), ("d3", "d3/manifest.json"))
        },
        "source_files": {
            n: file_hash(Path(__file__).with_name(n))
            for n in (
                "reactive_v3_resume.py",
                "reactive_v3_confounds.py",
                "reactive_v3_chunk3b.py",
                "reactive_v3_extract_prefix.py",
                "reactive_v3.py",
            )
        },
        "reason": "The D1/D3 plans' prompt tuples persist as JSON lists. Direct Python equality rejected a semantically identical D3 restart before model loading. Canonicalise only the in-memory plan through strict JSON, and require exact equality with the existing manifest before dispatch.",
        "scope": "No source manifest, prompt, teacher, vector, gate, model setting, score or source-runtime file is changed. Existing paid opt-in and local ownership checks remain in the original entrypoints.",
    }
    write_once(DIRECTORY / "resume-json-v1/manifest.json", manifest)
    original_plan = module.plan
    original_argv = sys.argv
    module.plan = lambda: planned
    try:
        if args.runner != "prefix":
            module.main(remaining)
        else:
            sys.argv = [sys.argv[0], *remaining]
            prefix.main()
    finally:
        module.plan = original_plan
        sys.argv = original_argv


if __name__ == "__main__":
    main()
