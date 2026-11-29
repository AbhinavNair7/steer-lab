"""Run from api/: uv run --no-sync python ../docs/results/reactive-pilot-v3/dev/chunk-3b/verify-resume.py.

Completed-stage verification only. Ledger creation inside a stage is forbidden,
so a missing checkpoint fails before inference or judging. Curves is read through
its cached dispatcher only; its execution CLI is never restarted.
"""

import json
import sys
from contextlib import ExitStack
from unittest.mock import patch

from steer_lab import reactive_v3_chunk3b as language
from steer_lab import reactive_v3_confounds as confounds
from steer_lab import reactive_v3_dose as dose
from steer_lab import reactive_v3_resume as resume
from steer_lab.behaviour_budget import model_owner
from steer_lab.reactive_v3 import file_hash, v3_ledger, write_once
from steer_lab.reactive_v3_chunk2 import Artifacts
from steer_lab.reactive_v3_diagnostic_report import report

root = language.DIRECTORY
output = root / "resume-verification.json"


def hashes():
    return {
        str(p.relative_to(root)): file_hash(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p != output and p.suffix != ".log"
    }


before = hashes()
ledger_before = v3_ledger().snapshot()
checked = {}
with model_owner(), ExitStack() as stack:
    for module, directory in (
        (language, root),
        (dose, root / "d2"),
        (confounds, root / "d3"),
    ):
        stack.enter_context(
            patch.object(
                module,
                "v3_ledger",
                side_effect=AssertionError("Resume attempted ledger/inference access"),
            )
        )
        store = Artifacts(
            directory, json.loads((directory / "manifest.json").read_text())
        )
        stages = [
            s for s in module.STAGES if s != "prepare" and store.get(s) is not None
        ]
        for stage in stages:
            assert module.run(stage, store) == store.get(stage)
        checked[module.__name__] = stages

# Check the actual CLI argument/manifest paths as well as the dispatchers. The
# original ownership lock must be released before each CLI acquires its own.
with ExitStack() as stack:
    for module in (language, dose, confounds):
        stack.enter_context(
            patch.object(
                module,
                "v3_ledger",
                side_effect=AssertionError("CLI resume attempted work"),
            )
        )
    for runner, module in (("language", language), ("confounds", confounds)):
        sys.argv = [
            "verify-resume",
            runner,
            "prepare",
            *checked[module.__name__],
            "--allow-paid",
        ]
        resume.main()
    dose.main(
        [
            "prepare",
            *[s for s in checked[dose.__name__] if s != "curves"],
            "--allow-paid",
        ]
    )

report()
assert hashes() == before, "Completed-stage artifact bytes changed"
assert v3_ledger().snapshot() == ledger_before, "Completed-stage ledger changed"
result = {
    "passed": True,
    "stages": checked,
    "cli_manifest_paths_checked": ["language", "dose (excluding curves)", "confounds"],
    "report_verifier_repeated": True,
    "artifacts_unchanged": len(before),
    "artifact_hashes": before,
    "ledger_unchanged": True,
    "curves_execution_restarted": False,
}
write_once(output, result)
print(json.dumps({k: v for k, v in result.items() if k != "artifact_hashes"}, indent=2))
