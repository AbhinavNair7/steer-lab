import hashlib
import json
import sqlite3
import subprocess
import sys
from collections import Counter

import torch

from steer_lab.behaviour_budget import model_owner
from steer_lab.dials import digest
from steer_lab.reactive_v3 import LEDGER, ROOT, STUDY, file_hash, v3_ledger
from steer_lab.reactive_v3_chunk2 import Artifacts
from steer_lab.reactive_v3_chunk3 import plan
from steer_lab.reactive_v3_qualify import complete_scores

out = STUDY / "dev/chunk-3-r2"
old = STUDY / "dev/chunk-3-r1"
manifest = json.loads((out / "manifest.json").read_text())
assert manifest == plan(2), (
    "Current executable source/config differs from frozen round 2"
)
store = Artifacts(out, manifest)
screen = store.get("screen")
judged = store.get("judge-screen")
assert screen is not None and judged is not None, (
    "Complete screen AND scoring before verification"
)
grid = json.loads((out / "screen-grid.json").read_text())
expected = {
    f"{r['id']}-{q['id']}-s{s}"
    for r in grid["recipes"]
    for q in grid["questions"]
    for s in grid["seeds"]
}
items = screen["items"]
assert len(items) == len(expected) == 218
assert {r["id"] for r in items} == expected
assert set(judged["judgements"]) == expected
scores = complete_scores(items, judged["judgements"])
assert Counter(r["recipe"]["method"] for r in items) == {
    "neutral": 2,
    "persona": 72,
    "prompt_difference": 72,
    "caa": 72,
}
for row in items:
    assert store.get(f"screen/{row['id']}") == row
    assert row["grid_sha256"] == digest(grid)
    assert row["history"] == [] and row["history_sha256"] == digest([])
    assert row["seed"] == 201
    if row["recipe"]["id"] == "neutral":
        assert row["alpha"] == 0 and all(x["ratio"] == 0 for x in row["perturbations"])

for stage in ("teachers", "judge-teachers", "filter"):
    assert json.loads((old / f"{stage}.json").read_text())["payload"] == store.get(
        stage
    )
prior = json.loads((out / "stop-boundary.json").read_text())
assert all(
    file_hash(out / "screen" / n) == h for n, h in prior["saved_reply_sha256"].items()
)
history = json.loads((old / "historical-lock.json").read_text())
assert all(file_hash(ROOT / name) == value for name, value in history.items())
source = json.loads((out / "execution.json").read_text())
assert all(
    file_hash(ROOT / name) == value for name, value in source["source_hashes"].items()
)
original = json.loads((old / "input-lock.json").read_text())
for name, value in original["files"].items():
    blob = subprocess.check_output(
        ["git", "show", f"{original['source_revision']}:{name}"], cwd=ROOT
    )
    assert hashlib.sha256(blob).hexdigest() == value
extraction = store.get("extract")
assert extraction and file_hash(out / "vectors.pt") == extraction["sha256"]
vectors = torch.load(out / "vectors.pt", weights_only=True, map_location="cpu")
assert set(vectors) == {"persona", "prompt_difference", "caa"}
assert all(
    v.shape == (36, 2560)
    and bool(torch.isfinite(v).all())
    and torch.allclose(v.norm(dim=-1), torch.ones(36), atol=1e-6, rtol=1e-6)
    for v in vectors.values()
)
for forbidden in (
    "refine",
    "judge-refine",
    "confirm",
    "judge-confirm",
    "conversations",
    "judge-conversations",
    "diagnostics",
    "report",
):
    assert (
        not (out / forbidden).exists()
        and not (out / f"{forbidden}.json").exists()
        and not (out / f"{forbidden}-grid.json").exists()
    )


def artifact_hashes():
    return {
        str(p.relative_to(STUDY)): file_hash(p)
        for directory in (old, out)
        for p in directory.rglob("*")
        if p.is_file()
    }


def ledger_rows():
    with sqlite3.connect(LEDGER) as db:
        return db.execute("select rowid,* from entries order by rowid").fetchall()


before, ledger_before = artifact_hashes(), ledger_rows()
commands = []
for args in (["screen"], ["judge-screen", "--allow-paid"]):
    command = [sys.executable, "-m", "steer_lab.reactive_v3_chunk3", *args]
    result = subprocess.run(
        command, cwd=ROOT / "api", check=True, capture_output=True, text=True
    )
    commands.append({"command": command, "returncode": result.returncode})
assert artifact_hashes() == before, "Completed resume changed artifacts"
assert ledger_rows() == ledger_before, "Completed resume changed logical ledger"
with model_owner():
    pass
processes = subprocess.run(
    ["pgrep", "-f", r"^.*[/ ]python[0-9.]* -m steer_lab\.reactive"],
    check=False,
    capture_output=True,
    text=True,
)
assert processes.returncode == 1 and not processes.stdout.strip(), (
    "A reactive experiment process is still running"
)
snapshot = v3_ledger().snapshot()
with sqlite3.connect(LEDGER) as db:
    unsettled = db.execute(
        "select kind,state,count(*) from entries where state != 'complete' group by kind,state"
    ).fetchall()
assert not unsettled, f"Unsettled ledger rows: {unsettled}"
result = {
    "status": "passed",
    "source_revision": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip(),
    "screen_replies": len(items),
    "complete_judgements": len(scores),
    "vectors": "3 families x 36 layers x 2560 values; finite unit vectors",
    "normal_endings": sum(r["status"] == "eos" for r in items),
    "exact_grid_coverage": True,
    "teacher_payloads_identical": True,
    "previous_36_screen_files_unchanged": True,
    "historical_ledgers_and_owner_labels_unchanged": True,
    "frozen_source_hashes_verified": True,
    "completed_resume_commands": commands,
    "artifacts_unchanged_on_resume": True,
    "artifact_tree_before_resume_sha256": digest(before),
    "logical_ledger_unchanged_on_resume": True,
    "logical_ledger_sha256": digest(ledger_before),
    "unsettled_ledger_rows": [],
    "model_lock_acquired_and_released": True,
    "experiment_processes_running": [],
    "stale_rating_prompt_cleanup": "Found chunk-2 challenge-v2 rate PID 85572 idle for over 13 hours; sent SIGINT through its save-and-exit handler. No labels submitted or model calls made. Final process check covers all reactive experiment modules.",
    "refinement_or_later_artifacts_exist": False,
    "spend": {k: v for k, v in snapshot.items() if k != "entries"},
    "same_pattern_check": "Searched CPU transfers in v3 vectors/hooks/runtime/runner. Per-layer extraction copies are now batched; per-token perturbation logging and frozen CPU sampling remain, so timings include instrumentation overhead.",
    "limitations": "Broad development screen only. Refinement, six-question confirmation, conversations and NLL diagnostics have not run. Independent reviewer role unavailable; self-review used. No new full CI/push gate claimed.",
}
(out / "checkpoint-verification.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
