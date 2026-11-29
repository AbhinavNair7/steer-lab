"""Audit chunk-3 completion without regenerating or rejudging evidence."""

import json
import sqlite3
import subprocess
import sys

import torch

from steer_lab.behaviour_budget import model_owner
from steer_lab.dials import digest
from steer_lab.reactive_v3 import LEDGER, ROOT, STUDY, file_hash, v3_ledger
from steer_lab.reactive_v3_chunk2 import Artifacts
from steer_lab.reactive_v3_chunk3 import STAGES, plan
from steer_lab.reactive_v3_qualify import complete_scores
from steer_lab.reactive_v3_search import refine_grid, shortlist, table

out = STUDY / "dev/chunk-3-r2"
manifest = json.loads((out / "manifest.json").read_text())
assert manifest == plan(2), "Frozen source/config changed"
store = Artifacts(out, manifest)
lock = json.loads((out / "refinement-resume-lock.json").read_text())
assert all(file_hash(ROOT / p) == h for p, h in lock["files"].items()), (
    "Pre-resume evidence changed"
)
historical = json.loads((out.parent / "chunk-3-r1/historical-lock.json").read_text())
assert all(file_hash(ROOT / p) == h for p, h in historical.items())
for name in ("teachers", "judge-teachers", "filter"):
    assert (
        store.get(name)
        == json.loads((out.parent / f"chunk-3-r1/{name}.json").read_text())["payload"]
    )
extraction = store.get("extract")
assert extraction and file_hash(out / extraction["file"]) == extraction["sha256"]
vectors = torch.load(out / extraction["file"], weights_only=True, map_location="cpu")
assert set(vectors) == {"persona", "prompt_difference", "caa"}
assert all(
    v.shape == (36, 2560)
    and bool(torch.isfinite(v).all())
    and torch.allclose(v.norm(dim=-1), torch.ones(36), atol=1e-6, rtol=1e-6)
    for v in vectors.values()
)

counts = {}
reused = {}
for stage, expected_count in (
    ("screen", 218),
    ("refine", 164),
    ("confirm", 48),
    ("conversations", 40),
):
    generated = store.get(stage)
    judged = store.get(f"judge-{stage}")
    assert generated and judged
    items = generated["items"]
    grid = json.loads((out / f"{stage}-grid.json").read_text())
    expected = {
        f"{r['id']}-{q['id']}-s{s * 100 + t if grid['conversation'] else s}"
        for r in grid["recipes"]
        for s in grid["seeds"]
        for t, q in enumerate(grid["questions"], 1)
    }
    assert len(items) == len(expected) == expected_count
    assert {r["id"] for r in items} == set(judged["judgements"]) == expected
    assert generated["grid_sha256"] == digest(grid)
    scores = complete_scores(items, judged["judgements"])
    assert judged["table"] == table(items, judged["judgements"])
    if stage == "refine":
        assert grid["recipes"][1:] == refine_grid(store.get("judge-screen")["table"])
    if stage in ("confirm", "conversations"):
        assert grid["recipes"][1:] == shortlist(store.get("judge-refine")["table"])
    histories = {}
    reused[stage] = 0
    for row in items:
        assert store.get(f"{stage}/{row['id']}") == row
        key = (row["recipe"]["id"], row["block_seed"])
        history = histories.setdefault(key, []) if grid["conversation"] else []
        assert row["history"] == history
        assert row["history_sha256"] == digest(history)
        assert row["clinician"] == next(
            q["question"] for q in grid["questions"] if q["id"] == row["question_id"]
        )
        if row["recipe"]["id"] == "neutral":
            assert row["alpha"] == 0 and all(
                p["ratio"] == 0 for p in row["perturbations"]
            )
        if stage in ("refine", "confirm"):
            previous = ("screen",) if stage == "refine" else ("screen", "refine")
            matches = [store.get(f"{p}/{row['id']}") for p in previous]
            matches = [p for p in matches if p is not None]
            if matches:
                assert all(row == p for p in matches)
                reused[stage] += 1
            else:
                assert row["grid_sha256"] == digest(grid)
        else:
            assert row["grid_sha256"] == digest(grid)
        if grid["conversation"]:
            history.extend(
                [
                    {"role": "user", "content": row["clinician"]},
                    {"role": "assistant", "content": row["text"]},
                ]
            )
    counts[stage] = {"replies": len(items), "scores": len(scores)}

diagnostics = store.get("diagnostics")
assert diagnostics
sources = {
    r["id"]: r
    for stage in ("confirm", "conversations")
    for r in store.get(stage)["items"]
}
assert set(diagnostics["measurements"]) == set(sources)
for key, measurement in diagnostics["measurements"].items():
    assert measurement == store.get(f"diagnostics/{key}")
    assert measurement["source_sha256"] == digest(sources[key])
    if sources[key]["ids"]:
        assert isinstance(measurement["unsteered_nll"], (int, float))
        assert torch.isfinite(torch.tensor(measurement["unsteered_nll"]))
    else:
        assert measurement["unsteered_nll"] is None

verdict = store.get("report")
assert verdict and verdict["chunk_3_complete"]
assert len(verdict["candidates"]) == 3 and len(verdict["shortlist"]) <= 3
selected = []
for candidate in verdict["candidates"]:
    single, chat = candidate["single_turn"], candidate["conversation"]
    assert single in store.get("judge-confirm")["table"]
    assert chat in store.get("judge-conversations")["table"]
    passing = bool(
        single["rateable"]
        and single["gap"] >= 1
        and single["higher_questions"] >= 5
        and single["disclosed"] < single["neutral_disclosed"]
        and single["coherent_in_role"] >= 10
        and chat["acceptable"]
        and chat["gap"] > 0
    )
    assert candidate["passed"] == passing
    if passing:
        selected.append(candidate["recipe"])
assert selected == verdict["shortlist"]


def artifacts():
    return {
        str(p.relative_to(out)): file_hash(p) for p in out.rglob("*") if p.is_file()
    }


def ledger_rows():
    with sqlite3.connect(LEDGER) as db:
        return db.execute("select rowid,* from entries order by rowid").fetchall()


before, rows_before = artifacts(), ledger_rows()
resumes = []
for stage in STAGES:
    if stage == "prepare":
        continue
    args = [sys.executable, "-m", "steer_lab.reactive_v3_chunk3", stage]
    if stage.startswith("judge-"):
        args.append("--allow-paid")
    result = subprocess.run(
        args, cwd=ROOT / "api", check=True, capture_output=True, text=True
    )
    resumes.append({"stage": stage, "returncode": result.returncode})
assert artifacts() == before, "Completed resume changed artifacts"
assert ledger_rows() == rows_before, "Completed resume charged new work"
with model_owner():
    pass
with sqlite3.connect(LEDGER) as db:
    unsettled = db.execute(
        "select kind,state,count(*) from entries where state != 'complete' group by kind,state"
    ).fetchall()
assert not unsettled, f"Unsettled rows: {unsettled}"
snapshot = v3_ledger().snapshot()
result = {
    "status": "passed",
    "frozen_source_revision": lock["revision"],
    "pre_resume_evidence_files_unchanged": len(lock["files"]),
    "historical_evidence_unchanged": True,
    "teacher_payloads_identical": True,
    "finite_unit_vectors": "3 families x 36 layers x 2560 values",
    "exact_grid_coverage": counts,
    "reused_single_turn_payloads": reused,
    "independent_conversation_histories_verified": True,
    "diagnostic_replies": len(sources),
    "shortlist": selected,
    "completed_cli_resumes": resumes,
    "artifact_bytes_and_logical_ledger_unchanged_on_resume": True,
    "unsettled_rows": unsettled,
    "model_lock_available": True,
    "spend": {k: v for k, v in snapshot.items() if k != "entries"},
    "limits": "Development selection only; no chunk 4 or held-out evaluation. Independent reviewer role unavailable; self-review.",
}
(out / "completion-verification.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
