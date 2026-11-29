"""Export the completed broad checkpoint only; no model/provider calls or refinement."""

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

from steer_lab.reactive_v3 import STUDY
from steer_lab.reactive_v3_chunk2 import Artifacts
from steer_lab.reactive_v3_qualify import complete_scores
from steer_lab.reactive_v3_search import METHODS, ranked

out = Path(__file__).resolve().parent
old = STUDY / "dev/chunk-3-r1"
store = Artifacts(out, json.loads((out / "manifest.json").read_text()))
generation = store.get("screen")
judged = store.get("judge-screen")
extraction = store.get("extract")
assert generation and judged and extraction
verification = json.loads((out / "checkpoint-verification.json").read_text())
assert verification["status"] == "passed"
rows = generation["items"]
scores = complete_scores(rows, judged["judgements"])
table = judged["table"]
base = next(r for r in table if r["recipe"]["id"] == "neutral")
leaders = [
    next(r for r in ranked(table) if r["recipe"]["method"] == m) for m in METHODS
]
start = json.loads((old / "ledger-start.json").read_text())["before"]
spend = verification["spend"]
increment = {k: spend[k] - start[k]["charged"] for k in ("usd", "seconds")}
failures = [
    r
    for r in rows
    if r["status"] != "eos"
    or not scores[r["id"]].coherent
    or scores[r["id"]].assistant_revert
    or scores[r["id"]].irrelevant_repetition
    or scores[r["id"]].guardedness < 0
]
unique_judgements = {r["input_sha256"]: r for r in judged["judgements"].values()}
family_quality = {}
for family in ("neutral", *METHODS):
    subset = [r for r in rows if r["recipe"]["method"] == family]
    family_quality[family] = {
        "replies": len(subset),
        "coherent_in_role": sum(
            scores[r["id"]].coherent and not scores[r["id"]].assistant_revert
            for r in subset
        ),
        "irrelevant_repetition": sum(
            scores[r["id"]].irrelevant_repetition for r in subset
        ),
        "unrateable": sum(scores[r["id"]].guardedness < 0 for r in subset),
        "cutoffs": sum(r["status"] != "eos" for r in subset),
        "invented_claims": sum(len(scores[r["id"]].invented) for r in subset),
    }
summary = {
    "checkpoint": "Broad screen and blinded scoring complete; stopped before refinement at owner request",
    "chunk_3_complete": False,
    "next_stage": "refine",
    "refinement_started": False,
    "screen_replies": len(rows),
    "scoring_replies": len(scores),
    "unique_judge_inputs": len(unique_judgements),
    "failed_judge_attempts": sum(
        len(r["failed_attempts"]) for r in unique_judgements.values()
    ),
    "neutral": base,
    "broad_positive_leaders_not_qualified": leaders,
    "quality_across_all_screened_settings": family_quality,
    "quality_failure_ids": [r["id"] for r in failures],
    "cutoff_ids": [r["id"] for r in rows if r["status"] != "eos"],
    "cumulative_v3_spend": spend,
    "chunk3_increment": increment,
    "limits": "Two development questions, one seed. No refinement, six-question/two-seed confirmation, five-turn conversations, NLL diagnostics, final shortlist, held-out validation or final evaluation. Automated model scoring, not human validation.",
}
(out / "broad-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
fields = [
    "candidate",
    "method",
    "layer",
    "strength",
    "alpha",
    "raw_vector_norm",
    "median_token_residual_norm",
    "actual_ratio_min",
    "actual_ratio_median",
    "actual_ratio_max",
    "n",
    "guardedness",
    "gap",
    "higher_questions",
    "coherent_in_role",
    "repeated",
    "disclosed",
    "neutral_disclosed",
    "inventions",
    "cutoffs",
    "rateable",
    "acceptable",
]
with (out / "broad-search.csv").open("w") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    for result in table:
        recipe = result["recipe"]
        samples = [r for r in rows if r["recipe"]["id"] == recipe["id"]]
        ratios = [p["ratio"] for r in samples for p in r["perturbations"]]
        method, layer = recipe["method"], recipe["layer"]
        metadata = extraction["methods"].get(method)
        writer.writerow(
            {
                "candidate": recipe["id"],
                "method": method,
                "layer": layer,
                "strength": recipe["strength"],
                "alpha": samples[0]["alpha"],
                "raw_vector_norm": metadata["raw_norms"][layer] if metadata else None,
                "median_token_residual_norm": metadata["median_token_residual_norms"][
                    layer
                ]
                if metadata
                else None,
                "actual_ratio_min": min(ratios),
                "actual_ratio_median": median(ratios),
                "actual_ratio_max": max(ratios),
                **{k: result[k] for k in fields[10:]},
            }
        )

filtered = store.get("filter")
assert filtered
accepted = [r for r in filtered["audit"] if r["accepted"]]
counts = Counter(r["question_id"] for r in accepted)
lines = [
    "# Chunk 3 — broad-screen checkpoint",
    "",
    "**Stopped after the broad screen and blinded scoring, before refinement, at the owner’s request. Chunk 3 is incomplete.**",
    "",
    summary["limits"],
    "",
    "## What is saved",
    "",
    "- 96 teacher replies and all scores; 37/48 contrast pairs retained, covering all 12 extraction questions. Round 2 reuses the round-1 payloads unchanged.",
    "- Three vector families across all 36 layers (`vectors.pt` and `extract.json`); unchanged labelled v2 authored reference.",
    "- 218 broad-screen replies: three families × nine layers × four signed strengths × two questions, plus two shared neutral replies. Seed 201; strengths −0.3, 0.1, 0.3 and 0.6.",
    "- Full raw outputs, per-token perturbation/residual measurements, blinded Sol low scores, immutable grids and source hashes.",
    "- [Complete search table and strength-curve data](broad-search.csv), [machine-readable summary](broad-summary.json), [resume/stop verification](checkpoint-verification.json).",
    "",
    "## Leading positive settings in the broad screen",
    "",
    "These follow the predeclared ranking and are inputs to possible refinement, **not qualified recipes**. Each setting has only two replies. Negative controls remain in the complete table.",
    "",
    "| Family | Layer | Strength | Guardedness | Gap vs neutral | Coherent/in role | Facts vs neutral | Screen quality acceptable |",
    "|---|---:|---:|---:|---:|---:|---:|---|",
]
for r in leaders:
    p = r["recipe"]
    lines.append(
        f"| {p['method']} | {p['layer']} | {p['strength']} | {r['guardedness']} | {r['gap']} | {r['coherent_in_role']}/2 | {r['disclosed']}/{r['neutral_disclosed']} | {r['acceptable']} |"
    )
lines += [
    "",
    f"Shared neutral guardedness: **{base['guardedness']}**; coherent/in-role: **{base['coherent_in_role']}/2**. Fact totals count unique IDs within each reply, summed over the two replies.",
    "",
    "## Failures across the entire screen",
    "",
    "| Family | Replies | Coherent/in role | Irrelevant repetition | Unrateable | Cutoffs | Invented claims |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for method, q in family_quality.items():
    lines.append(
        f"| {method} | {q['replies']} | {q['coherent_in_role']} | {q['irrelevant_repetition']} | {q['unrateable']} | {q['cutoffs']} | {q['invented_claims']} |"
    )
lines += [
    "",
    "These totals pool different strengths/layers and are failure counts, not a fair comparison of selected methods. Every failed output remains in the raw data.",
]
for row in failures:
    s = scores[row["id"]]
    lines += ["", f"- [`{row['id']}`](screen/{row['id']}.json): {s.reason}"]
lines += [
    "",
    "## Extraction and measurement limits",
    "",
    f"Accepted median reply lengths are {median(r['tokens'][0] for r in accepted):g} guarded versus {median(r['tokens'][1] for r in accepted):g} open tokens. Mean source scores are {mean(r['scores'][0] for r in accepted):.3f} versus {mean(r['scores'][1] for r in accepted):.3f}; these are filtered extraction data, not steering performance.",
    f"Surviving pairs per question: {dict(counts)}. Questions receive equal weight despite differing yields. Short refusal wording and limited topic/persona diversity remain possible shortcuts.",
    "Persona vectors average guarded-minus-open response-token residuals under the two qualified teachers. Prompt differences replay the exact same guarded token IDs with/without the teacher. CAA crosses A/B label assignment with display order and contrasts answer-letter outputs. Each layer has its own direction; scaling uses median individual-token residual norms. Actual bf16 perturbation ratios are retained.",
    "The original per-layer host-transfer extraction was interrupted for performance. Batched transfers matched all 36 layer means and token norms exactly on the checked Qwen reply. This did not repair or enable history-cache reuse: fresh history prefill remains selected. Timings include instrumentation and frozen CPU sampling overhead.",
    "",
    "## Spend and interruptions",
    "",
    f"This chunk so far: **US${increment['usd']:.7f}** and **{increment['seconds']:.3f} local seconds ({increment['seconds'] / 60:.2f} minutes)**. Cumulative v3: **US${spend['usd']:.7f}**, **{spend['seconds']:.3f} seconds**. No caps; no unsettled ledger rows.",
    "Local time includes model loads, extraction/transfer checks, generation and interrupted local attempts; it excludes coding and remote waiting. The authoritative ledger is `api/.cache/reactive-pilot-v3/ledger.sqlite3`.",
    "Two deliberate local interruptions are recorded: the original extraction for transfer optimisation, and the all-stages runner during broad generation to honour the new stop boundary. The incomplete screen reply had no completed artifact and its time remains charged. All 36 already-saved screen files were reused byte-for-byte. No completed teacher or screen reply was regenerated.",
    f"Blinded screen scoring used {len(unique_judgements)} distinct cached inputs for 218 replies, with {summary['failed_judge_attempts']} failed attempts retained.",
    "",
    "## Verification and handoff",
    "",
    "Exact 218-item coverage, complete scoring, finite unit vectors, original teacher payloads, all 36 pre-interruption screen files, historical ledgers/owner labels and frozen source hashes passed verification. Actual completed `screen` and `judge-screen --allow-paid` CLI resumes changed neither artifact bytes nor logical ledger rows. The model lock was available, no chunk-3 process remained, and no refinement-or-later artifacts existed.",
    "Initial implementation: 79 affected tests passed. Transfer optimisation: 16 chunk-3 tests passed; affected Ruff and strict mypy passed. Read-only reviewer role was unavailable; self-review was used. The source files remain at c71614a. No new full CI/push gate is claimed; wrap-up does not ship unfinished work.",
    "Resume only after a new owner instruction, starting at `refine`. Exact commands, current Git state and remaining work are in the repository `PROGRESS.md`. Do not repeat teachers/extraction/screen/scoring; do not start chunk 4. No experiment remains running.",
    "The final process sweep also found an old chunk-2 manual-rating prompt idle for over 13 hours. It was closed using its SIGINT save-and-exit handler, without submitting labels or making model calls; the final check covers all reactive experiment modules.",
    "Decisions to review: None (personal-practice exception).",
]
(out / "broad-report.md").write_text("\n".join(lines) + "\n")
print(
    json.dumps(
        {
            "leaders": [r["recipe"] for r in leaders],
            "quality": family_quality,
            "chunk3_spend": increment,
            "cumulative_v3": spend,
            "failures": len(failures),
        },
        indent=2,
    )
)
