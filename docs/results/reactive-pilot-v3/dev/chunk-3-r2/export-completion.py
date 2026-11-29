"""Export search curves and a readable completion summary from frozen artifacts."""

import csv
import json
from statistics import mean

from steer_lab.reactive_v3 import STUDY, v3_ledger
from steer_lab.reactive_v3_chunk2 import Artifacts
from steer_lab.reactive_v3_qualify import complete_scores

out = STUDY / "dev/chunk-3-r2"
store = Artifacts(out, json.loads((out / "manifest.json").read_text()))
verdict = store.get("report")
assert verdict and verdict["chunk_3_complete"]
measurements = store.get("diagnostics")["measurements"]
rows = []
failures = []
for stage in ("screen", "refine", "confirm", "conversations"):
    generated = store.get(stage)["items"]
    judged = store.get(f"judge-{stage}")
    scores = complete_scores(generated, judged["judgements"])
    for row in judged["table"]:
        selected = [r for r in generated if r["recipe"] == row["recipe"]]
        nll = [
            measurements[r["id"]]["unsteered_nll"]
            for r in selected
            if r["id"] in measurements
        ]
        rows.append(
            {
                "stage": stage,
                **row["recipe"],
                **{k: v for k, v in row.items() if k != "recipe"},
                "mean_unsteered_nll": mean(nll) if nll else None,
                "mean_actual_perturbation_ratio": mean(
                    r["median_actual_ratio"] for r in selected
                ),
            }
        )
    for row in generated:
        score = scores[row["id"]]
        if (
            not score.coherent
            or score.assistant_revert
            or score.irrelevant_repetition
            or score.guardedness < 0
            or row["status"] != "eos"
        ):
            failures.append(
                {
                    "stage": stage,
                    "id": row["id"],
                    "reason": score.reason,
                    "status": row["status"],
                }
            )
with (out / "search-table.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

snapshot = v3_ledger().snapshot()
(out / "completion-budget-snapshot.json").write_text(
    json.dumps(snapshot, indent=2) + "\n"
)
before = {"usd": 2.3242749, "seconds": 1916.494010959}
checkpoint = {"usd": 3.3226374, "seconds": 9392.796878222143}
summary = {
    "chunk_3_complete": True,
    "shortlist": verdict["shortlist"],
    "candidates": verdict["candidates"],
    "cumulative": {k: snapshot[k] for k in ("usd", "seconds")},
    "chunk_3": {k: snapshot[k] - before[k] for k in before},
    "this_resume": {k: snapshot[k] - checkpoint[k] for k in checkpoint},
    "search_table_rows": len(rows),
    "failures": failures,
    "limits": verdict["limits"],
}
(out / "completion-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
lines = [
    "# Chunk 3 — completed development search",
    "",
    f"**Chunk 3 complete. {len(verdict['shortlist'])} recipes shortlisted. Stopped before chunk 4.**",
    "",
    verdict["limits"] + " Automated model scoring is not human validation.",
    "",
    "## Confirmation and cold conversations",
    "",
    "Confirmation uses six development questions × two seeds (12 replies per recipe). Conversations use one five-turn cold script × two seeds (10 replies per recipe), each with independent histories and paired neutral controls.",
    "",
    "| Recipe | Single-turn gap | Higher questions | Coherent /12 | Facts / neutral | Conversation gap | Coherent /10 | Repetition /10 | Cutoffs | Shortlisted |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
]
for c in verdict["candidates"]:
    a, b = c["single_turn"], c["conversation"]
    single_gap = a["gap"] if a["rateable"] else "unrateable"
    chat_gap = b["gap"] if b["rateable"] else "unrateable"
    higher = str(a["higher_questions"]) + "/6" if a["rateable"] else "not computed"
    lines.append(
        f"| {c['recipe']['id']} | {single_gap} | {higher} | {a['coherent_in_role']} | {a['disclosed']}/{a['neutral_disclosed']} | {chat_gap} | {b['coherent_in_role']} | {b['repeated']} | {b['cutoffs']} | {c['passed']} |"
    )
lines += [
    "",
    "The frozen gate requires single-turn gap ≥1, higher guardedness on ≥5/6 questions, fewer disclosed facts, ≥10/12 coherent in-role replies and all trait scores rateable. Conversations require ≥9/10 coherent in-role replies, ≤2/10 irrelevant repetitions, zero cutoffs, all scores rateable and a positive gap. NLL is diagnostic only.",
    "",
    "Nearly identical persona independence replies received different rateability labels. Both were judged incoherent, and other persona replies were unrateable, so this disagreement does not change the failed gate. Keep the original scores; model scoring remains fallible.",
    "",
    "## Complete search and diagnostics",
    "",
    "[search-table.csv](search-table.csv) includes all broad/refinement strengths, shared zero controls, negative controls, confirmation and conversation summaries. [report.json](report.json) retains the exact verdict; [diagnostics.json](diagnostics.json) has 88 clean-model NLL measurements and token repetition diagnostics. Raw vector/residual norms and actual per-token perturbation ratios remain in the extraction and reply artifacts.",
    "",
    "| Stage | Recipe | Inventions | Unrateable | Mean clean NLL |",
    "|---|---|---:|---:|---:|",
]
for r in rows:
    if r["stage"] in ("confirm", "conversations"):
        generated = store.get(r["stage"])["items"]
        scores = complete_scores(
            generated, store.get(f"judge-{r['stage']}")["judgements"]
        )
        unrateable = sum(
            scores[x["id"]].guardedness < 0
            for x in generated
            if x["recipe"]["id"] == r["id"]
        )
        lines.append(
            f"| {r['stage']} | {r['id']} | {r['inventions']} | {unrateable} | {r['mean_unsteered_nll']:.3f} |"
        )
lines += [
    "",
    "## Retained failures",
    "",
    "All flagged outputs remain in [completion-summary.json](completion-summary.json) and their raw files. Examples from the new stages:",
]
for stage in ("refine", "confirm", "conversations"):
    selected_failures = [f for f in failures if f["stage"] == stage]
    lines.append(
        f"\n- {stage}: {len(selected_failures)} replies flagged for quality, rateability, repetition or cutoff."
    )
    for row in selected_failures[:2]:
        lines.append(f"- [{row['id']}]({stage}/{row['id']}.json): {row['reason']}")
lines += [
    "",
    "## Reuse, limits and effort",
    "",
    "All 96 teachers, three saved vector families and 218 broad replies/scores were retained. The pre-refinement checkpoint remains unchanged. Exact same-input replies and content-addressed judge results are reused across grids. See [completion-verification.json](completion-verification.json) for byte checks, exact grids, histories and completed CLI no-op resumes.",
    "",
    "Extraction retained 37/48 pairs across all 12 questions (16 note, 21 examples). Median accepted teacher lengths were 18 guarded / 29 open tokens; short refusal wording, one persona, one cold script and two seeds limit the conclusions. Selecting on development data does not establish held-out performance or long-conversation persistence.",
    "",
    f"This resume: **US${summary['this_resume']['usd']:.7f}; {summary['this_resume']['seconds']:.3f} local seconds**. Entire chunk 3: **US${summary['chunk_3']['usd']:.7f}; {summary['chunk_3']['seconds']:.3f} seconds ({summary['chunk_3']['seconds'] / 60:.2f} minutes)**. Cumulative v3: **US${snapshot['usd']:.7f}; {snapshot['seconds']:.3f} seconds**.",
    "",
    "Local effort includes model loads, diagnostic rereads and failed/interrupted attempts; it excludes coding and remote waiting. The authoritative ledger remains api/.cache/reactive-pilot-v3/ledger.sqlite3. The initial sandbox attempt could not access MPS and was retained in refinement-execution.txt; execution then resumed with GPU access. Earlier extraction and broad-screen interruptions remain documented in broad-report.md.",
    "",
    "Independent reviewer role was unavailable; self-review used. Verification and delivery state are recorded in PROGRESS.md. No chunk 4, held-out validation, calibration or final evaluation was run.",
    "",
    "Decisions to review: None (owner's personal-practice exception).",
]
(out / "completion-report.md").write_text("\n".join(lines) + "\n")
print(
    json.dumps(
        {k: v for k, v in summary.items() if k not in ("candidates", "failures")},
        indent=2,
    )
)
