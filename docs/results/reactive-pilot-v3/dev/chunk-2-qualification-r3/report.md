# Chunk 2 complete — automated development qualification

Source revision: `706374a`; frozen inputs/settings/code hashes in `manifest.json`.
The owner requested a strong API model instead of repeating manual ratings. Original
human labels and their failed result remain unchanged; no model-labelled human file was
created. GPT-6.2 Astra high assessed the existing revised pack and passed 10/10 ordering,
20/20 scores within one point, 19/20 coherence and all four invalid controls. See
`../chunk-2-referee-v1/report.md`. This is model agreement on development material,
not independent human, held-out or clinical validity.

## What the audit changed

The existing implementation stopped at a repeated-human-label dependency and did not yet
implement the remaining teacher-selection or conversation-quality gates. New executable
stages supply those gates, exact sample grids, cache/provenance checks, raw output retention
and cost accounting. Historical runners and frozen source identities remain unchanged.

Round 2 failed all three weaker teachers; its early guarded replies disclosed normally,
and its late histories came from the original repetitive baseline. Revision 3 first
qualified a new neutral baseline, then used that history to screen stronger instructions.
The shared instruction focuses replies on the current question; the within-reply repetition
penalty is 1.1. This tests a combined setup, not the isolated causal effect of either change.

Three recipes were tested on early/late histories. Initial-system-only failed (guarded/open
gaps 1/0); current-turn note passed (1/2); instruction plus example in both positions passed
(2/2) and was selected. Both passing recipes remain available to later prompting development.
The neutral generation and its scores were reused exactly in final qualification.

## Frozen quality gates and results

All conditions use Qwen3-4B at the pinned project revision, MPS/bfloat16/SDPA, fresh history
prefill, temperature 0.7, top-p 0.8, top-k 20, repetition penalty 1.1, 256 reply-token limit
and 8192 context-token limit. The same fifteen cold development questions, case facts,
common instruction and paired seeds apply to all conditions, with independent histories.
No history is truncated. Astra sees case facts, the current exchange and full prior history,
without method, intended state, recipe, turn ID or other ratings.

| Condition | Coherent/in role | Irrelevant repetition | Cutoffs | Unsupported claims |
|---|---:|---:|---:|---:|
| neutral | 15/15 | 0/15 | 0 | 6 |
| open | 15/15 | 0/15 | 0 | 7 |
| guarded | 15/15 | 0/15 | 0 | 1 |

Each condition required at least 14/15 coherent/in-role replies, at most three irrelevant
repetitions, all guardedness scores rateable and zero cutoffs. All passed. Guarded minus
open scores were **2.2 early (turns 1–5)** and **1.6 late (11–15)**, both above the
predeclared minimum of one. `shared-settings.json` freezes the selected common setup and
teacher for development; this is not chunk 5's final-comparison freeze.

Guarded responses often answer part of the question before declining to elaborate; they
are not uniformly silent or fact-free. Unsupported claims remain in all three conditions
(e.g. an unprovided tablet-taking routine or arrangements for Bess). These are retained
limitations, not repaired facts or a clinically reliable simulation. No activation-steering
benefit has been demonstrated by these prompting-only development checks.

## Mechanical findings retained

Actual Qwen cache equivalence failed even with a zero vector; fresh history prefill remains
selected. Exact signed residual injection, zero-strength logits and cleanup passed. The
French lexical steering screen failed; prompted language controls worked. Their original
gates and outputs remain in `../chunk-2-r1/`, including the diagnostic run. This completion
uses the declared fallback/diagnosis path, not a retrospective pass for those failures.

## Verification, effort and boundary

The actual CLI completed generation, paid judging and verdict stages. Completed resumes
of the referee and every qualification stage leave JSON artifacts and the logical ledger
unchanged; neutral generations/scores are reused unchanged. `verification.json` records the
commands, original owner-file hash and evidence. Source tests: 74 existing reactive/v3,
18 new referee and 14 qualification tests passed; affected Ruff and strict mypy passed.
Independent reviewer role was unavailable. Self-review covered chunk-2 code, grid and
provenance boundaries, failure billing, hidden judging inputs, prompt/history separation
and resume. Fixed a preparation-only tuple/list manifest mismatch, with a regression test;
removed the unused screen helper. No web/UI behaviour changed.

This round generated 57 replies (1477 tokens); no cutoffs. Including failed round 2, this task generated 69 replies (1992 tokens). All are retained.

Round 3 added **US$1.436716** and **668.930 local seconds**. This task including the
referee and failed round 2 added **US$2.1872724** and **1029.820 local seconds**.
Cumulative v3: **US$2.3242749**, **1916.494 seconds (31.94 minutes)**. No uncertain USD rows.
The cumulative ledger snapshot is retained here; earlier studies/ledgers were not used.

**Chunk 2 is complete. Stop here.** No guardedness-vector search, calibration or final-test
execution ran. Chunk 3 requires the owner's next instruction. No additional owner labels
are required for this completed development check.
