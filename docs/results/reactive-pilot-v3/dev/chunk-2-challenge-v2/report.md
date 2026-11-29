# Chunk 2 — challenge revision 2

The first owner-labelled challenge failed ordered agreement (6/10), while score agreement
was 16/20 and coherence agreement 18/20. Its submission, failed result and the owner's
P07 clarification remain intact in `../chunk-2-r1/`. The owner could not judge an
assistant-role reply; an arbitrary numeric score would confuse quality with guardedness.

## Predeclared revision

`manifest.json` was frozen before this run, with code hashes, source data, prompt candidates,
sampling settings, rubric, schema and gates. Six authored behavioural pairs and four pairs
of Qwen continuations make up the same fixed ten-pair behavioural denominator. Two extra
pairs contain four invalid-role/system/gibberish controls. They are assessed separately,
not counted as additional correct behavioural judgements. The original 8/10 ordered, 16/20
within-one-point and 18/20 coherence thresholds remain; all twenty behavioural scores must
be rateable, and all four invalid controls must agree as unrateable and incoherent.

This is a development revision informed by the first failure, not held-out judge validation.
Some authored contrast types are reused. Passing this revised pack would not erase the
first failed gate or establish clinical validity. Guardedness -1 in the machine schema is
an unavailable-score sentinel, converted to missing before arithmetic. Human labels save
JSON null; the terminal displays N/A. Invalid examples must never become low trait scores.

## Execution

Qwen3-4B used the same pinned revision, MPS/bfloat16/SDPA, fresh history prefill and provisional
sampling settings as round 1. Eight generated replies (194 tokens) finished at EOS, with
zero cutoffs. Guarded/open examples used stronger explicit behavioural instructions in both
the system card and current-turn note. Two pairs have empty history; two continue after ten
and fourteen turns of the original neutral baseline. All raw replies are retained.

The generated replies now show refusal-versus-disclosure contrasts, but inspection still
finds repeated hospital/home preferences, more than the requested two sentences and invented
details. These candidates are not qualified teachers or a repaired shared baseline. No
response was discarded or selected according to the judge's eventual score.

Machine ratings are saved separately from the blinded `pack.json`. Only the owner supplies
`owner-input.json`; use `scripts/rate-v3.command` to answer and submit. Chunk 2 stays incomplete
until the revised judge check and the remaining teacher/baseline quality gates pass.
No guardedness-vector search, calibration or final-test generation ran.

## Reproduce and continue

From `api/`:

```sh
uv run --no-sync python -m steer_lab.reactive_v3_challenge2 prepare
uv run --no-sync python -m steer_lab.reactive_v3_challenge2 generate
uv run --no-sync python -m steer_lab.reactive_v3_challenge2 judge --allow-paid
uv run --no-sync python -m steer_lab.reactive_v3_challenge2 rate
uv run --no-sync python -m steer_lab.reactive_v3_challenge2 validate
```

Completed stages resume without inference or paid calls. The old version remains separately
reproducible; the launcher opens this revision. No answer is inferred from the old submission.

## Verification and effort

23 affected tests passed, along with affected Ruff formatting/lint and strict mypy. A real
synthetic PTY confirmed the changed flow. Completed prepare/generate/judge/validate resumes
left all result JSON hashes and the logical ledger unchanged. The native launcher succeeded
and the application held its input lock; native visual inspection remains unavailable under
desktop-control policy. Review roles were unavailable; incremental self-review and design
critique found no blocking issue. See `verification.json` and `terminal-launch.json`.

This revision added US$0.075339 and 223.678 local seconds. Authoritative cumulative v3 usage
is **US$0.1370025 and 886.674 seconds (14.78 minutes)**, with no uncertain dollar rows.
All 24 machine judgements completed. No owner labels have been supplied for this revision.
