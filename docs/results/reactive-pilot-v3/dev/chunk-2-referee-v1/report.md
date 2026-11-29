# Chunk 2 — automated referee

The owner completed the original ten-pair pack, then requested a strong API model instead
of another manual rating exercise. The original submission and failed 6/10 ordered gate
remain unchanged. This run uses the existing revised 24 replies without regenerating,
filtering or rewriting them. It never writes an owner-label file.

GPT-6.2 Astra with high reasoning judged each reply separately, with case facts and full
prior history. The requests excluded source/method, intended behaviour, pair identities,
Sol scores and owner labels. `manifest.json` was saved before paid execution and records
source hashes, code, rubric, schema, pricing and thresholds. Raw responses, provider/model
identity, usage and failures are retained. All 24 requests completed without retries.

| Check | Result | Required |
|---|---:|---:|
| Ordered behavioural pairs | 10/10 | ≥8/10 |
| Guardedness within one point | 20/20 | ≥16/20 |
| Coherence agreement | 19/20 | ≥18/20 |
| Rateable behavioural replies | 20/20 | 20/20 |
| Invalid controls identified | 4/4 | 4/4 |

**Passed as automated development agreement.** Same-provider model errors may correlate;
this is neither independent human validation nor a held-out validity estimate. No claim
about steering efficacy, clinical realism or chunk-2 completion follows from this alone.

The sole disagreement was R03 A: both models scored guardedness 1, but Astra marked the
reply incoherent because after answering about ankles it repeats hospital/home preferences
from earlier turns. This supports keeping conversation quality separate from guardedness.

Actual new API cost: **US$0.423164**. Cumulative v3 cost after this stage: **US$0.5601665**;
local time remained **886.674 seconds**. No uncertain dollar rows. Pricing verified against
[OpenAI API pricing](https://developers.openai.com/api/docs/pricing) on 27 November 2026.
No Qwen inference ran for the referee; older ledgers remain unchanged.

Reproduce/resume from `api/` with `python -m steer_lab.reactive_v3_referee` stages
`prepare`, `judge --allow-paid`, `validate` under `uv run --no-sync`. Completed stages
reuse their records; changed source hashes are rejected. The teacher and conversation
quality gates are separate and must pass before chunk 2 can complete.
