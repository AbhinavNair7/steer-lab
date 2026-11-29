# Chunk 2 — failed teacher development round 2

Execution source is commit `a6731c1`; manifests retain exact code hashes. Round 1 was
preparation-only and made no model calls. Round 2 generated all twelve planned Qwen3-4B
replies, followed by blinded Astra high scores. No samples were removed or rewritten.

All three candidates failed: system-only gaps were 0/0, current-turn note gaps 0/2,
and example-note gaps 0/2 at early/late histories. Every early guarded reply disclosed
rather than withholding. Late open replies repeated unrelated hospital/home material.
No teacher was selected and no full prompted conversations ran under this revision.

The screen used fourteen turns from the original failed neutral baseline. That is a useful
stress test but makes baseline repetition and teacher quality hard to separate. Round 3
will qualify its own repaired neutral conversation before using that history in the teacher
screen, with stronger explicit behaviour wording and a dual-placement example candidate.
Original round-2 failures and thresholds remain unchanged. No chunk 3 execution.

Generated 515 tokens across 12 replies; no cutoffs. New local time including model load: 360.889 seconds. New API cost: US$0.3273924. Cumulative v3: US$0.8875589 and 1247.564 seconds.
