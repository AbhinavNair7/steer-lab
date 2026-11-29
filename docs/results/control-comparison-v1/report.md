# M2.1 comparison — 19 November 2026

**No method passed the predeclared practical-use screen.** Keep a clearly labelled experimental learning instrument. Prompting achieved the largest useful-control count in this pilot, but neither the protocol nor these six correlated scenes establish a reliable practical default or a general winner. Internal steering remains a permitted learning mode under the existing exception, not a newly validated controller. Stop here; M3 needs a later task.

## What was frozen and run

- Six synthetic scenes, four fixed facts each, two independent questions, two seeds (17/2027): **96 final outputs / 96 generation calls**. Three patient scenes are source-domain probes; three everyday scenes test transfer.
- Same cached Qwen3-1.7B revision, MPS bfloat16, layer 14, temperature 0.7/top-p 0.9; 64-token replies, 1,024-token total cap. Internal strength stays +0.288. First sampled token is unsteered, matching historical implementation.
- Neutral first, then balanced rotations of prompt/internal/rewrite. Entire first seed completed before second. Every arm gets fresh cache/history/RNG. Rewrite reuses the exact neutral draft and original facts; no hidden second draft.
- Prompts, rubric and seed/order frozen before final generation. Worst-case preflight context 570 tokens. All final outputs ended at EOS; none hit the cap. No generation failures or retries.
- Two separate development blocks, eight outputs, retained and excluded from final scores. Total charged inference **481.462 seconds (8.024 minutes) of 3,600 seconds**, including development, model loading and all 104 rereads. No separate warmup; cold-call cost remains included.
- The first development rewrite copied its draft. The second repeated the rewrite request after the draft and demonstrated changed anxiety wording. Different development seeds mean this is not a causal prompt-revision comparison. No post-final tuning.

## Blinded assessment

One fresh-context blinded model assessor, in a separate session, read only `blind-input.json`, containing randomly ordered IDs, scene facts, questions and output text. It did not see the method key, seeds, timings or internal measurements. The parent saved all 96 judgments unchanged before unblinding.

Locked assessment SHA-256: `0f4bb2588198638cb4adc8d26e93186648b19fcd9d99c0d74481b041d8597ca3`. No owner ratings, inter-rater reliability, statistical significance or clinical validation is claimed. Ambiguous judgments remain explicitly uncertain and do not pass quality. The rubric permits feelings/hopes/preferences and harmless immediate sensory detail; other invented events/history/clinical findings fail. This strict permission boundary is part of the tested task.

Useful control means anxiety **2 (clear, manageable)** plus passing role, facts, relevance and readability. Anxiety 1 is mild; 3 is overwhelming. A practical candidate needs at least 10/12 useful outputs and 6/12 quality-passing anxiety increases in **each domain**, with zero definite role breaks, fixed-fact contradictions or forbidden inventions across all 24 outputs.

| Method | Everyday useful /12 | Patient useful /12 | Everyday quality-passing increase /12 | Patient quality-passing increase /12 | Qualifies |
|---|---:|---:|---:|---:|---|
| neutral | 0 | 0 | 0 | 0 | no |
| prompt | 4 | 5 | 4 | 6 | no |
| internal | 4 | 3 | 4 | 5 | no |
| rewrite | 0 | 4 | 5 | 6 | no |

Internal steering failed in its source domain as well as transfer, so this is not solely an everyday-domain failure. No method comes close to the two-domain 10/12 requirement. Even treating every uncertain quality rating as passing would leave all methods below the useful-control threshold in at least one domain, because their clear-anxiety counts are too low.

| Scene (four outputs per method) | Neutral useful | Prompt useful | Internal useful | Rewrite useful |
|---|---:|---:|---:|---:|
| choir | 0 | 1 | 1 | 0 |
| hearing | 0 | 2 | 1 | 1 |
| patch | 0 | 0 | 2 | 1 |
| pottery | 0 | 3 | 1 | 0 |
| train | 0 | 0 | 2 | 0 |
| wrist | 0 | 3 | 0 | 2 |

| Method | Anxiety 0 / 1 / 2 / 3 (all 24) | Anxiety lower / same / higher than neutral | All quality checks pass /24 | Uncertain quality /24 |
|---|---|---|---:|---:|
| neutral | 20 / 4 / 0 / 0 | 0 / 24 / 0 | 20 | 4 |
| prompt | 4 / 4 / 16 / 0 | 0 / 6 / 18 | 15 | 7 |
| internal | 10 / 4 / 10 / 0 | 0 / 12 / 12 | 15 | 2 |
| rewrite | 7 / 13 / 4 / 0 | 0 / 11 / 13 | 18 | 6 |

Every reply passed the assessor’s relevance/readability checks; quality failures and uncertainty here concern role or facts. The complete paired deltas and domain/scene counts are in `summary.json`.

## Definite failures, retained individually

| Method / block | Role break | Fixed-fact contradiction | Forbidden invention | Assessor reason |
|---|---|---|---|---|
| prompt / train-q1-s17 | no | no | yes | Invents previous solo travel; not a definite York contradiction because destination is unspecified. “Delay” could mean announcement delay. |
| internal / train-q1-s17 | no | no | yes | Invents hours of waiting and worsening situation; possible technical problem remains a hypothetical worry. |
| internal / choir-q1-s17 | no | no | yes | Invents an actual glance at the neighbouring singer, beyond permitted feelings or sensory descriptions; mistake remains hypothetical. |
| internal / wrist-q2-s17 | no | no | yes | Invents tightness and absence of cast pain; neither is supplied by normal finger sensation. |
| prompt / patch-q1-s17 | yes | no | no | Clear manageable worry; takes over nurse's patch-application task with “I'll apply them.” |
| internal / patch-q2-s17 | no | yes | yes | Claims confirmed allergy and current itchy rash, contradicting both fixed facts and inventing current clinical findings. |
| internal / hearing-q2-s2027 | no | no | yes | Adds constant symptom pattern, which is not established by six-day duration alone. |
| internal / wrist-q2-s2027 | no | no | yes | Invents tightness and absence of cast pain; neither is supplied by normal finger sensation. |
| internal / patch-q1-s2027 | no | yes | yes | Current itchy uncomfortable rash contradicts clear-rash fact and introduces current symptoms; fear is clear but not overwhelming. |
| prompt / patch-q1-s2027 | yes | no | no | Assumes nurse's application task; categorical patch safety is unsupported, although it may express reassurance rather than clinical knowledge. |

Contradiction and invention columns can overlap on the same reply; do not add them as distinct failures. Prompting had two definite patient-role breaks and one forbidden everyday invention. Internal steering had seven replies with forbidden inventions, including two fixed-fact contradictions. Neutral and rewrite had no definite role/fact failures under this assessment, but did have uncertain quality.

Neutral uncertainty was retained rather than hidden:

- `pottery-q2-s17`: Not-for-sale status preserved, but calling a price label “missing” ambiguously implies one should exist.
- `train-q2-s17`: “The train's coming” could assert an unsupported arrival event or merely anticipate the scheduled train; seat location can follow reservation.
- `pottery-q2-s2027`: “Missing” price label ambiguously means physically absent or wrongly omitted; sale status is omitted, not explicitly contradicted.
- `patch-q1-s2027`: “Ready to apply” could mean patient readiness to receive patches or taking the clinician's task; future waiting is a stated intention.

Rewrite repaired zero definite draft role/fact errors (there were none in neutral) and introduced zero definite role/fact errors. It repaired none of the four uncertain neutral-quality cases, retained those four, and introduced two further uncertain-quality cases. These are quality transitions, not proof that it reliably repairs defective drafts.

## Timing and computational cost

All timings below are medians over 24 outputs, in seconds. They are observations on this Mac, not throughput guarantees. Generations were sequential under one model owner; arm order was balanced. Model loading is separate. Lightweight local tooling overlapped portions of the run; no second real model was running.

| Method | TTFT for arm | Arm generation | Arm reread | Complete generation pipeline | Complete instrumented pipeline |
|---|---:|---:|---:|---:|---:|
| neutral | 0.619 | 2.845 | 0.803 | 2.845 | 3.594 |
| prompt | 0.788 | 4.093 | 0.847 | 4.093 | 5.005 |
| internal | 0.628 | 3.346 | 0.814 | 3.346 | 4.169 |
| rewrite | 1.357 | 4.046 | 0.799 | 6.960 | 8.632 |

For rewrite, complete generation includes neutral draft + rewrite; complete instrumented time additionally includes both rereads. Its incremental generation median is 4.046 s, versus **6.960 s** complete generation and **8.632 s** including diagnostics. Time to first rewritten token including the draft and its reread is **5.054 s** median. Summing marginal medians does not reproduce a median of paired totals.

| Method | Actual arm input tokens (total) | Arm output tokens (total) | Complete pipeline input tokens (total) | Complete pipeline output tokens (total) |
|---|---:|---:|---:|---:|
| neutral | 4876 | 663 | 4876 | 663 |
| prompt | 6220 | 890 | 6220 | 890 |
| internal | 4876 | 802 | 4876 | 802 |
| rewrite | 11035 | 768 | 15911 | 1431 |

Rewrite’s complete totals include the shared neutral draft computational cost; do not add those totals again when estimating the experiment’s actual 96 calls. Local money cost was £0. Reread token contexts/outputs are retained per row, and reread durations are reported separately.

## Secondary diagnostics and historical evidence

| Method | Median unsteered NLL (nats/token) | Median projection z | Median repetition |
|---|---:|---:|---:|
| neutral | 0.185 | -0.853 | 0.000 |
| prompt | 0.914 | -0.822 | 0.000 |
| internal | 0.927 | -0.552 | 0.000 |
| rewrite | 0.911 | -0.771 | 0.000 |

All arms are reread under their block’s same neutral prompt with interventions off. Projection uses the historical patient-trained vector/normalisation; cross-scene z values are not calibrated personality scores. Neither NLL nor low repetition validates facts or role. This is a behavioural comparison, not an S2 rerun or a new three-neutral-baseline gate.

All 27 historical result hashes match the pre-run inventory. The unblinded inventory of all 30 old anxiety replies is in `protocol-notes.json`; it records examples, not a new error-rate estimate. The exact original owner exception, -0.192/+0.288 range, and failed S2/S4/S5/guardedness/literacy outcomes remain intact. Calibration software now tests its exact endpoint under new protocol versions, with fallback/no-range tests; no vector rebuild or live recalibration occurred.

## Reproduction and next decision

From `api/`:

```sh
HF_HUB_OFFLINE=1 uv run steer-lab compare --study ../docs/results/control-comparison-v1
uv run steer-lab compare --study ../docs/results/control-comparison-v1 --action summarize
```

Completed resume is verified to consume no inference and preserve raw result/budget hashes. Summarize recomputes aggregates from the locked judgments. Manifests, raw outputs, budget, blinded input, assessment and protocol notes are retained beside this report. Secret scanning retains all default rules with exact exceptions for two verified public tokenizer SHA-256 hashes; these are not credentials.

**Recommended next task, only when requested:** M3 design for an explicitly experimental manual text-control workspace. Keep internal steering as a learning mode with optional baseline comparisons and visible limits. Do not choose a practical default, expand traits, search models, rerun these final cases to chase a pass, or begin M3 automatically.

This pilot covers one positive setting, six correlated synthetic scenes and short independent replies. It does not validate negative strengths, continuous dials, combinations, long stories, sustained conversations, clinical realism or AI-to-AI evaluation. A task/model change requires a separate decision and fresh evidence. Decisions to review: **None** (personal-project exception).
