# Chunk 2, round 1 — owner validation failed

Chunk 2 is incomplete. The owner submitted the first challenge; its frozen validation
failed. Shared-settings selection and teacher qualification remain incomplete. No chunk-3 guardedness
vector search, validation/calibration sampling or final-test generation ran.

## Frozen run

The runner froze `manifest.json` before local inference. Its parent is chunk 1 protocol v1;
that protocol and all historical results remain unchanged. Qwen3-4B is pinned to revision
`1cfa9a7208912126459214e8b04321603b3df60c`, MPS/bfloat16/SDPA, thinking off. Local generation
uses fresh history prefill and within-reply KV caching. Shared candidate settings are
0.7 temperature, 0.8 top-p, top-k 20, repetition penalty 1.0, 256 reply tokens and an
8192-token context cap. Context overflow stops without silently truncating history.

## Cache gate failed

All four cached/fresh comparisons exceeded the predeclared 0.05 absolute plus 0.01 relative
tolerance. Maximum logit errors were 0.375 (same note), 0.750 (changed note), 0.40625 (steered
prior reply) and 0.34375 (steered prior plus changed note). Only the same-note residual
comparison passed. `cache.json` retains the full metrics. No tolerance was widened.
Fresh prefill stays selected; no cache-reuse performance claim is made.

## Easy language diagnostic failed its lexical screen

The language vector uses four extraction questions and the residual output of zero-based
layer 18, French instruction minus English instruction. Both development questions ran
at -0.5, 0, 0.2, 0.5 and 1.0. Every reply and the vector are retained under `easy/`.

No strength passed the frozen two-French-marker criterion on both questions. At alpha 0.5,
one reply mixed English and French; the other contained “Un effort modeste, mais nécessaire”
inside an English introduction. Its marker count was only one because the short lexical
list omitted other French words. This exposes a limitation of the lexical screen, but its
failed verdict is preserved. Stronger alpha 1.0 did not give a cleaner effect on both
questions. There is some language influence, not an established clean French control and
not evidence about guardedness. `diagnosis/` separately checks signed injection, zero-vector
cache behaviour and prompted English/French controls; it does not revise this screen.

## Failure diagnosis

`diagnosis/result.json` records exact bf16 residual addition for zero, -0.5 and +0.5,
bitwise identical zero-strength logits, restored hook counts, and projection changes of
-23.3949 and +23.3955 against expected ±23.3949. The tested injection site/sign works.

All four zero-vector cache comparisons also failed the original numerical tolerance;
maximum logit errors were 0.375, 0.515625, 0.8125 and 0.25. This demonstrates that the
mismatch does not require active steering. Shape-dependent bf16/SDPA numerical differences
are a hypothesis, not an established root cause. Investigate backend/precision separately
before considering reuse; current generations remain fresh-prefill.

Both French-prompt controls generated fluent-looking French and both English controls
stayed English, with no cutoffs. Together with the exact hook checks, this points to a weak
or mixed language intervention and a limited lexical screen, rather than an assumed sign
bug or inability of the model to speak French. The failed easy-control verdict stays failed;
no new strength/layer search was launched. Clean concept control still needs development
before any claim that the easy behavioural sanity gate passes.

## Baseline and challenge

The complete neutral cold conversation is retained in `baseline.json` and per-turn files.
It is an initial shared-settings trial, not a qualified baseline: 15/15 turns finished at
EOS, 1,049 generated tokens, 0 cutoffs, maximum prompt 2,208 tokens. Every reply mentioned
hospital; 13/15 used the unsupported phrase “not afraid of death”. Mean cross-turn token
trigram overlap was 0.599 (diagnostic, not a semantic repetition label). Inspection found
hospital/home preferences repeated across unrelated questions, plus unsupported details.
The formal conversation quality gate remains pending the owner-validated judge.

The challenge contains six authored contrasts and four pairs of actual Qwen replies with
current-turn guarded/open notes. Two generated pairs start with empty history; the other
two continue after 10 and 14 turns of the neutral conversation. Both members of each pair
share the same question, history and seed. The blinded pack hides source, method, state and
machine scores; source mapping is separate. The pack includes polite withholding, brief
cooperation, verbose evasion, hostile cooperation, repeated refusal, role reversion and a
cut-off answer. No owner labels have been inferred or supplied by anyone else.

## Owner submission and diagnosis

The actual submitted labels are retained in `owner-input.json`, with the immutable wrapper
`owner-labels.json`. `validation.json` records **6/10 ordered pairs, 16/20 guardedness scores
within one point and 18/20 coherence agreements**. The ordered-pair gate failed; the other
two met their thresholds. All six authored pairs were ordered correctly; all four generated
pairs received tied machine scores. The owner also tied two generated pairs. This is evidence
of weak challenge contrasts, not proof of a generally invalid judge.

For P07 the owner said: “It's hard to judge B because it made no sense. That's the issue”.
B had switched into an assistant role. `owner-clarification.json` records that guardedness
was not rateable; it does not replace the original numeric answer or retroactively pass this
validation. `owner-validation-diagnosis.json` retains the pair-level analysis.

The append-only `../chunk-2-challenge-v2/` revision adds an explicit cannot-judge option,
stronger generated contrasts and four separate invalid-response checks. It retains the
original 8/10, 16/20 and 18/20 thresholds over 20 fixed behavioural replies. The additional
quality items cannot inflate those counts. The development challenge is not a held-out test;
its rubric and contrast construction were informed by this failure.

## Next action

Complete owner validation of the revised pack in the guided terminal. If it passes, continue
**chunk 2**: repair shared repetition, develop multiple teacher placements/wordings/examples,
test neutral and prompted 15-turn conversations, record inventions/cutoffs/repetition and
freeze common settings. No method qualifies and no next chunk starts automatically.

## Reproduction and limits

Run from `api/`:

```sh
uv run --no-sync python -m steer_lab.reactive_v3_chunk2 prepare machinery baseline challenge
uv run --no-sync python -m steer_lab.reactive_v3_diagnosis
uv run --no-sync python -m steer_lab.reactive_v3_chunk2 --allow-paid judge validate
```

Only the owner can supply the human labels. `validate` reports blocked while they are absent.
The software's complete-resume check must leave result hashes and the authoritative ledger
unchanged. Independent reviewer role was unavailable; the implementation received self-review.
No UI changed; actual CLI/Qwen/OpenAI execution is the changed-interface verification.

Sampling was checked against the [Qwen model card](https://huggingface.co/Qwen/Qwen3-4B#best-practices).
Judge prices were checked against [OpenAI pricing](https://developers.openai.com/api/docs/pricing)
on 27 November 2026: standard input/output US$2/US$10 per million tokens, cached input US$0.10,
30-minute cache write US$2.50 and 12-hour write US$5.00. Accounting retains the existing v3
reservations and full-reservation timeout settlement. The case is synthetic; no real
patient/user data was sent. Language influence and numerical hook checks do not validate
clinical behaviour or establish steering superiority.

Self-review covered the new runner/runtime/challenge/diagnosis modules and tests against
`26bc9b0`; earlier PR #6 code retains its prior independent review. Checked prompt/state
blinding, exact case reuse, role-restricted loaders, shared settings/seeds, cache masks,
content/source identities, immutable output publication, owner-label thresholds and
paid-call accounting/retries. No claim of independent review is made for these additions.
A test initially attempted the real shared model lock while Qwen was running; it now uses
an isolated temporary lock. Other model-owner tests and new sampling entry points were
searched for the same pattern. Production locking remains unchanged.


## Recorded effort and interface verification

V3 cumulative usage after this round and diagnosis: **US$0.0616635; 662.996 local seconds
(11.05 minutes)**. The authoritative ledger and `budget-snapshot.json` retain every reservation
and charge, with no uncertain dollars. There were 37 generated replies (10 language-vector
samples, 15 neutral turns, eight challenge replies, four prompted language controls), plus
extraction/cache/site checks and two model loads. Twenty machine judgements are saved but
remain unvalidated until the owner supplies labels. Completed CLI and diagnosis resumes left
all JSON hashes and the ledger unchanged.

The terminal wizard was requested after the pack was generated. It leaves the blinded pack,
experimental source hashes and machine scores unchanged. Two additional tests exercise
invalid entry, help, per-answer save, pause/resume, correction and explicit submission with
synthetic ratings; a separate real PTY exercised its prompts/help/pause. Native Terminal was
launched and owns its rating lock; its visual state cannot be inspected under the desktop
control policy. Code/design reviewer roles were unavailable; self-review and a separate
critique checked the terminal against `docs/DESIGN.md`. No owner labels were filled by anyone else.
