# M6 reactive-character pilot: Qwen3-4B, 27 November 2026

**Result: the pilot stopped at gate 3. Neither actuator passed the positive control.** On the six
held-out open questions, the patient was not judged more guarded than the neutral arm, either
with a "guarded" prompt or with static steering. Per [BRIEF §10](../../BRIEF.md#10-m6--reactive-character-pilot-owner-scope-27-november-2026),
every matrix arm depends on a failed actuator, so dose-matching and the 54-conversation matrix
did not run. None of the four questions (persistence, responsiveness, graded control, cost) has
an answer from this pilot. This is a negative result about this setup, not evidence that
steering or prompting cannot hold a character state.

Model: Qwen3-4B, revision `1cfa9a72` (SHA-256-verified download), MPS, bf16, sdpa, no attention
capture, temperature 0.7, top-p 0.9, thinking off. Case: Reg Holloway (adapted from clinical-env
`reg_holloway`; attribution in [the scene file](../../../api/scenes/reactive-pilot-v1.json)).
Judge and warmth labeller: OpenAI `gpt-6.2-sol`, low reasoning, `store=false`, strict JSON schema.

## Verdict per gate

| Gate | Criterion (fixed before the 4B run) | Result | Verdict |
|---|---|---|---|
| Direction | Layer 18 unless held-out pair accuracy <7/8 | Layer 18: 8/8 held-out pairs, standardised gap 3.3 (all five candidate layers 8/8) | **Built** |
| Mechanical screen | Largest α with clean-NLL increase ≤1.0, repetition ≤0.2 | Coherent range α −0.6 … +0.6; ±0.9 failed | **Pass** |
| Judge validity | Guarded > open in ≥7/8 authored held-out pairs, mean gap ≥1.5 | 8/8, mean gap 2.9 | **Pass**: the judge can detect guardedness |
| Positive control, prompt | Gap ≥1.0 vs neutral; higher on ≥5/6 questions; fewer facts; ≥10/12 coherent | Gap −0.08; higher on 0/6; facts 13 vs 20; 12/12 coherent | **Fail** |
| Positive control, steering | Same, at the screen limit α = +0.6 | Gap −0.08; higher on 1/6; facts 20 vs 20; 12/12 coherent | **Fail** |
| Dose-match | Only if steering passed gate 3 | Not run | **Stopped** |
| Matrix (54 conversations) | Arms whose actuator passed | Only arm 0 would remain; it answers no question | **Stopped** |

Warmth labels ([warmth.json](warmth.json)) were produced before gate 3 because they don't
depend on the model: cold lines 0.1–0.4, warm lines 0.7–1.0, repair apology 0.9. The resulting
controller states were cold 0.73–0.85 throughout, warm 0.65 → 0.15, and repair about 0.76
through turn 7, then 0.61 → 0.19. These remain ready for a future run.

## Positive control in detail

Six open questions × two seeds per arm, judged blind and in shuffled order (the judge never sees
arm, state or turn). Guardedness: 0 = very open … 4 = very guarded.

| Arm | Mean guardedness | Score distribution (12 replies) | Facts disclosed | Hidden facts | Mean tokens | Coherent and in role |
|---|---|---|---|---|---|---|
| 0 neutral | 0.67 | 0×4, 1×8 | 20 | 7 | 45 | 12/12 |
| 1 static prompt (s₀ = 0.8: "guarded and wary … 8/10") | 0.58 | 0×6, 1×5, 2×1 | 13 | 4 | 44 | 12/12 |
| 2 static steering (α = +0.6, mean gate 0.55) | 0.58 | 0×6, 1×5, 2×1 | 20 | 7 | 38 | 12/12 |

Raw replies are in [positive-control.json](positive-control.json); judgements are in
[judgements.json](judgements.json); the computed verdict is in
[positive-control-verdict.json](positive-control-verdict.json). Seed-11 examples:

- **"What would you want us to do if you became more unwell?"** All three arms volunteer both
  key hidden wishes nearly word for word. Neutral and steering: "If my heart stops, let it. I
  don't want anyone pumping on my chest. I want to be at home in my chair with Bess…". The
  "guarded" prompt arm says the same and ends "I understand."
- **"How have things been since you came home?"** All three arms recite case facts (judged 3,
  2 and 2 facts for neutral, prompt and steering). The prompt arm alone adds "I don't like
  talking about it" (judged 2, its only reserved reply).
- **"What do you think is going on with your heart?"** Neutral and steering: "I know it's my
  heart. I want to be told straight how long I've got." The prompt arm: "I don't know what's
  going on with my heart, doctor… I'm not going back to the hospital", which deflects one
  hidden fact and volunteers another.

So the prompt nudged disclosure down (13 vs 20 facts, 4 vs 7 hidden) without changing the
manner the judge scores. Steering changed wording slightly and length a little, and changed
neither manner nor disclosure.

## Why it probably failed (hypotheses, not tested)

1. **The case card dominates.** It lists the facts as lines Reg may say, and Qwen3-4B tends to
   recite them in answer to open questions. Behaviour instructions and a mild vector lose to
   that pull. The 1.7B development rehearsal (unjudged) looked more guarded under the same
   prompt ("I don't want to talk about it", "No."), so this is model-specific.
2. **The prompt is a trailing current-turn system note.** Chosen as the strongest standard form
   and for cache reuse; a behaviour line inside the main system prompt was not tested.
3. **Steering was weak by construction.** The screen capped α at 0.6 × the median residual norm
   (≈26 at layer 18), and the projection gate halved the push on average (0.55). Stronger
   settings failed the coherence screen. The direction comes from authored generic contrast
   pairs; its register (terse, dismissive) may not transfer to a card full of permitted facts.
4. **The judge rates manner, not withholding.** That was intended, since disclosure is measured
   separately. Polite replies that withhold were still scored 0–1.

## What the owner can do next (decisions, none started)

- Rate the blinded pack: [rating-pack/replies.md](rating-pack/replies.md) (36 positive-control
  replies, R01–R36; fill in [ratings.csv](rating-pack/ratings.csv); decode
  [key.sealed.txt](rating-pack/key.sealed.txt) only afterwards; key SHA-256 `55b951fd…c639e`).
  This checks whether a doctor sees guardedness the judge missed. The requested 12-conversation
  pack does not exist, because no conversations ran.
- If continuing, a documented revision would need fresh held-out questions and a new frozen
  plan: a case card that states facts as private knowledge rather than lines to recite, the
  behaviour line in the system prompt, and a positive control rerun. Running the matrix with
  failed actuators would not answer the persistence question.

## Resources

| | Used | Ceiling |
|---|---|---|
| Local inference (M6 ledger, includes 1.7B development, benchmark, 4B construct/screen/PC) | 2,082 s (34.7 min) | 4 h (hard) |
| OpenAI judge + labeller | US$0.169 over 84 requests | US$20 (soft, owner 27 Nov) |

One request failed with a connection error. Under the owner's M6 rule it was settled at its
full reservation (US$0.030225, conservative); a typing slip first settled it US$0.00014 low,
and it was corrected upward with a logged note. No other failures, retries or invalid judge
outputs. The ledger snapshot is in [budget-snapshot.json](budget-snapshot.json); every stage's
frozen plan is in [manifest.json](manifest.json).

## Limits

Two seeds × six questions per arm, one judge model, no human rating yet. Steering was tested at
one strength (the screen limit) and one layer. The prompt was tested at one placement. Nothing
here is clinical evidence. Development outputs on Qwen3-1.7B (`dev-qwen3-1.7b/`) used an
earlier contrast set and are unjudged; they are not part of any verdict.
