# steer-lab

**Can you control a language model's character by editing its internal activations instead of its prompt?**

steer-lab is a local research instrument for answering that question honestly. It runs open-weight
models (Qwen3 1.7B and 4B) on a laptop, adds *steering vectors* (directions in the model's residual
stream) at chosen layers and strengths, and compares the result against ordinary prompting and
rewriting. Every comparison uses gates written down before the run, blinded scoring, positive
controls and a cost ledger, and every failed result is kept.

The short answer, after six milestones: **on a 4B model, prompting wins.** Steering finds real
internal directions, but in the dose range where text stays fluent they shift the model's
probabilities without changing what the character actually says.

> Fictional, synthetic cases only. This is a learning and research project, not a validated
> clinical or training tool.

---

## The question

Interactive characters (practice patients, story characters, game NPCs) need a *state* that the
author controls: how anxious, guarded or open the character is right now. Prompting is the obvious
method, but it is visible, it competes with everything else in the context, and in long
conversations it fades. Activation steering promises a hidden, continuous dial: compute the
direction that separates "guarded" from "open" inside the model, then add it during generation.

The project asks whether that promise holds up under a fair, pre-registered comparison on
hardware an individual can own.

## Headline results

| Milestone | Question | Result |
|---|---|---|
| **M1** — local spike | Can a laptop run steering fast enough, and on which model? | Qwen3-1.7B selected. Gemma models failed: a few residual dimensions carry huge activations, so norm-scaled steering broke text at tiny strengths. |
| **M2** — engine and dials | Can a steering dial be calibrated to coherent strengths? | Measured service with an anxiety dial; the coherence gate stayed failed and is recorded as such, not waived silently. |
| **M2.1** — first fair comparison | Prompt vs steering vs rewrite, 96 blinded outputs, 6 scenes | **No method passed** the practical-use screen. Useful-control totals: prompt 9/24, steering 7/24, rewrite 4/24. |
| **M3** — workbench | A usable UI to see the effect | Next.js workbench: same input and seed with steering off and on, side by side. |
| **M5** — behaviour lab | Five behaviour axes in interviewed conversations | **Inconclusive**: the held-out probe could not detect behaviour at all (no passing positive control). Lesson: always prove the test can see an effect first. |
| **M6 v1–v2** — reactive character | Does a steered "guarded" state hold better than a prompted one over a conversation? | Steering failed the positive control twice. Prompting passed at turn 1 but decayed by turn 2. |
| **M6 v3, chunks 1–3** — rebuild | Three vector families, single-layer search across depth, development data only | **Empty shortlist.** Finalists moved guardedness only at doses that wrecked fluency. |
| **M6 chunk 3b** — diagnosis | *Why* did steering fail? | Runtime verified correct; the Persona direction is real but too weak in the fluent range. **Study closed; prompting is the method.** |

## How the research was run

The interesting part of this project is less the result than the discipline that made the
result trustworthy.

- **Gates before data.** Each milestone fixed its pass/fail thresholds, sample grid, seeds and
  budget in a frozen manifest before any generation. No threshold was revised after seeing
  results, and failed runs were never re-rolled.
- **Positive controls.** A "no effect" result means nothing unless the measurement can detect
  an effect it should. M5's inconclusive outcome came from missing exactly this, and every
  later study started with one (a prompted trait in M6, a French-language vector in chunk 3b).
- **Blinding.** Outputs were scored by a judge blind to method, strength, turn and order. The
  judge was validated first against authored pairs and invalid controls, then re-tested for
  test–retest agreement.
- **Matched random controls.** A steering vector only counts if it beats random directions and
  label-shuffled vectors of the same size at the same layer.
- **Predictions written down.** The diagnostic round stated, before running, what each
  explanation would predict. One prediction was wrong (a vector did pass the readout), and the
  report says so.
- **Budgets and provenance.** A persistent ledger meters every API call and local inference
  second. Artifacts carry SHA-256 envelopes, and frozen evidence is re-hashed before reports.
  Total cost of the final study: US$4.69 in judge calls and ~11 hours of local compute.
- **Size the experiment to the decision.** One diagnostic grid ran ~9,500 cells where the
  verdict needed far fewer. That lesson (multiply out and time the grid before freezing it) is
  part of the record.

## The final diagnosis (chunk 3b)

Chunk 3's search failed. Before committing to more tuning, a review compared each finalist
vector's dose with its natural size. The steering had been applied at roughly **5×, 7× and 20×
the vector's own raw norm**, and steered text scored 3.5–6.3 nats/token under the clean model
(neutral: 0.25). Five explanations were possible: excessive dose, selection noise from two-sample
screens, a brevity/refusal confound, too little capacity in a 4B model, or a runtime bug.
Three diagnostics separated them:

| Test | What it checks | Prediction | Result |
|---|---|---|---|
| **D1** French positive control | Does the injection pipeline work at all? | Pass near k = 1–2 | **Pass** at k = 1: 12/12 French and coherent. No bug. |
| **D2** teacher-forced dose curves | Does the real vector beat 5 random + 3 permuted controls at small doses, without fluency cost? | No vector passes | **Persona passes at k = 1** (beats all controls on 6/6 questions, fluency cost 0.21). Prediction wrong. |
| **D2** generation gate | Does that change what the character says? | — | **Fails**: guardedness gap +0.17, disclosed facts 9 vs 9 neutral. |
| **D3** confounds | Is the effect just "be brief" or "refuse"? | Brevity overlap above random | Brevity cosine above random; removing the confound span keeps 80.5% of the effect. Refusal control could not be built cleanly, so that part stays open. |

**Interpretation.** The Persona direction is real, but it is mixed with refusal-like and
length-like components. To flip what the character actually says, the push must be large
enough that those components degrade the text first (k = 2 already costs 1.04 nats/token). On
this model the fluent window and the behaviour-changing window don't overlap. Prompting
separates the same guarded/open states with a gap of about 2 points, so a full
steering-vs-prompting comparison would only have re-confirmed the loss. The study stopped there.

This is consistent with published work finding that prompting usually beats steering
([AxBench](https://arxiv.org/abs/2501.17148)), and that steering effects do not simply grow with
model size ([scaling CAA across Llama-2 7B–70B](https://arxiv.org/abs/2507.11771)).

## Architecture

```
web/  Next.js (App Router, TypeScript strict, Tailwind)
      ├─ /     text workbench: one control, Generate/Stop, steering off vs on
      └─ /lab  conversation lab: interviews, saved runs, compare, fork, replay
        │  WebSocket, protocol types generated from the Python models
api/  FastAPI + PyTorch engine (Python 3.12, uv)
      ├─ forward hooks add  alpha · unit_vector  to a decoder layer's residual output
      │  at the prompt tail and generated positions; zero strength returns the tensor unchanged
      ├─ vector builders: Persona (response-averaged), prompt-difference, CAA (A/B contrasts)
      ├─ measurement: clean-model NLL, repetition, teacher-forced log-probability readouts
      ├─ blinded judging, frozen manifests, SHA-256 evidence envelopes, cost ledger
      └─ tests run on tiny random-weight models: no download, token or GPU needed
```

Hardware for every result: Apple M4, 16 GB, MPS, bfloat16.

## Repository map

| Path | Contents |
|---|---|
| [`docs/BRIEF.md`](docs/BRIEF.md) | The working research plan: goals, constraints, pre-registered gates and the decision after each result |
| [`docs/HOW-IT-WORKS.md`](docs/HOW-IT-WORKS.md) | Mechanics and measured results, milestone by milestone |
| [`docs/results/`](docs/results/) | Every report plus raw evidence (prompts, replies, scores, vectors, failures) |
| [`docs/results/reactive-pilot-v3/dev/chunk-3b/report.md`](docs/results/reactive-pilot-v3/dev/chunk-3b/report.md) | Final diagnostic report |
| [`docs/DESIGN.md`](docs/DESIGN.md) · [`docs/verification.md`](docs/verification.md) | UI design plan; how each journey and experiment stage is verified |
| `api/` · `web/` | Engine, experiment runners and tests; web workbench and lab |

## Run it locally

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/), Node 24 and pnpm.

```sh
./scripts/setup          # restore locked dependencies
./scripts/check          # format, lint, types, unit tests (tiny random models)

cd api && uv run steer-lab serve      # engine on ws://127.0.0.1:8000/ws
cd web && pnpm dev                    # http://127.0.0.1:3000
```

The workbench uses cached Qwen3-1.7B weights. The conversation lab's interviewer needs an
`OPENAI_API_KEY` in an ignored `api/.env` (see `.env.example`). Test mode uses a deterministic
interviewer and needs no key.

## What I'd do differently

- **Run the positive control first, always.** Two milestones lost their answer to a measurement
  that could not see an effect.
- **Express dose in the vector's own units from the start.** Scaling by typical activation size
  hid that the steering was many times larger than the difference it represented.
- **Clean contrasts matter more than clever extraction.** Whatever else differs between the
  paired examples (length, refusal) ends up inside the vector.
- **Pick the cheapest decisive test.** A larger model on a rented GPU would be the next step if
  steering mattered to a product. For this goal, prompting already works.
