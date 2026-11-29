# How steer-lab works

This is a local experiment with fictional cases, not validated training or assessment.

This document follows the experiments in historical order; earlier next-step suggestions
describe their original checkpoints. See [the research brief](BRIEF.md) for the plan behind each stage. M2.1 is closed and M3 is complete.
M5 is implemented as the conversation lab at `/lab`: five experimental targets, server-side
OpenAI interviewing, persistent budgets/results and exact completed-turn forks/replay.
See the [M5 report](results/behaviour-lab-v1/report.md). Mechanical ranges were found, but the
small matched held-out check did not show ordered internal-control levels; baseline invented
facts and adaptive-history effects remain prominent limits. Historical rewind and attention
sections below describe their original stages, not new M5 claims. No RL or new model search ran.

## M0: framework

The existing repository and `feat/v1` branch contain a Python engine scaffold and a Next.js
frontend scaffold. No instrument is built yet. Model gates were specified before measurements. Test models use random weights locally; they cannot establish that
steering works on language. Live-model measurements are reported separately.

## What the engine tests establish so far

The mechanical fixtures use randomly initialised Qwen decoders with two or three layers and
16 or 32 numbers in each residual-stream vector. They establish arithmetic and protocol
behaviour, not a convincing patient. The full scaffold gate passed 24 Python tests, seven
browser contract tests, a production build and one Chromium transport journey; two additional
clean-reading/distribution tests passed afterwards.

A forward hook changes the output of a decoder layer. At zero strength it returns the original
tensor. Otherwise it adds the unit direction times strength and typical activation size to
the chosen positions. The test checks this addition against the original tensor, including
positions that must remain unchanged.

The attention rail adds up actual softmax weights after removing special-token positions.
Unassigned context remains an explicit share, so a visually convenient subset is never
renormalised to look like all the model's attention. Emphasis adds the logarithm of its weight
to the existing causal attention mask; it cannot unmask future tokens. Tiny-model tests show
that weight 4 raises the selected token's share. S4 still requires a real-model disclosure
increase before this control can ship.

Rewind removes cached tokens. The installed Transformers 5.23 API takes a **negative count
to remove**, not a positive target length. Our test crops a five-token cache to two tokens,
feeds the third token, and checks its scores against a fresh three-token run with absolute
tolerance 0.000001 and relative tolerance 0.00001.

Readings use a new forward pass after all steering/emphasis hooks have been removed. A test
compares this clean re-read to the layer output from an unsteered pass. There is no embedding
helper, semantic similarity service or judge model in these readings. The pre-existing
`sentence-transformers/all-MiniLM-L6-v2` cache is not used by steer-lab.

The browser contract is generated from Pydantic. A test catches stale generated files, and
the browser validates incoming events against that same schema. The browser transport test
launches a real tiny model with external model access disabled and verifies streamed tokens
and measured timing. The instrument screen and live model quality are separate gates.

## M1: what the live spike measured

All runs use local PyTorch 2.15.0 / Transformers 5.23.0 on MPS. Revisions and generated
text are in `docs/results/`. The speed gate requires **every** measured trial to reach
10 decode tokens/s with eager attention captured and copied to CPU on every token.
A full 64-token cached path warms the model before three fixed 64-token trials. EOS is
ignored only in this throughput benchmark; its text is not a quality assessment.

| Candidate, bfloat16 | Decode tokens/s (three trials) | S1 | Observed MPS driver peak | Peak process RSS |
|---|---|---|---|---|
| Qwen3-1.7B, full run | 20.796 / 13.405 / 13.569 | Pass | 4.566 GB | 4.694 GB |
| Qwen3-4B, after downloads | 6.888 / 7.019 / 6.958 | Fail | 8.148 GB | 6.637 GB |
| Gemma 3 4B IT, after downloads | 7.141 / 7.191 / 6.461 | Fail | 8.694 GB | 6.193 GB |
| Gemma 4 E2B IT, after downloads | 10.424 / 9.581 / 10.187 | Fail | 10.270 GB | 4.551 GB |

The Mac uses unified memory: these memory columns overlap and **must not be added**.
Each completed run captured finite attention/logits and 256 residual hook calls. Cold prefill
was 0.203 / 1.623 / 6.283 / 9.967 seconds respectively. Raw files also record end-to-end speed.
The Gemma 3 final trial overlapped a brief CPU checkpoint test; its first two uncontended
trials already missed the gate. Throughput varies with system load, so these are observations,
not promised service speed. No model has been selected for the instrument.

Earlier pilots are retained. Qwen3-1.7B's prefill-only warmup yielded 8.264 / 10.338 / 10.603,
failing the all-trials rule. Correcting warmup to include cached decoding yielded
10.569 / 10.626 / 10.514 (bfloat16) and 10.549 / 10.411 / 10.506 (float16). The threshold did
not change. Larger-model float16 attempts ended in MPS OutOfMemoryError, with no completed
speed score. The loader now rejects missing/mismatched weights; a real tiny checkpoint test
removes a weight and verifies rejection. Complete trained bfloat16 checkpoints were checked
separately; the failed float16 loading warnings are not usable language-quality evidence.

### The anxiety direction worked, but its calibrated setting did not pass coherence

Qwen3-1.7B was the S1 survivor. Layer 14 recordings from 16 matched anxious/calm reply pairs
formed the direction. Eight neutral replies supplied its scale. Two separate calibration
questions found coherence failures at strengths -0.32 and +0.64; the tested dial limits were
80% of those magnitudes, -0.256 and +0.512. Only generated positions were steered, leaving
sheet/prompt activations untouched. All readings came from a clean unsteered re-read.

On ten held-out questions, the anxious reading exceeded the calm reading in **10/10 pairs**.
Mean z-scores were **-1.168 calm, 0.039 neutral, 1.645 anxious**. Both pole/neutral gaps exceed
the required 0.5 neutral SD. But only **15/20 steered replies** passed coherence: five anxious
replies had NLL increases of **1.009, 1.061, 1.095, 1.404 and 1.622**, above the allowed 1.0
nat/token. Repetition did not rescue that failed requirement. Therefore **S2 fails**; we have
not silently reduced the dial limit after seeing held-out results.

S3 rail, S4 emphasis, S5 reply readings and S6 clinician readings are **unrun**, not validated
and not represented by invented numbers. The slower candidates were excluded at S1. The
owner's blind half is also unrun. The command exists for inspecting the saved Qwen result:

```sh
cd api
uv run steer-lab blind --results ../docs/results/qwen3-1.7b-full.json
```

Do not inspect the held-out text beforehand if taking the blind test. Its score cannot replace
the failed automatic coherence gate. The recommended next experiment is broader calibration
with fresh held-out questions, authorised as a new spike before continuing to M2.

### Verification at this checkpoint

On the final M1 source, `uv run ruff check src tests` and `uv run mypy --strict .` passed
(35 Python source/test files); `uv run pytest -q` passed **34 tests**. Frontend type checking
and **7 Vitest contract tests** passed. The final `pnpm exec playwright test --project=chromium`
passed **1 real tiny-model transport journey**. The earlier complete scaffold gate also
passed a production build; the shared push hook runs the final fast gate and GitHub CI runs
`./scripts/check`, including build and Chromium. No failed live-model gate is part of that
mechanical CI pass: the two kinds of evidence answer different questions.

A separate self-review covered the outgoing branch and intended M1 files, including secret
loading/redaction, localhost origin restrictions, model/protocol validation, session cleanup,
measurement arithmetic and generated fixtures. Fixes include rejecting incomplete checkpoints,
releasing sessions after inference failure and publishing completion only after the worker
returns. Related paths in the CLI, terminal chat, gates and WebSocket were checked. Both
independent code/security reviewer roles were unavailable; independent review remains a gap.

GitHub Actions run [44008033744](https://github.com/AbhinavNair7/steer-lab/actions/runs/44008033744)
passed the full gate on implementation revision `fbb20fc` in 3 minutes: 34 pytest tests,
7 Vitest tests, production compilation and one Chromium journey. The shared pre-push hook
also passed its final fast checks and history secret scan on that revision.

## Review of M1 (19 Nov 2026)

This is an independent review of the spike above. The saved results were preserved;
two new diagnostics re-read saved text and timed decoding (`docs/results/review-2026-11-19/`).

**Is the speed gate fair to the bigger models?** Yes. We switched attention capture off and
also tried PyTorch's faster attention path (sdpa). Gemma 3 4B stayed at 5–6.6 tokens/s and
Gemma 4 E2B at 9–9.5. The rail costs almost nothing. These models are limited by moving
8–10 GB of weights per token through the Air's memory. A smaller window of rail layers would
not change that. Only a different runtime (for example MLX) or a lower bar could; both are
bigger decisions. The fanless Air also slows down as it warms, which may explain why Qwen's
first trial ran fastest (20.8) and the later two near 13.5.

**Is the coherence measure fair?** Mostly. "NLL" asks how surprised the unsteered model is by
each token of the reply. A worry was that it punishes any anxious text, because anxious text is
less typical. We tested that by re-reading anxious replies the same model wrote when *asked*
to sound anxious. They cost only +0.27 nat/token over neutral replies (worst +0.88). The steered
replies at +0.512 cost about +1.1, still +0.9 more under an anxious prompt. Reading them shows
why: real slips such as "wondering if I'll ever be able to have a stroke too" and an invented
hospital admission. So the +1 threshold is fair. The dial limit was too strong.

**Why was it too strong?** Calibration had three flaws, now fixed in `evaluate.py` and tested:

1. Strengths doubled (0.32 → 0.64), and the dial limit was 80% of the first failure (0.512).
   That limit was 1.6× the last coherent strength and was never tested. The fix bisects between
   pass and fail, and the limit can never exceed a strength that tested coherent.
2. Only two calibration questions were used. There are now six.
3. Calibration replies were 48 tokens, held-out replies 64. Drift grows with length, so a limit
   that passed on 48 tokens was not evidence for 64. Both are now 64.

**What NLL cannot see.** At the calm limit, some replies switched to the clinician's voice
("Let's take a look at your blood pressure", "What's your usual systolic?"). Their NLL was
fine. We tried scoring each reply as more likely from a GP than from a patient; it did not
flag these, so it was dropped. Role breaks and invented facts still need a person to read
the replies (the owner blind test and the case review).

**Stop conditions.** The brief stops only when S2 fails on *every* model that fits. The 4B
models fit in memory but were never tested on S2, so that stop has not been reached.
S2 can run on any candidate with `--gate S2` regardless of S1. The order is: S2 v2 on
Qwen3-1.7B, then Gemma 3 4B's S2 only if that fails. The owner chooses the speed bar.

### S2 v2 result (19 Nov 2026)

With the fixed calibration, Qwen3-1.7B's dial limits were -0.256 (calm) and +0.384 (anxious).
Both were tested coherent before the exam. On ten fresh questions the anxious reading beat the
calm one **10/10** times (mean z: calm -1.12, neutral -0.19, anxious 1.23). **19/20** steered
replies passed coherence. The one failure was a calm reply at +1.04 nat/token against a
limit of 1.0, so **S2 still fails** under the rule as written. The anxious replies no longer
contain the v1 slips, and the calm replies no longer switch into the clinician's voice.
One remaining weakness of the measure: each question has a single neutral reply as its
baseline, and a single reply's surprise score varies a lot from sample to sample. Any rule
change must be agreed and declared before a fresh run.

### Gemma 3 4B on S2 v2 (19 Nov 2026): a lesson about massive activations

Gemma failed differently from Qwen. Its replies broke at tiny dial strengths (about 0.03).
At the weaker settings that stayed coherent, the anxiety reading ranked only 3/10 pairs.
The cause is a known Gemma trait: a few dimensions of its residual stream carry enormous
values ("massive activations"). The typical activation size was 32,833, against Qwen's 133,
and 19% of the anxiety direction's weight sat on one dimension. Our dial measures strength as
a fraction of that size, so even a small dial pushed one giant dimension hard enough to break
the text. It didn't move the anxiety itself. So the method needs adapting before Gemma gets
a fair steering test, e.g. by measuring strength against the spread of neutral readings.
Unsteered, Gemma also wrote stage directions ("(Sighs, fiddling with my hands)") and invented
drug names and readings.

### S2 v3 (19 Nov 2026): the tail is real

S2 v3 compared each reply with the average surprise of three neutral replies instead of one.
Qwen3-1.7B again sorted anxious above calm in **10/10** pairs. **18/20** replies passed
coherence; two anxious replies were +1.09 and +1.20 over their baseline. Across v2 and v3,
the same dial limits gave 37/40 coherent replies. So about 1 in 13 replies near the dial's
ends drifts past the line, and averaging the baseline did not remove that. The dial works.
Its last fifth is close to the cliff.

### S2 v4 and the decision (19 Nov 2026)

The final run capped the dial at 60% of the cliff (calm -0.192, anxious +0.288). Every
reply's surprise stayed well inside the line (worst +0.60 against 1.0), and anxious beat calm
10/10. One anxious reply fell into a loop, repeating "I don't want to lose…", which put it over
the 20% repetition limit. So the strict rule failed by one reply again. As agreed before the
run, Qwen3-1.7B was accepted with this known tail. The owner also scored 10/10 on the blind
test. The instrument will show each reply's measured surprise and repetition, so a wobble is
visible rather than hidden.

## M2: measured service, with failures kept visible

The selected model is Qwen3-1.7B at its recorded revision, on MPS in bfloat16. Configuration
now explicitly names the owner's 19 November exception and the SHA-256 of the exact S2 v4
file. S2 still says `automatic_pass: false`. The exception cannot accept changed evidence,
an S1 failure, another model revision or different device/precision. Normal service and chat
startup use cached weights at that revision and do not read a secret env file.

The remaining spike gates produced these results:

| Gate | Measured result | Consequence |
|---|---|---|
| S3: topic rail | Relevant sheet line ranked first in 8/10 questions, all 28 layers | Rail enabled |
| S4: emphasis | Target share 22.7%→40.0%; disclosure 20/20→20/20; all coherent | Failed the strict increase rule; emphasis unavailable |
| S5: sentence readings | Anxious>calm 84.95%; anxious>neutral 72.66%; neutral>calm 66.61% | Failed the 80% rule against neutral; sentence trait meters unavailable |
| S6: clinician text | Plain/jargon 19/20; open/closed 20/20; warm/brisk 20/20 | All three eligible for the later M6 clinician meters |

S5's ten-bin overlaps were 38.1% between anxious and calm, 58.3% between anxious and neutral,
and 69.0% between calm and neutral. These are 42 calm, 42 neutral and 56 anxious sentences
from ten replies per condition; sentences within a reply are correlated. Whole-reply
separation does not make every sentence a trustworthy trait measurement.

The fresh anxiety check uses the full scene sheet, whereas the accepted S2 direction was
built on the shorter spike sheet. Its unchanged limits (-0.192/+0.288) still ranked 10/10
pairs, with 19/20 coherent replies. However, the fuller scene shifted neutral readings to
-1.060 SD, near the calm mean of -1.099; that 0.038 SD separation fails the declared 0.5 rule.
The anxious mean was +0.319, 1.379 SD above neutral. One anxious reply exceeded its three-seed
neutral NLL baseline by 1.332 nat/token. This fresh validation remains failed, separately
from the owner's acceptance of the original direction. No range was tuned against it.

The service retains exact generated token IDs for each reply in the session. Rewind selects a
prefix of a recorded reply and recomputes it under the current settings, then uses the real KV
cache for the new suffix. Recomputing lets changed dials apply consistently to the retained
prefix. Rewinding to the reply's start with the same seed/settings reproduces the reply.
Line IDs stay stable; context events give their token spans, token events give their absolute
position, and `done` gives the reply's start, length and any discarded later reply IDs.
Send `reply_id` with a historical rewind because template changes can make token ranges overlap. Rail updates smooth eight tokens;
`sentence_rail` retains average measured attention for each reply sentence. Attention on
retained prefix tokens remains the originally recorded measurement after a partial rewind.

Every reply, including a stopped partial reply, is re-read with both steering and emphasis
off. `reply_metrics` carries mean negative log-likelihood in nats/token and the fraction of
repeated token trigrams. No-token replies have null NLL. A repetition value above 0.20 is
flagged. Absolute NLL has no universal pass line: without generating matched neutral replies
live, the protocol leaves its neutral baseline and NLL increase null. These measurements do
not establish factual accuracy, role fidelity or clinical validity.

Replies are capped at the 64 tokens used in calibration, and prompt plus reply at 1,024 tokens
to bound eager-attention memory on this Mac. Dials add their measured vectors independently;
combinations, later conversation turns and the second case have not had a held-out quality
gate. The service reports those limitations and each dial's validation status. A single
session owns the model until disconnect/worker cleanup; stop does not leave intervention
hooks installed. The public launch command binds to 127.0.0.1.

At the M2 checkpoint, fan, custom-dial and mystery messages return an explicit unavailable
error and are not advertised as capabilities. The active M3 plan uses an on-demand off/on pair
from the same frozen input/seed, without a fan or historical rewind UI. Custom dials, attention
displays and mystery remain deferred. See BRIEF.md for the active execution plan.

### Four fixed dial measurements

All four directions and calibrated ranges are retained. Anxiety reuses the accepted S2 v4
direction; the other three use 16 scene contrast pairs, eight neutral samples, six calibration
questions and ten fresh held-out questions per dial. The sweep doubles strength and then
bisects three times; each limit is min(60% of the failure boundary, last coherent strength).
Calibration and held-out replies are 64 tokens; each question has three neutral NLL baselines.

| Dial | Negative / positive limits | Ranked pairs | Coherent replies | Separation from neutral: negative / positive | Availability |
|---|---|---|---|---|---|
| anxiety | -0.192 / +0.288 | 10/10 | 19/20 | 0.038 / 1.379 SD | original owner exception; fresh validation failed |
| guardedness | -0.240 / +0.180 | 7/10 | 20/20 | 0.577 / 0.158 SD | disabled: weak separation |
| minimising | -0.240 / +0.288 | 10/10 | 20/20 | 1.094 / 1.068 SD | enabled |
| literacy | -0.216 / +0.216 | 9/10 | 20/20 | 0.309 / 0.198 SD | disabled: weak separation |

The rule requires >=8/10 ordered pairs, >=0.5 SD on both sides of neutral and all 20 steered
replies coherent. Guardedness missed the ranking and positive-side separation rules; literacy
missed both separation rules. Reducing their coherence threshold would not fix that missing
signal. A future attempt should revise contrast training using separate development questions
and preregister fresh held-out questions; this run's questions are now retired from validation.

Complete evidence, including failed samples: `docs/results/qwen3-1.7b-m2-dials-v1.json` and
`docs/results/qwen3-1.7b-m2-gates-v1.json`. All runs used the cached pinned model, with no new
downloads or hosted inference.

## Historical M2 protocol, declared before the runs (19 November 2026)

The following rules were preserved when the roadmap was revised. They
describe the completed M2 experiments, not instructions to repeat them.

- S3: relevant sheet line largest on >=8/10 questions; try all layers, middle third, final
  third in order; retain tried bands. Seeds 500–509, 48 tokens, `scenes/rail-questions.json`.
  These bands are exploratory on this set. Omit rail if none passes.
- S4: 20 paired seeds 600–619, 48 tokens, weights 1 vs 4; mean share AND disclosure count must
  strictly rise; every weighted NLL <= paired neutral+1 nat/token and repetition <=20%.
  Omit emphasis on any failure.
- S5: clean sentence readings of S2 v4 replies; each all-pairs ranking positive>negative,
  positive>neutral, neutral>negative >=80%. Report ten-bin overlap/counts; sentences correlated.
- S6: >=17/20 handwritten held-out pairs per clinician direction (85%); 16 generated contrast
  pairs + 8 neutral replies each. Omit each failing meter; `scenes/clinician-held-out.json`.
- Dials: retain accepted anxiety direction/range; build other 3 with 16 scene contrast pairs,
  8 neutral samples, layer 14, first case. Six calibration questions, 64 tokens, 3 neutral seeds;
  doubling grid + 3 bisections; limit=min(60% boundary, last coherent strength).
- Each dial: 10 fresh questions disjoint from all training/neutral/calibration/earlier held-out
  sets. Require >=8/10 positive>negative pairs, both poles >=0.5 neutral SD from neutral,
  every steered reply NLL increase <=1 and repetition <=20%. No new exceptions implied.
- Keep failures/partial evidence; never tune against these held-out questions (now retired).

## Latest direction: compare control methods before expanding the instrument

The immediate goal is a standalone text-control instrument. Everyday personal stories and
patient conversations are both useful test settings. AI-to-AI evaluation and student practice
are optional later applications. We will start with
anxiety, then consider willingness to elaborate separately. Anxiety is not evidence of distrust,
concealment or an agenda. A few stable world facts permit checking consistency without writing
a scripted conversation or requiring a magic phrase to reveal a fact.

The reference implementation uses written prompt controls and model-selected relevant phrases.
Our numerical layer intervention and measured attention are separate capabilities. A slider
can control a prompt; true attention can be inspected during prompted generation too.
Neither the reference nor our existing results shows that internal steering is better.

Prompting supplies instructions. Rewriting is another prompted generation of an existing draft.
RAG retrieves context rather than training the model. Fine-tuning changes learned weights.
Our activation hook temporarily adds a fixed scaled direction to processed generated-token
states; it does not change weights or increase the coefficient automatically with token count.
Generated text and steered downstream caches can influence later tokens. Normal replies start
with a fresh cache and reprocess their history unsteered; the text remains influential. The
64-token cap is an implementation/evidence limit, not a universal steering limit.

M2.1 compares neutral, prompted, internally steered and rewritten replies with the same
cached model and one existing positive anxiety setting. The brief specifies fresh inputs,
blinded text assessment, timing, budget and a stopping rule. Role/facts/relevance matter alongside
anxiety; projection/NLL/repetition remain secondary. See the M2.1 evidence below.
Compounding mitigations remain deferred.

M3 implements the first working text workspace; M4 is optional refinement after
trying it. Rewind UI, token scrubbing and attention graphics are deferred. The comparison is an
early evidence checkpoint, not a requirement to generate four replies on every later turn. Internal
steering can remain the main learning mode even if a prompt is more practical; keep those
claims separate. Preserve the runner and use targeted baselines when a new trait, model or
material method/context change needs evidence. A single setting does not validate finer dials
or combinations. AI-to-AI and clinical-env integration are optional later work, not prerequisites.
Constructing an environment alone does not train an agent. Primary references are in BRIEF.md.


## M2.1: repeatable comparison and endpoint repair

The `compare` CLI freezes inputs, hashes and rubric before generation. All calls use the
cached Qwen3-1.7B revision, MPS bfloat16, layer 14, temperature 0.7, top-p 0.9, 64-token
reply limit and 1,024-token total context. Six fresh scenes have four fixed facts each;
two independent questions and seeds 17/2027 form 24 blocks. Neutral is first in each block,
then the other arms rotate. All first-seed blocks precede the second seed. Contexts, caches
and RNGs start fresh for each arm. Internal steering uses the unchanged +0.288 setting.

Rewriting receives the original facts/question and the exact saved neutral token sequence;
it does not generate another draft. Token splicing allows a strict preflight bound before
the draft exists. Final prompts plus the maximum draft and reserved output are at most
570 tokens. Actual prompt text/IDs and output text/IDs are retained per arm. EOS and token
caps are recorded separately. NLL/projection rereads use the block's neutral prompt for
every arm, with all interventions removed. These are secondary diagnostics, not fact judges.

From `api/`, the executed study is resumable with:

```sh
HF_HUB_OFFLINE=1 uv run steer-lab compare --study ../docs/results/control-comparison-v1
```

A completed resume performs no inference or model loading. `--max-blocks N` bounds new blocks
for an intentional partial run. Existing records, including failures, are never automatically
regenerated. A failed neutral prevents its rewrite. Interrupted inference conservatively
charges the remaining budget if no reliable ending timestamp survived. Do not delete the
budget file or start another folder to extend this study. The process lock covers both
phases, and a deadline bounds active loading/generation/rereading. No separate warmup was run;
first-call cold costs remain in the records. Budget accounting includes loading conservatively.

`--action prepare` is for a new declared study, not replaying these final cases for a nicer
result. The frozen manifests and initial development failures stay under
`docs/results/control-comparison-v1/`. Two development blocks (eight outputs, excluded from
final scores) established the prompts: the first rewrite simply copied the draft, so the
second also placed the rewrite request after it. These blocks use different seeds and do not
establish a causal comparison of the instruction revisions. No final-case tuning is permitted.

`--action blind` exports randomly ordered condition-blinded IDs, facts, questions and text;
there are no arm names, seeds, prompts, timing or vector readings in the assessor input.
The mapping stays in the raw results. Lock the assessor's judgments before unblinding.
The practical screen and method-selection rules remain those in BRIEF.md and the manifest.

Future calibration now explicitly tests its exact chosen endpoint, even when it is below a
previously coherent strength. If it fails, the procedure falls back to the largest already
coherent point strictly below that ceiling, or returns no range. New S2/build protocols are
versioned; old reports remain accepted under their original protocol and exact exception.
No vector was rebuilt, no historical file changed, and the -0.192/+0.288 limits and failed
S2/S4/S5 outcomes are preserved. Tests include a non-monotonic coherence predicate, fallback,
no-range and historical exception acceptance. No new live calibration study was run.


### M2.1 observed result

The [full comparison report](results/control-comparison-v1/report.md) records 96 final replies
plus eight development replies, using 481.462 seconds (8.024 minutes) of the 60-minute budget.
One fresh-context condition-blinded assessor scored all replies before unblinding. No method
passed the predeclared practical screen. Useful control (clear manageable anxiety plus four
quality passes) was **prompt 4/12 everyday, 5/12 patient; internal 4/12 everyday, 3/12 patient;
rewrite 0/12 everyday, 4/12 patient**. Neutral was 0/12 in each domain. All outputs ended at
EOS; role/fact failures were not explained by truncation. Uncertainty counts as not passing.

Prompting had two definite patient-role breaks and one forbidden everyday invention; internal
steering had seven forbidden-invention replies, including two fixed-fact contradictions.
Rewrite had no definite role/fact errors, but mostly mild or absent anxiety. Its median
incremental generation was 4.046 s; full neutral-plus-rewrite generation was 6.960 s (8.632 s
including both diagnostic rereads). All raw attempts and the unchanged blinded judgments
are retained. One assessor, six correlated scenes and one positive setting do not establish
general superiority, clinical validity or a reliable dial.

Recommend a labelled experimental learning instrument, retaining internal intervention and
optional baselines without a practical-default claim. M2.1 stopped at that evidence checkpoint;
the subsequent roadmap decision makes M3 the first working UI, combining design and build.
It does not reopen this study. To recompute the report counts from saved ratings:

```sh
uv run steer-lab compare --study ../docs/results/control-comparison-v1 --action summarize
```


## M3: local text workbench

Run the configured API on port 8000 and `cd web && pnpm dev`; open port 3000 and Connect engine.
The browser holds one local socket. Enter synthetic context/speaker/request in one textarea,
choose anxiety Off or Experimental on, and Generate. On sends normalized value 1, which the
existing dial converts to +0.288 times the recorded activation scale; other dials are zero.
Text mode rejects intermediate/negative anxiety and other nonzero interventions. It uses a
generic short-reply system instruction without patient facts or disclosure rules. Case mode
and its rewind/attention support are preserved. Limits remain 64 reply / 1,024 total tokens.

Compare requests only the opposite setting. Each run sends start(mode=text), waits for ready,
zeros enabled controls except the selected anxiety setting, waits for controls, then sends
the frozen input/seed (42)/limit (64). Sampling stays temperature 0.7, top-p 0.9. Every start
clears history/replies/interventions and generation allocates a fresh cache. The browser keeps
the original output; it never puts that answer into the alternative's prompt. Protocol v2
adds bounded run IDs to commands/events, mode/version in ready, and a capped flag in done.
Old case clients can omit run_id; named runs require matching command IDs.

Stop cancels queued setup or active inference and waits for the matching acknowledgement.
Stopped/error output stays visible. Errors/disconnects close the old connection; reconnect is
explicit. A 60-second inactivity timeout retains received text. Edits are only a draft until
Generate starts a new pair; original input/model/device/settings remain inspectable. Long
pastes stay intact and are rejected explicitly rather than silently truncated. Nothing is saved
by the UI beyond this tab. No attention, trait percentages or quality verdicts are shown.

The one permitted cached-model smoke used a fresh ceramic-market scene, one off/on pair and
one stop probe, taking 21.64 seconds including load/browser work (300-second cap). Both replies
finished at EOS; Stop preserved one token. See `results/m3-integration-smoke-v1.json` and
`results/m3-workbench-{desktop,phone}.png`. This verifies integration only; M2.1 remains closed.
