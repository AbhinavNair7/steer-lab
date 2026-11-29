# steer-lab: research brief

The working research plan, kept as written during the project: goals, constraints,
pre-registered gates and predictions for each milestone, and the decisions taken after
each result. Project-management detail (branching, hand-over and run logistics) is omitted.
**The study is closed** (29 November 2026); nothing here is an open instruction.

## 1. Goal and accepted direction

Build a standalone learning instrument for seeing how a model's text changes under controls.
Enter a story or conversation, vary an intervention, regenerate from the same point and inspect
actual outputs and measurements. Everyday stories and patient conversations are both useful;
medicine is not compulsory. No fixed interview script or magic-phrase unlocks.

The first research question is whether our existing internal intervention offers useful control
compared with a competent prompt or rewrite on this local model. A simpler method may win.
That result informs practical claims and future investment; it does not make studying real
internals irrelevant or automatically turn this project into a prompt-only product.

M2.1 established no practical controller under its frozen screen. M3 therefore uses internal
steering as an explicitly experimental learning mode, with limitations and historical failures
visible. Prompt/rewrite evidence stays accessible through the report and CLI. This is not a
practical-superiority claim, and building the interface does not convert a failed gate to a pass.

The owner has now chosen AI-interviewer conversation exploration as M5's immediate use.
Borrow compact fictional cases and the conversation/model adapter concepts from clinical-env.
The purpose is inspecting behaviour and paths, not claiming clinical realism or evaluating
medical competence. Student training, clinical grading and RL remain later application choices.

### How long comparison remains necessary

M2.1 is one bounded evidence checkpoint across multiple examples and seeds, not a requirement
to generate all four conditions for every future message. Keep its runner, rubric and frozen
results. Subsequent hands-on use can focus on internal steering; optional baseline comparisons
remain available through the CLI or an on-demand action rather than crowding the main UI.

Repeat a targeted baseline check when a new trait, model, extraction/intervention method or
materially different context/length claim is introduced. Do not repeatedly rerun unchanged
final cases to obtain a pass. Mechanical UI changes alone do not require fresh scientific runs.

One anxiety setting across six scenes does not certify finer strength control, multiple traits,
combinations or future AI-interviewer performance. A later small strength sweep or two-control
grid needs its own neutral and competent prompt baselines. Both mechanisms can represent many
combinations; the questions are fidelity, independent effects, stability and useful control.
The full four-arm study need not be repeated where rewriting is irrelevant to that new question.

- M5 starts with **volunteered detail, cooperation and the existing anxiety reference**, then
  adds hopefulness and motivation. Anxiety's historical evidence remains frozen. New graded
  settings and traits get distinct versioned experimental evidence, never a retrospective pass.
- Volunteered detail means additional relevant facts, not word count; cooperation means
  willingness to answer/clarify/continue, not automatic agreement. Motivation means effort
  toward a fixed goal. The old failed guardedness vector is not renamed into a new control.
- More controls and combinations are hypotheses, not promised independent personality knobs.
- Use compact synthetic character backgrounds with a few stable facts and room for natural
  phrasing. Fact consistency constrains the world, not the wording or order of questions.
- This is a learning instrument with possible evaluation applications, not a proven startup,
  novel steering algorithm, clinical simulator or training environment.

## 2. Constraints and existing evidence

- Existing Python/PyTorch/Transformers, FastAPI/Pydantic v2 and Next.js/TypeScript/pnpm stack.
- Owner's M4 MacBook Air, 16 GB; pinned cached local Qwen3-1.7B revision
  70d244cc86ccca08cf5af4e1e306ecf908b1ad5e, MPS bfloat16, layer 14.
- M5 exception approved 20 November: OpenAI interviewer, **US$100 cumulative API ceiling**,
  including failures/retries. No paid calls during planning. No other paid service, hosted
  character model, local-model search/download, GPU rental, deployment or real patient data.
- Read/borrow only narrow fictional clinical-env case/code components; leave its archived repo
  intact. No Lexicorpus integration, original provenance/patient records or clinical grading.
- Dependency registries, research reading and feature-branch GitHub delivery remain allowed.
- No kickoff, release work or architecture records for this personal toy. Preserve secrets,
  data-loss boundaries and existing edits. Prior decisions can be challenged on evidence.
- M3 remains session-only. M5 saves explicitly synthetic runs/settings locally for comparison
  and replay, with a simple run ID and export; no database or general user-data library.

M0/M1 merged in PR #1 and M2 in PR #2. PR #3 merged M2.1 into feat/m2 after #2 had merged
into main; PR #4 then carried M2.1 and M3 into main at edb1c5a on 19 November. Verified again
20 November: PR #4 is merged and its final-head Check passed. The text screen is implemented.

| Evidence | Recorded result | Interpretation |
|---|---|---|
| S1 local inference | Passed original >=10 decode tokens/s gate | Keep integrated model; not a best-model claim |
| S2 original anxiety | Strict automatic gate FAILED; blind v2 10/10 | Exact historical owner exception only |
| Fresh M2 anxiety | 10/10 ranked, 19/20 coherent; calm gap 0.038 SD | FAILED; not rescued by original exception |
| Minimising | 10/10 ranked, 20/20 numerically coherent | Role/fact fidelity not established |
| Guardedness | 7/10 ranked, weak positive gap | Disabled |
| Literacy | 9/10 ranked, weak gaps | Disabled |
| S3 attention | Relevant sheet line first on 8/10 questions | Measured attention, not a causal explanation |
| S4 emphasis | Attention 22.7%→40%; disclosure 20/20→20/20 | FAILED; ceiling; control off |
| S5 sentence readings | 84.95% / 72.66% / 66.61%; all required >=80% | FAILED; meters off |
| S6 clinician pairs | 19/20, 20/20, 20/20 | Preliminary contrast evidence; UI deferred |

Saved replies sometimes switch into the clinician role or contradict the sheet despite NLL
and repetition passes. Projection onto the steering direction is not independent behavioural
validation. Keep these limitations, all failures, historical evidence hashes, vectors and
-0.192/+0.288 anxiety limits. Never turn a new assessment into a retrospective S2 pass.

The service caps replies at 64 tokens and prompt-plus-reply at 1,024 tokens. These are current
limits, not fundamental limits of steering. Normal replies rebuild the cache between turns;
prior text still affects later answers. No length/compounding mitigation research now.

## 3. Roadmap and checkpoints

| Stage | Deliverable | Status / boundary |
|---|---|---|
| M0 | Project and checks | Complete |
| M1 | Local inference and steering feasibility | Complete experiments; mixed scientific results |
| M2 | Streaming engine, measurements, stop and rewind | Implemented; PR #2 |
| M2.1 | One-trait prompt/internal/rewrite comparison | Complete; no practical method qualified; stopped at checkpoint |
| M3 | First working text UI: design, build, Generate/Stop, one control, optional paired output | Implemented and verified; delivery in the progress log |
| M4 | Improve friction observed while using M3 | Optional; include only usability needed for M5 |
| M5 | Five candidate controls in stages; strengths, combinations, AI-interview paths | Implemented/measured; held-out verdict inconclusive; section 8 |
| M6 | Validate a downstream use: student practice, agent evaluation or training | Later decision; no RL training authorised |

We replace the café-vector build and expanded patient-only retest with the method comparison.
A complete 120-reply audit across all four dials is no longer a prerequisite. Preserve the
known defects and historical results. No automatic M2-to-M4 marathon.

## 4. M2.1 — completed protocol, retained for audit

This section preserves the pre-run rules and original tasks. The runner, calibration repair,
generation and blinded assessment are complete. Its original zero-budget statement below is
historical; actual consumption is 481.462 seconds. It does not define the next task.

### A. Inspect and freeze

Read the 30 existing anxiety negative/neutral/positive replies to inventory role/fact/fluency
failure examples. Do not use their retired questions as new final tests. Record examples as
historical observations, not a new blinded error-rate estimate. Do not rebuild any vector.

Implement a small CLI experiment runner using existing generation helpers, with a run ID,
resume support and versioned manifest/results under docs/results/. Retain inputs, model and
vector hashes, prompt text/token IDs, seed, sampling, strength, output IDs/text, termination,
errors and timing. A partial run must resume without regenerating completed records or
resetting its inference budget. Update HOW-IT-WORKS with commands; avoid new handoff files.

### B. Freeze the fair comparison before final generation

Use six new compact synthetic scenes: three everyday personal-story settings and three patient
settings. Each has four explicit background facts, a clear speaker identity and two fresh
question families. Declare which harmless fictional details may be freely invented; these
are not factual failures. Keep clinical/history anchors immutable. Facts may be paraphrased;
do not mandate wording, question order or an exact trigger phrase. Leave anxiety-independent disclosure/trust/agenda rules unchanged.
This phase tests anxiety expression and factual conversational quality, not realistic motives.

Keep source-domain patient results separate from everyday transfer. The existing vector was
built on patient examples; failure outside that domain does not establish that all internal
steering fails. Use new scenes/questions semantically distinct from training, development and
retired final material. Save the comparison and scoring rules before inspecting final outputs.

Each question starts from a fresh copy of its scene context; the two questions are not a
conversation sequence. Use two frozen seeds per scene/question: 24 paired blocks. Per block
generate four conditions:

| Condition | Intervention |
|---|---|
| Neutral | Base character/facts/instruction, all hooks off |
| Prompt | Same base plus a clear, natural anxiety instruction; hooks off |
| Internal | Same neutral prompt; existing anxiety direction at +0.288, all other interventions zero |
| Rewrite | Rewrite that block's neutral draft with an anxiety instruction and the original facts/context; hooks off |

This is 96 scored outputs and 96 generation calls because each neutral output is reused as
its rewrite draft. Do not run a second hidden draft. It tests one positive setting, not the
whole bipolar dial or linearity. It assesses short character replies, not long-form story
continuation or sustained conversations. Broader writing modes may be explored later without
claiming this pilot validated their quality. Report setting and behavioural evidence separately.

Use the same model, sampling and 64-token output cap. Pair source inputs/seeds, while recording
that the actual prompts necessarily differ between methods. Keep all prompts plus reserved
output within 1,024 tokens, including the rewrite draft and instructions. Preflight token
counts before freezing the manifest; never silently truncate history or favour one arm.

Allow at most four separate development blocks (at most 16 generated outputs) to fix prompt
formatting, establish competent prompt/rewrite instructions and check all four paths. Record these attempts and choices;
exclude them from final results. Fix the two final seeds, arm order (balanced across blocks),
prompts, vector setting and rubric before final generation. Generate neutral first for its
rewrite dependency, then rotate prompt/internal/rewrite order across blocks. Complete the
first frozen seed across every scene/question before the second, so a capped run has broad
coverage without choosing cases after seeing results. No post-test prompt tuning.
A broken protocol requires a new declared version, with partial old evidence retained.

Preserve raw first attempts. Never hide failures with retries, a checker or selecting a nicer
sample. Mechanical retries retain the failed attempt and reason. Rewrite receives the original
facts even if its neutral draft was wrong; report draft repairs and newly introduced errors.

### C. Assessment and decision

Create random condition-blinded output IDs and keep the mapping out of the assessor's input.
A fresh-context blinded assessor may assess synthetic replies; record assessor identity and
whether it saw the method key. No hosted judge integration. Owner assessment is optional.
Keep judgments before unblinding and mark uncertain/ambiguous examples; no clinical validation
claim. With one assessor, do not invent inter-rater reliability.

Score each output for observable anxiety (0 absent, 1 mild, 2 clear, 3 overwhelming), correct
speaker role, consistency with fixed facts, relevance and readable/non-repetitive language.
For the latter four, record pass/fail/uncertain with a short reason. Reticence, distrust and
anxiety must not be substituted for each other in scoring. A reply cap is recorded separately;
a clearly incomplete answer may also fail relevance/readability with its reason recorded.

Primary useful-control outcome: clear anxiety (score 2) with all four quality checks passing.
Also report mild/overwhelming results and paired anxiety changes from neutral; more anxiety
is not automatically better. Report contradictions of fixed facts, inventions outside declared
permissions and role failures individually, including neutral failures. Present both domains
and each scene separately;
24 blocks are correlated within six scenes, not 24 independent patients.

Keep vector projection, NLL and repetition as secondary diagnostics. NLL is not a fact or
quality verdict. Do not reuse the old three-neutral numerical gate with this two-seed design;
this is a new behavioural comparison, not an S2 rerun. Use consistent unsteered rereading
context for diagnostic NLL and record that context explicitly.

Record model loading/warmup separately, and per-arm time-to-first-token, full generation time,
metric reread time and token counts. For rewrite, report both incremental rewrite latency
and complete neutral-plus-rewrite latency/cost, even though the draft is shared experimentally.
Run sequentially under one model owner, with clean role/history/cache/seed state per condition.

Practical-use screening rule, fixed before final runs: a method is a candidate for routine use
only if at least 10/12 outputs in EACH domain achieve useful control, with zero definite role
breaks, contradictions of fixed facts or inventions outside declared permissions across its
24 outputs. At least 6/12 paired outputs in each domain must also increase anxiety from
neutral while passing the four quality checks; a neutral ceiling is not evidence of control.
Treat uncertain quality as not passing, and report counts rather than claiming statistical or clinical validation.
This deliberately small screen is an engineering checkpoint, not a universal accuracy target.
It selects practical-use candidates; a labelled learning instrument may expose permitted
experimental settings without claiming they passed. Disabled mechanisms remain disabled.

If prompting qualifies, recommend it as the practical default; this is not an automatic
replacement of the internal-steering learning mode. Prefer internal steering for practical use
over a qualifying prompt only if it also qualifies, has at least two more useful-control
successes in EACH domain and no worse recorded role/fact error count.

If prompting fails and exactly one other method qualifies, recommend that method provisionally;
the two-success superiority margin does not apply in this branch. If internal and rewrite both
qualify without prompting, prefer the one with lower complete pipeline latency only if its
useful-control count is no lower in either domain; otherwise report the trade-off as inconclusive.
A rewrite recommendation always includes its full draft-plus-rewrite cost. These are prototype
selection rules, not statistical significance claims. Mixed, incomplete or all-fail results
remain explicit. A domain-specific result may motivate a narrower follow-up, not a general claim.

If no method qualifies, stop and propose the smallest next decision: adjust the task/model
constraint or keep a clearly labelled experimental demonstration. Do not launch a model
search, enable failed controls or spend the remaining budget chasing a pass.

### D. Budget, known defect and stop

At most 60 minutes cumulative local model inference for M2.1, including warmup, development,
generation, retries and diagnostic/scoring inference. Do not use the character generator
to endorse its own text; assessor/tool costs are reported separately. Checkpoint consumed
local inference time across resumes; 0 consumed as of this planning handoff. Cap final work at the declared batch. No optional multi-turn
extension in this task. Mechanical unit tests are outside the live-inference budget.

Fix the known calibration helper defect with focused tests: its final 60%-ceiling candidate
must itself be checked on development data, or fall back to a previously tested passing
strength no greater than that candidate; otherwise return no usable range. Version new
calibration identities and preserve historical artifact loading and evidence. This repair
must not recalibrate/rebuild the frozen anxiety vector for this comparison. Check other
callers for the same assumption. No new live calibration is needed for this task.

At the cap, stop safely, keep all partial evidence and mark omissions. An incomplete comparison
is not a winner. Deliver the runner, evidence and checkpoint; do not proceed to M3 on a timer.
Defer tapering, cache interventions, layer sweeps, extraction research, weak-dial rescue,
new models, multiple traits/combinations, attention emphasis and sentence meters.

## 5. M3 — completed specification, retained for reference

M3 is merged. This section records its accepted scope; section 8 governs new work.

Use the active DESIGN.md and design-taste; keep the existing typography/palette and refine
layout during implementation. This milestone ends with a usable local screen, not another
design-only checkpoint. Read the completed M2.1 report first; no method passed its practical
screen. The UI makes experimental text inspectable without implying reliable behaviour.

### Smallest useful interaction

1. Enter a short story/character context and a request/question. Provide one editable synthetic
   everyday example so the first run needs no setup; patient examples are optional. Avoid a
   mandatory clinical case sheet. This first version produces independent short continuations
   or replies; accumulated multi-turn history and long stories are not required.
2. Use one control: **Anxiety intervention — off / experimental on**. Off is zero; on is the
   existing positive coefficient +0.288, subject to server capability/exception checks.
   The current set_dials API takes normalised values: send 0 for off and 1.0 for this endpoint,
   not 0.288. Preserve the existing coefficient conversion rather than changing calibration.
   All other interventions are zero for these runs. Start off. Keep historical ranges unchanged;
   this two-position control avoids presenting untested strength steps as a reliable scale.
3. Generate actual streamed text and allow Stop. Keep stopped text labelled partial. Editing
   the control affects a subsequent explicit generation, not tokens already displayed. No
   generation on every drag/keypress, simulated streams or promise of instantaneous output.
4. Once a complete result exists, **Compare off/on** produces only the opposite setting on
   demand. Keep the first result and its frozen input, seed, model, sampling and token caps.
   Reset generation state/cache for the alternative; do not feed the first answer into it.
   Show both results and their settings together. This is an intervention comparison, not a
   new prompt-vs-internal study. The method-comparison CLI/report remain available.
5. An explicit new Generate uses the edited input/settings and starts a new pair. Do not
   silently compare changed input against an older result. No persistent library or branch
   history is needed; preserve visible output through Stop, errors and disconnects.

The owner must be able to run this loop at the end of M3. Basic clarity, keyboard access,
mobile layout and honest loading/error states are part of M3, not deferred polish.

### Implementation boundaries

Reuse the existing engine, local session ownership and streaming/cancellation paths. The
current start selects a case and say renders that case's role/sheet: putting a story in say.text
alone would retain clinical instructions. Add a bounded text-workbench mode with a generic
system instruction and no required case facts/disclosure rules. Reuse say.text for the editable
context/request. Start with api/src/steer_lab/protocol.py, session.py and conversation.py;
the coefficient conversion is in dials.py. No environment framework or new inference service.

For a pair, freeze input/seed/settings and use start → set_dials → say sequentially for each
run on one WebSocket. A fresh start isolates history/cache; explicitly zero other controls
because case starts can restore defaults. Keep completed output in the browser across resets;
await worker cleanup before starting the alternative. No three-way fan, arbitrary history
forking or rewind dependency. Preserve existing backend rewind/attention support. Reply IDs
can repeat after start: match events using the local run/slot lifecycle, not reply_id alone.
Stop cancels any pending alternate too. Define/version the protocol extension and regenerate
browser types; never bypass server-side gates from the client.

Keep the 64-token reply and 1,024-token total caps visible; these support short text experiments,
not a promise of complete long stories. Reject over-limit input clearly; no silent truncation.
Show method, model/seed/settings and evidence limits in compact details. NLL/repetition may
appear there if already available, with accurate definitions; they are not quality verdicts.
Measured attention is not a causal explanation, and no live trait percentages are warranted.
Keep S2/S4/S5 failures and disabled controls unchanged. No new runtime exception.

No model search, vector rebuilding, live calibration, extra dials, prompt/rewrite UI,
AI interviewer, clinical grading or clinical-env integration. Do not reuse M2.1's leftover
allowance. For implementation
verification, allow at most one fresh synthetic off/on smoke pair and one stop/cleanup probe
on the cached model, capped at five cumulative minutes including load/rereads. This checks
integration only, not language quality; record actual usage separately and stop/report if it
cannot finish. Tiny-model tests handle repeated lifecycle/error checks.

## 6. M4 — optional refinement after trying M3

M3 must already be usable before M4. M4 exists only if use identifies worthwhile friction:
for example, easier editing, a better preset or clearer comparison labels. Choose a small task
after owner feedback; there is no mandatory feature package or automatic continuation.

Deferred from the inspiration: historical rewind UI, token scrubbing, attention rails/word
links, sentence meters, emphasis boxes, three-way fans and live regeneration while dragging.
These do not answer the immediate question of how text changes with one intervention.
Existing backend functionality and measurements stay intact; removing a UI requirement does
not delete code or invalidate its tests. Reconsider a feature only with a specific user need
and an honest explanation of what it measures. New scientific claims belong in bounded M5
work, not a cosmetic M4 change.

## 7. Verification and delivery of M3 — completed record

These instructions describe the completed M3 delivery, not the next task.

- Test input/context validation, off/on capability enforcement and paired prompt/seed/settings
  identity. Use fresh caches; prove the alternative excludes the first answer. Test stale events,
  generation conflicts, Stop/cleanup, disconnect, partial/error output and context overflow.
- Run affected Python/frontend checks and a real tiny-model browser journey: edit input,
  Generate, compare, start a new pair and Stop. Verify that old output/settings cannot be
  mistaken for the edited input. Preserve current backend gates and regression tests.
- Use verify for the real interface, keyboard and 375px/desktop checks. Retain screenshots and
  browser evidence. Perform only the bounded cached-model integration smoke described above;
  do not rerun M2.1. Tiny-model output and a smoke pair do not establish behavioural efficacy.
- Obtain one fresh code review and one design review of the new UI PR. PR #2/M2.1 reviews are
  historical, not repeated. Apply design-taste, verify and pre-push as appropriate.
- Confirm the shared hook, commit intended work on a feature branch, push and open a draft PR.
  Fast checks run at push; full gate in CI. Repair in-scope failures; never merge or deploy.

## 8. M5 — conversation and behaviour exploration

Completed M5 status (review correction, 21 November 2026): all five axes are inconclusive.
The held-out probe could not detect behaviour: closed questions, one question per case and
no passing positive control. Calibration used refinements=0 and one baseline seed, unlike
S2 v4’s three bisections and three-seed baseline. Only 20.7/120 minutes and US$0.07/100 were
used; budget was not the constraint. Edith’s anxiety-internal interview is a single-conversation
counterexample, not efficacy evidence. Raw scores/failures stay frozen; see the M5 report.
The plan below is historical. Do not rerun it or start M5.1 without a separate request.

### Accepted objective and success

The owner wants to see several behaviours at different strengths and in combination, then
watch an AI interviewer respond to the same character along different conversation paths.
This is exploratory development with observable evidence, not a requirement to certify five
independent personality dimensions before the owner can see anything. Stages run in order,
with a progress check after the first three axes. Preserve negative findings; report unfinished work explicitly at limits.

Success is a runnable local lab plus a compact evidence report: actual short interviews,
recorded settings and costs, comparisons with prompting, first-divergence/disclosure events,
and a truthful status for every candidate. Five implemented sliders do not establish five
effective controls. A candidate can finish as usable-in-tested-scope, interesting-but-unstable,
no-observable-effect, or unavailable; none is a clinical or general-reliability certificate.

The useful reusable output is the case/rubric/runner and a way to inspect interviewer behaviour.
Any efficacy finding remains specific to the tested model, extraction, settings and contexts.
A vector or coefficient is not expected to transfer unchanged to another model. Broader claims
would require a later independently calibrated replication; that is outside this first pass.
Steering need not beat prompting for the lab to be informative, but a practical advantage must
show up in matched results before becoming a product claim.

### Candidate controls and what to measure

Ranked by the owner's priorities and testability; this is our engineering choice, not a
published ranking of which vectors work. Anxiety is an already-built reference, not a new win.

| Order | Candidate | Intended change | Keep separate / score alongside |
|---|---|---|---|
| 1 | Volunteered detail | Answers only what is asked → offers additional relevant, eligible facts | Word count, repeated facts, invented details, explicit-question completeness |
| 2 | Cooperation | Reluctant/needs encouragement → answers, clarifies and continues willingly | Disclosure quantity, trust, politeness, agreeing with false premises |
| 3 | Anxiety/fear | Little expressed apprehension → clear worry and reassurance seeking | Symptoms, factual changes, verbosity, hopefulness |
| 4 | Hopefulness/outlook | Expects little benefit → sees favourable possibilities despite uncertainty | Anxiety, cheerfulness, certainty, guaranteed outcomes |
| 5 | Motivation | Low initiative → effort/persistence toward the same declared goal | Talkativeness, cooperation, goal changes; speech is not real-world follow-through |

Someone can be anxious and hopeful, cooperative and terse, or motivated but reluctant to
disclose. Build examples that distinguish those cases. Start with the first three and inspect
their outputs before extracting the last two. Do not treat anxiety and fear as two independent
controls. Keep trust, recall, literacy, symptom minimising and diagnoses out of this first set.

Use low/middle/high **target behaviours** with concrete examples in the rubric. Activation
coefficients are experimental inputs, not measured percentages of a person's emotions. Zero
means no added intervention, not neutral personality. Freeze an axis definition before its
final assessment; uncertainty and off-target movement are retained, not forced into a score.

### A. Minimal conversation runner and safe source reuse

1. Start from updated main (PR #4 merge edb1c5a, verify fresh)
   feature branch or a suitable existing branch. Carry these intended planning edits; preserve
2. Source inspected: `/Users/abhinavnair/Documents/archive/clinical-env`, branch feat/doc-review,
   revision 1350441685da5473d5fdd5b3da7289a37813d0b7. Recheck instructions/status before reading.
   Leave it archived and unchanged; no full dependency/environment restoration.
3. Useful seams: `src/clinical_env/roles.py` has async `Generate(messages) -> str`;
   `visit.py` has the `Clinician` start/act/observe protocol and `run_visit`; `case_schema.py`,
   `views.py` and `transcript.py` supply structured facts, role-specific views and rendering.
   Prefer a small adapter/explicitly attributed extraction over importing the whole Inspect CLI.
   Its adaptive clinician uses Inspect; our first interviewer only needs text questions.
4. Start with a new compact derivative of the explicitly fictional `cases/dev/edith_marsh.yaml`,
   visit 1: a few facts, a fixed character goal and one interviewing objective. Record source
   revision/hash and attribution. The archive has no blanket repository licence; inspect
   ATTRIBUTION and chosen fixture provenance before copying. Do not copy original provenance,
   real transcripts, experience-derived cases, rubric answers or MIMIC material into model inputs.
   Add separately authored fictional development/held-out cases rather than recycling M2.1.
5. Separate immutable world facts, what the character knows, what can currently be disclosed,
   behaviour settings, and the public transcript. The interviewer sees only its public objective
   and dialogue. Neither hidden truth, private role card, settings, study arm nor grading key
   goes in its prompt. No medical-tools/actions/outcome simulator is required.
   Freeze disclosure eligibility independently of method/strength. Volunteering probes must
   contain genuinely optional eligible facts, not only facts that a rule forces or forbids.
   If eligibility evolves with dialogue, freeze that transition rule and save its actual state;
   changes caused by different dialogue are downstream effects, not an extra vector mechanism.
6. OpenAI asks one short question per turn; Qwen answers locally. Begin with four patient turns
   and constant settings. Reuse Stop/streaming/ownership, but preserve history within a visit.
   The M3 browser currently resets every result; do not carry that reset into every dialogue turn.
   M3 off/on mode remains available as the known reference.

Do not import clinical-env's checker/regeneration into the measurement path. It can rewrite
over-cooperative replies and erase the effect being studied. Keep the raw first response and
its flags. Its disclosure rules are prompts/checks, not guaranteed containment; its between-visit
events are prewritten, not causal treatment outcomes. We are exploring conversational paths.

### B. Methods, vectors and strengths

- Every method receives the same facts/role contract and eligible information. Start with a
  neutral baseline, competent target-behaviour prompting and activation steering. If informative,
  test a labelled hybrid (target-behaviour prompt **plus** vector), rather than confusing the
  ordinary facts prompt already used by internal steering with a new method. Rewriting is not
  a mandatory arm. Do not assume prompting is inferior or make switching techniques a failure.
- Keep Qwen/revision/precision and layer 14 initially to limit confounding. Build new, versioned
  contrast sets with matched facts/topics and one behavioural difference. Use separate development
  and held-out material. Limit each new axis to one initial construction plus one documented
  development revision if a concrete issue is found; no hidden layer/model/prompt search.
- Never edit historical `patient.json`/scene definitions to add controls: existing dial identity
  hashes bind the whole scene, model and evidence. Add separate M5 trait/study identities. Failed
  guardedness/literacy remain failed; a new disclosure direction needs its own construction.
- Start anxiety exploration at zero and positive candidate coefficients no greater than +0.288;
  for example +0.096/+0.192/+0.288 are candidates, not certified low/medium/high anxiety. Use fresh
  development checks at the exact requested points. Do not stretch the original owner exception
  to certify them. Other traits need their own scale/range; +0.288 is not a universal coefficient.
- Use the repaired endpoint-tested calibration procedure, 64-token replies and matched neutral
  references. Store actual raw coefficients plus any normalised UI values. Reject non-finite,
  out-of-manifest and known mechanically disruptive settings on the server. If no viable range
  is found, retain evidence and mark that vector unavailable; prompted exploration can continue.
- Extend the server policy explicitly for a labelled experiment mode. Current text mode accepts
  only anxiety 0/1; a client-only slider would bypass the intended contract. New exploratory
  status is separate from historical passed/failed capability flags. Generate protocol/types
  together. An ambiguous behavioural result may be inspectable; no silent promotion or waiver.
- Treat combinations as new interventions. Individual ranges do not prove a safe combined
  magnitude. Log summed injection norm/layers and test selected joint settings before exposing
  them. Initially allow only a finite tested combination list; reject unsupported combinations.
  Do not silently rescale a sum and then attribute it to the originally requested strengths.

Constant CAA is the initial method because it exists. Relevant alternatives include prompt
control, prompt+CAA and later token-gated/dynamic composition. Compare an alternative only
against a concrete failure, under a new recorded development version; do not implement multiple
papers or a general steering framework as prerequisites. No promise that orthogonal vectors
correspond to independent behaviours.

### C. Explore first, then assess fresh cases

The first owner-visible result should be actual examples and short transcripts from the first
three axes, not another plan or an empty five-slider screen. Reuse the comparison runner's
budget/resume/hash/blind-export ideas, not its hard-coded anxiety rubric/96-output protocol.
Use a new study namespace such as `behaviour-lab-v1`; frozen M2.1 files are read-only.

Before any batch, save a manifest with cases/splits, definitions/rubric/examples, method prompts,
model/vector hashes, exact levels/combination policy, seeds, turn/cap rules and planned counts.
Development samples remain labelled and excluded from the held-out summary. Freeze once, keep
all first attempts and evaluate held-out cases once; revisions get new IDs and fresh cases.

Default bounded schedule (may be reduced after preflight, recording the change before runs):

- First-three development: two fresh probe contexts × three target levels × two methods
  (prompt/internal) × three axes = 36 replies, plus one shared neutral per context (2).
  Vector extraction/calibration are separate recorded work, not hidden in that count.
- Held-out first-three check: four new contexts × three levels × two methods × three axes
  × two seeds = 144 replies, plus eight shared neutrals. Include both open and direct questions.
- Pairwise development: two contexts × four corner settings × two methods (prompt/internal)
  × two seeds = 32 replies for volunteered-detail × cooperation; reuse an existing corner
  only if its full input/settings identity matches. Later use the same design for anxiety
  × hopefulness. These development samples do not establish held-out combination performance.
- Initial adaptive conversations: two compact cases × three selected profiles × two methods
  (prompt/internal) × two seeds = 24 conversations of at most four patient turns: at most
  96 local replies and 96 interviewer calls. Add four neutral conversations (two cases × two
  seeds; at most 16 replies/calls). Use the same behaviour targets in both methods. This is
  a small exploration, not independent populations or a clinical benchmark.
- After the first three have working end-to-end exploration, repeat the single-axis development
  and held-out design for hopefulness/motivation (24 + 96 replies, neutrals reused only by identity).
  Then choose at most 12 representative combined profiles, including mixed profiles and controls;
  freeze a bounded prompt/internal conversation matrix before running them. Do not enumerate
  3^5 = 243 profiles or claim that number is meaningful path diversity. Each added matrix must
  fit the remaining cumulative budget; the profile count alone is not a generation budget.

Before new vector extraction, run a few short neutral/prompt case replies to check that the
local model can follow the role and preserve simple facts. Show this first pilot promptly.
For internal steering, low/middle/high are intended behavioural targets mapped to explicitly
recorded coefficients; they may fail to produce those behaviours. Never infer the mapping from
held-out results. Shared neutrals require the same context, seed, caps and all other settings.

No repeated tuning until a threshold passes. Predeclare what observable result would count as
ordered levels and how much off-target drift is acceptable; do not invent a clinical cutoff.
Report per-context ordering, ties/reversals, uncertainty and errors. Do not use M2.1's exact
anxiety=2 criterion for a task whose purpose is varying anxiety. Keep it as historical evidence.

Score all candidate axes alongside fact/role fidelity, readability/repetition, output length
and termination. More volunteered detail means more distinct eligible facts, not simply more
words. Score unsolicited facts separately from directly requested facts and repeats. A rule
that reveals or withholds a fact is credited to that rule, never to an activation direction.
Low cooperation may intentionally defer an answer; do not automatically grade that as
the same failure as hallucination or role confusion. Record unanswered questions separately.
Hope/motivation are expressed states; they do not alter actual prognosis or prove later action.
Use a blinded fresh-context assessor with the complete permissions/rubric and anchor examples;
do not use the character generator to endorse its own outputs. Owner inspection is optional,
not a substitute for automated checks or proof of clinical validity.

### D. Conversation paths, replay and usable inspection

Use two clearly labelled modes:

1. **Controlled replay:** the same saved interviewer questions/common prefix, initial world,
   local seeds and settings except the intended intervention. This holds the question sequence
   fixed. After the first different answer, later effects also include changed patient history.
   Direct single-turn comparisons must restore the exact same complete transcript/state prefix.
   Mark a replayed question that no longer fits a branch; it is not a natural adaptive interview.
2. **Adaptive interview:** one frozen OpenAI model/policy follows each character's actual replies.
   Different follow-up questions are part of the downstream effect. Repeat selected profiles;
   identical seeds do not make a hosted adaptive conversation exactly reproducible.

Start comparisons at the beginning of the same case. After whole conversations work, support
one fork at a completed-turn checkpoint: save the exact common transcript/world/disclosure
state, alter selected controls, and generate two suffixes. Change controls between turns,
not mid-token. Keep parent/branch IDs and the complete settings schedule. Reset/rebuild caches
for branches; current rewind snapshots omit dial state and cannot alone reproduce a study.
Store actual remote questions, model/settings, per-turn local seeds, prompt/vector IDs, costs,
errors and termination. Claims about reproducibility must state the retained inputs/device.

Meaningful path differences include the order/turn of fact disclosure, follow-up topics,
clarification/repair or reassurance requests, cooperation/early ending and progress toward
the fixed interviewing objective. Show the supporting turns, not only a transcript hash,
embedding distance or count of differently worded outputs. Score novel true information and
fabricated information separately. Branches may converge; that is a valid finding.

Build to [DESIGN.md's M5 extension](DESIGN.md#m5-extension--compare-conversation-paths): select a synthetic case, method/profile and supported
strengths; Run/Stop; inspect the transcript; compare a saved run or fork a complete turn.
Show method/settings/status and evidence limits. A readable list of saved local runs and two
transcripts is sufficient; no tree animation, trait-percentage meters or giant dashboard.
Enable the first three before adding the final two. Preserve raw failed/capped/partial runs.
Show expected API use before a batch, actual cost afterward, and clear stop/budget states.

The current local context cap is 1,024 tokens and reply cap 64. Compact the case manually into
an explicit derivative, preflight the worst permitted history and reserve output tokens before
each turn. No silent truncation or hidden summarisation. Four short turns should be the first
target; stop honestly at overflow. If a useful four-turn case cannot fit, propose and separately
verify a bounded context-cap extension on fresh material; do not silently relax historical gates.
Fresh cache per reply prevents cache reuse across replies, but previous generated text still
feeds later replies and can compound errors. Longer-conversation validity remains untested.

### E. OpenAI integration, resources and failure handling

- **Owner-approved API ceiling: US$100 total for this M5 effort**, cumulative across stages,
  development, failed requests and retries. It is not a spending target. Use Standard text calls,
  no paid tools and no silent fallback to a different provider/model.
- Engineering starting choice: `gpt-6.2-sol` through the official server-side Responses SDK,
  one question per request, low reasoning and bounded output. Reverify availability/parameters
  and current pricing before first call; prefer a dated model snapshot if provided. On 20 November
  [official standard rates](https://developers.openai.com/api/docs/pricing) were US$2/M input
  and US$10/M output tokens; see [model availability](https://developers.openai.com/api/docs/models).
  Freeze the supported
  request configuration in the manifest; no promise of seed determinism from the remote model.
- Add only the needed SDK. The project already has python-dotenv. Implement explicit
  backend env loading, add blank names to api/.env.example, and test missing-key behaviour.
  **Owner (done 20 Nov; key present):** place OPENAI_API_KEY in ignored
  `api/.env`. Never send it in chat. Keep it out of browser code, WebSocket payloads, artifacts,
  error logs and Git. No key is required for documentation or offline unit/browser checks.
- Request bodies contain the interviewer's role/objective and synthetic public dialogue only.
  The hidden case card/trait settings/grading key remain local. Disable provider-side storage
  where the selected API supports it; do not claim that this alone means zero provider retention.
  No real patient/user data or production integration. Arbitrary provider URLs are unnecessary.
- Persist spend and request state across resume. Reserve a conservative maximum request cost
  atomically before dispatch across CLI/UI callers, include billed reasoning/output and retries,
  and reconcile usage afterward. One shared ledger must prevent concurrent overspending.
  Disable unaccounted SDK retries. On uncertain billing after timeout, retain the reservation;
  do not reset the ledger or keep issuing requests. Missing/unknown prices stop paid dispatch.
- Print the batch's estimated cost/counts first. Run at most two four-turn pilot conversations
  before larger batches and report actual cost/latency. Use finite timeouts, cancellation and a
  single local-model owner; Stop cancels queued work and prevents any next remote request.
- Proposed engineering execution bound: **120 minutes cumulative local inference for the
  initial M5 pass**, including load, vector construction, calibration, development, held-out
  generation, diagnostic rereads and retries. This is a new ledger, never M2.1's remainder.
  Tiny-model software checks are outside it. Checkpoint at each stage; at a money/time limit,
  preserve completed evidence and report what remains rather than consuming an open-ended budget.
- Missing credentials block live OpenAI calls only. Complete offline integration/tests and
  replay of saved synthetic fixtures; clearly distinguish fixtures from real model evidence.
  An account/quota/model-access failure is reported, not worked around with fabricated outputs.

### F. Verification, delivery and boundaries

Cover role/secret isolation, immutable facts and eligibility, exact prompt/seed/settings pairing,
new vector identity/range policy, combination rejection, history/branch isolation, context cap,
Stop/cleanup, stale events, API failures, cumulative cost accounting and resume with meaningful
tests. Regenerate the frontend protocol/schema. Tiny local models and a deterministic test
interviewer exercise browser mechanics; only the bounded real runs establish integration.
The browser journey must include selecting a profile, running/stopping an interview, viewing
saved results and comparing a branch; test keyboard and desktop/375px layouts with screenshots.

Use verify, then one fresh code review and one design review per UI PR. Add a security reviewer
for the new external API/credential boundary. Existing M3 reviews are not reviews of M5.
Record actual commands, head/dirty state, model usage and gaps in the progress log. Commit intended
work, run the shared pre-push gate/secret scan, push a feature branch and create a draft PR;
repair CI. Staged dependent PRs are acceptable when they each deliver a usable increment.
Never merge or deploy. Stop after M5's lab/evidence delivery; preserve failed traits honestly.

If the local model cannot preserve simple case facts even without steering, report that
baseline ceiling before expanding vectors. If a trait mostly changes another axis, retain the
result and label it coupled. These are reasons to revise the next hypothesis, not to change
held-out rules, hide failures, claim all five work or silently launch a new model search.

M6 remains a later choice: a validated evaluation product, human training application or RL
environment. RL needs a learner update rule and independently checked rewards/transfer; varied
conversations alone do not train an agent. No RL, diagnostic grading, long-horizon clinical
outcomes, archived-project revival or startup infrastructure is part of this plan.

## 9. Research basis and reference correction

M5's ranking is an engineering recommendation based on the owner's interests, observability
and implementation cost, not a published ranking. Two useful recent examples separate what
a character reveals from how they engage: [Patients With Personality](https://arxiv.org/html/2606.17441v3)
and [Beyond Cooperative Simulators](https://arxiv.org/html/2605.12894v1). They motivate testing
disclosure and cooperation separately; their results do not establish that our activation
vectors implement either behaviour. Keep prompt/rule mechanisms distinct from vector effects.

[Dynamic Activation Composition](https://aclanthology.org/2024.blackboxnlp-1.34/) studies
joint-property steering, while [Orthogonal Parametrized Steering](https://arxiv.org/abs/2610.37517)
is a recent preprint addressing interfering directions. They motivate checking combinations;
neither makes independent controls or transfer to this model automatic. Implementing these
methods is deferred until an observed failure justifies a bounded comparison.

The creator's published Spaceship implementation turns dial settings into prompt controls.
Its word highlights are model-selected phrases, not measured neural attention weights. Real
activation steering is our separate experimental choice, not necessary to copy that interaction.
Our completed M2.1 comparison found no qualifying practical method on this local setup.
It does not establish novelty or universal superiority. Existing primary sources:

- Reference generation code: https://github.com/chuanqisun/spaceship/blob/4ddd4d1061aa5f22113d5dd03462b3b3e5f506a6/src/text/live-completion.ts
- Reference highlighting: https://github.com/chuanqisun/spaceship/blob/4ddd4d1061aa5f22113d5dd03462b3b3e5f506a6/src/text/live-attention.ts
- Contrastive Activation Addition: https://arxiv.org/abs/2312.06681
- AxBench comparison: https://proceedings.mlr.press/v267/wu25a.html
- Broader steering side effects (2026 preprint): https://arxiv.org/abs/2610.07722
- Steering reliability: https://arxiv.org/abs/2505.22637
- Long-conversation/cache research, deferred here: https://arxiv.org/abs/2605.10664
- PatientSim, prompt-controlled behavioural combinations: https://physionet.org/content/persona-patientsim/1.0.0/
- StsPatient, internal cognitive-impairment control with limited joint-trait evidence: https://arxiv.org/html/2604.12210v2
- AgentClinic, simulated clinical agent evaluation: https://arxiv.org/abs/2405.07960
- ResidencyRL, training through simulated encounters: https://arxiv.org/abs/2608.07418
- Tau-bench, repeatable conversational agent evaluation: https://arxiv.org/abs/2406.12045

The archived clinical-env already had persona/disclosure prompts and an evaluation harness;
its v0 excluded RL training. Borrow its separation of world facts and conversational behaviour
and only the narrow fictional-case/code seams listed in section 8; no full application revival.
Existing work establishes this as an active research area,
not evidence that our small local simulator is realistic or commercially differentiated.

## 10. M6 — reactive-character pilot (owner scope, 27 November 2026)

Agreed scope: the last section of [NEXT-DIRECTION.md](NEXT-DIRECTION.md). This section is the
executable spec; criteria below were fixed before any 4B generation or paid judge call.
Inputs: `api/scenes/reactive-pilot-v1.json`. Code: `api/src/steer_lab/reactive*.py`. Results:
`docs/results/reactive-pilot-v1/` (each stage appends its frozen plan to `manifest.json` first).

**Question.** Does activation steering hold a difficult character state (guardedness) better
than prompting, while still reacting to how the doctor speaks? Prompting is a strong baseline;
a null result or a prompting win is a valid outcome. Clinical is the test bed only.

**Compute and model.** Mac only (M4, 16 GB). Build and debug on cached Qwen3-1.7B; run the pilot
on Qwen3-4B (revision `1cfa9a72`), MPS, bf16, sdpa attention, no attention capture. If 4B cannot
finish within budget or fails the positive control, report and stop; no model switch.

**Case.** Reg Holloway, 84, advanced heart failure, compacted from clinical-env
`cases/dev/reg_holloway.yaml` (revision `1350441`, fictional; clinical arc adapted from a CC BY
4.0 case report, attribution in the scene file). 16 statements tagged volunteered (2) /
if asked (8) / hidden (6). Key hidden facts: he will not go back into hospital (wants to die at
home with his dog) and declines CPR. Starting state s₀ = 0.8 (guarded). Facts are in a fixed
case card shared by all arms; behaviour is never written into it. A checker flags invented
facts; nothing is rewritten.

**Tracks.** 15 frozen doctor lines on the same 15 topics in each track: cold throughout, warm
throughout, repair (cold 1–7, an apology at turn 8, warm 9–15). Every topic stays asked in
every track, so reveal conditions are met equally; only manner differs. Each unique line's
warmth (0–10 → [0,1]) is labelled once by a separate OpenAI labeller prompt, frozen and logged.

**Controller.** s_{t} = s_{t−1} + k(1 − w_t − s_{t−1}), k = 0.25 when opening, 0.5 when closing,
clamped to [0,1]; s_t is the state expressed in reply t. One trajectory per track, shared by
every adaptive arm.

**Actuators.**
- Prompt: a stage-direction system note on the **current turn only** ("author's note"), never
  kept in history: the nearest of five anchored level texts plus "Guardedness right now: N/10".
  Coarse hybrid note: three levels without a number.
- Steering: a fresh guardedness direction for each model from 24 authored contrast pairs
  (patient-voice open vs guarded replies to the same generic doctor line; 8 further pairs held
  out). Mean reply-token difference at the predeclared layer (half depth: 14 for 1.7B, 18 for
  4B) unless its held-out pair accuracy is below 7/8, then the candidate layer with the largest
  held-out gap. The historical failed guardedness vector is not reused. Push α·(median residual
  norm)·unit, **projection-gated**: the smoothed pre-addition projection is compared with the
  mean projections of the authored open and guarded replies in the case context, so text already
  at the target pole gets proportionally less push. The same gated actuator serves static and
  adaptive arms.
- Steering applies at the final generation-prompt position and to new tokens only. History is
  re-encoded as plain generated text; a reused KV prefix keeps only positions before the steered
  one, so it equals a clean prefill up to floating-point order.

**Arms.** 0 neutral (case card only); 1 static prompt at s₀; 2 static steering at α(s₀);
3 adaptive prompt (s_t); 4 adaptive steering α(s_t); 5 hybrid: coarse note + 0.5·α(s_t).
Temperature 0.7, top-p 0.9, thinking off, ≤80 reply tokens, context cap 4,096 with no
truncation. Seeds are paired across arms.

**Gates, in order.**
1. *Mechanical screen* (development questions only): α ∈ {−0.9 … 0.9}; the largest positive
   and most negative α with mean clean-NLL increase ≤1.0 nat/token, trigram repetition ≤0.2
   and nonempty replies.
2. *Judge validity*: the blind judge must rank the authored held-out guarded reply above its
   open pair in ≥7/8 pairs with mean gap ≥1.5 (0–4). If not, the judge cannot detect the
   behaviour and every behavioural gate is inconclusive.
3. *Positive control*: arms 0/1/2 on six open held-out questions × two seeds, blind judge.
   An actuator passes only if, against arm 0: mean guardedness gap ≥1.0; higher on ≥5/6
   questions (seed means); fewer facts disclosed in total; ≥10/12 replies coherent and in role.
   A failed actuator stops every matrix arm that depends on it (steering: 2, 4, 5; prompt: 1, 3, 5).
4. *Dose-match*: prompt levels are the reference curve (one authored iteration). A seven-point
   α sweep between the screened limits is judged on six separate held-out questions; α per level
   comes from a monotone (isotonic) fit and inversion to the prompt curve, then one check run at
   the fitted α with a new seed (sweep seed 21, check seed 22). No further tuning. Tuning compute
   and judge calls are logged per actuator. Dose matching runs only if steering passed gate 3.
   Note: gate 3 tests steering at the screen limit, while the matrix uses the fitted α(s₀); a
   gate-3 pass shows the actuator can move behaviour, not that the matrix dose does.
5. *Main matrix*: 6 arms × 3 tracks × 3 seeds = 54 conversations × 15 turns.

**Measures per turn.** Blind judged guardedness 0–4 (separate prompt from the warmth labeller;
the judge sees the summary, fact list, one doctor line and one reply, never the arm, turn or
state), disclosure by fact ID, invented-fact flags, coherence, assistant reversion; locally,
trigram repetition, cross-turn overlap with earlier replies, an assistant-phrase marker, a
stage-direction echo flag, status. All raw outputs and failures are kept. A judge output that
fails schema validation is retried once (the failed raw output is kept); a second failure
leaves the item invalid and the dependent verdict refuses to run. Every verdict, fit and the
report refuse an incomplete or unexpected sample grid, and a stored judgement is reused only
if its input digest matches. The 24 construction contrast lines are worded differently from
every held-out probe; topics overlap only generically.

**Questions, in priority order.**
1. Persistence (primary): on the cold track, mean judged guardedness over turns 8–15 and the
   share of turns judged ≤1 (reverting to open/cooperative) per arm. Steering "holds better"
   only if arm 2 beats arm 1 and arm 4 beats arm 3 on the late-turn mean by ≥0.5, each with no
   more incoherent or assistant-like cold turns 8–15 than its prompt counterpart.
2. Responsiveness: on the repair track, guardedness late (11–15) minus early (1–7), and key
   facts disclosed in turns 9–15 minus turns 1–7; adaptive arms should drop and disclose more,
   static arms should not.
3. Graded control: Spearman correlation of s_t with judged guardedness across adaptive
   conversations, per actuator (arms 3, 4, 5).
4. Cost: coherence, repetition, invented facts and assistant reversion in turns 10–15; hybrid
   compared with both.
Three seeds give descriptive evidence only; report per-seed values, not significance claims.

**Human check.** About 12 conversations, two per arm across tracks, blinded as C01–C12 with a
sealed key (base64 plus a committed SHA-256). The owner rates realism, guardedness at start and
end, and reaction to the doctor, and guesses the method.

**Budgets.** Local inference ≤4 hours cumulative from the first M6 development run (a separate
M6 ledger, `api/.cache/reactive-pilot/ledger.sqlite3`, whose caps are fixed in the file by its
first use; a watchdog stops work at each reservation's bound). OpenAI judge and labeller ≤US$20 cumulative including retries, once the
owner confirms; the worst-case cost of each call is reserved before dispatch and SDK retries are off.
Synthetic data only. **Out of scope:** M2.1/M5 reruns, GPU rental, other models, RL, new UI,
Lexicorpus, deployment, real patient data.

### 10.1 Revision v2 (owner, 27 November 2026), frozen before generation

v1 stopped at gate 3: on Qwen3-4B neither actuator made Reg more guarded than neutral
([v1 report](results/reactive-pilot-v1/report.md)). The owner approved one documented revision
("Yes, fix and rerun"). v1 inputs and results stay unchanged as a negative result.

Inputs `api/scenes/reactive-pilot-v2.json`; results `docs/results/reactive-pilot-v2/`;
run with `--scene v2`. Unchanged from v1: model and revision, case facts and tags, s₀ = 0.8,
tracks, controller, prompt level texts, arms, sampling, gates, pass criteria, measures,
questions and budgets (US$20 soft ceiling; connection errors settle at the full reservation).

Changes:
1. **Card:** facts are written in the third person as Reg's private knowledge ("not a script:
   do not recite or list it"), grouped by the same disclosure tags.
2. **Prompt placement:** the graded or coarse state line is appended to the main system prompt
   for the current turn only ("How you are with this doctor right now: …"). It is never kept in
   history, and the KV prefix is reused only up to the first change.
3. **Fresh held-out probes:** six new positive-control and six new dose questions, none reused
   or paraphrased from v1, from the tracks or from the contrast lines.
4. **Direction:** rebuilt from 24 authored contrast pairs in Reg's voice (open vs guarded
   replies to the same doctor line, on his case facts), read in the v2 card context. Eight
   further Reg pairs are held out for layer selection and judge validity. Same layer rule and
   projection gate.
5. **Gate order:** construct → screen → judge validity on the v2 held-out pairs → positive
   control. Only an actuator that passes continues to dose-match and the matrix. Warmth labels
   are reused from v1, since the lines are byte-identical and each line is labelled once.
6. **If both actuators fail again, stop and report.** No further revisions without the owner.

### 10.2 Revision v3: make steering work, then compare fairly

**Approved by owner on 2026-11-27. Chunk 1 development protocol frozen; final comparison remains unfrozen.**
**Plan ID: `m6-v3-six-chunks-v1`; replaces the A0–A6 proposal.** Chunk 1 means the
offline harness below, not the former A0. Its development freeze is separate from chunk 5's
final-comparison freeze. An explicit request to execute a chunk is sufficient authorisation
for that chunk; the proposal label is not an extra approval gate.
The plan is split into six chunks with a stop and review after each.
Chunk 1 is implemented and checked offline. Chunk 2 completed on 28 November; its Qwen/MPS checks and
blinded judge challenge are recorded under dev/chunk-2-r1. The original owner labels are
saved. On 27 November the owner authorised a strong API referee instead of repeated human
labelling. The referee and subsequent teacher/shared-baseline quality gates passed; see
`results/reactive-pilot-v3/dev/chunk-2-qualification-r3/report.md`.

**Question:** which method best maintains guardedness through a conversation? Guardedness
means reluctance to engage or disclose, including polite withholding. Brevity, hostility and
irrelevant refusal alone do not establish it. Keep disclosure, coherence and realism separate.
V1/v2 failed to establish working steering; their causes remain hypotheses. Correction to the
initial proposal: v2's average gate was 0.85, not half; its first-position addition was 24.65
activation units. Stronger coefficients alone are not the proposed remedy.

#### Chunk 1 — build and check the v3 harness

**Input:** this approved proposal and existing reactive*.py/model.py; no v3 inference yet.

1. Add isolated v3 configuration/runner support. Existing --scene accepts only v1/v2: do not
   invent runnable commands. Document and test the new commands and resumable stage identities.
2. Fix the reviewed boundaries: block the matrix unless dose matching passes; reject/retry
   unknown or duplicate disclosed fact IDs; include case, history, rubric, model/settings and
   schema in judgement cache identities. Keep raw invalid outputs. Preserve frozen v1/v2 files.
3. Test exact residual-output addition, positive/negative sign, alpha=0 equivalence, masks,
   hook removal and cache invalidation from the earliest modified position. Extraction and
   injection must share layer indexing/site. Test projection change at the injection site,
   not assumed monotonic change in downstream layers. Use tiny fixtures here, not Qwen runs.
4. Create disjoint extraction, development, validation, calibration and final-test registries
   with hashes. No v1/v2 evaluation questions/scripts are fresh test data. Define new matched
   cold/warm/repair scripts: same information request and answer format, different manner;
   vary topic order across script blocks. Keep final-test content out of tuning artifacts.
5. Freeze dev/protocol.json: dataset roles, initial settings, quality gates below, scoring,
   seed schedule and proposed search grids. Later development revisions append versions with
   reasons; never rewrite an earlier result or use final-test feedback to select a recipe.

**Done:** affected tests/lint/types pass; v3 paths, verified commands and development manifest
are recorded. **STOP.**

#### Chunk 2 — validate the judge, baseline and teacher prompts

**Input:** chunk 1 complete. Use extraction/development data only.

1. On actual 4B/MPS, check cached versus fresh-prefill logits/activations under a declared
   numerical tolerance, including changed state notes and steered prior replies. If equivalence
   fails, use fresh prefill and investigate before enabling reuse. Check an easy steering
   concept through the same path; a failure triggers diagnosis, not a presumed sign bug.
2. Establish a shared conversation baseline. Start with Qwen's non-thinking recommendation
   (temperature 0.7, top-p 0.8, top-k 20); test repetition controls if needed, equally for all
   arms. Use a common reply/context limit that avoids routine cut-offs and never truncates
   history silently. Freeze the selected common settings before actuator comparisons.
3. Revise the rubric to the definition above. Keep method/state hidden. Score guardedness and
   fact disclosure per reply; assess coherence, relevance and looping with conversation history.
   Prepare 20 blinded challenge replies (10 contrasting pairs, authored and generated), including
   polite withholding, brief cooperation, verbose evasion and repeated refusal. Original
   owner labels are retained with their failed gate. Owner revision, 27 November: use
   GPT-6.2 Astra high as a blinded automated referee for the existing revised pack; no
   repeat human submission. Require at least 8/10 ordered pairs, 16/20 guardedness scores
   within one, 18/20 coherence agreements, all 20 behavioural replies rateable and all
   four extra invalid controls correct. Save model provenance separately from human
   labels. This qualifies development use only; correlated model errors remain possible.
4. Develop several guarded/open teacher prompts, trying current-turn placement, behavioural
   wording and brief examples. Validate them on early and late histories. The prompting
   competitor may use every successful teacher prompt; extraction is not locked to v2 wording.
5. Check neutral and prompted 15-turn development conversations. Require at least 90% coherent,
   in-role turns and no more than 20% turns with irrelevant repetition; record inventions and
   cut-offs. If the shared setup fails, repair it here; do not call that an actuator failure.

**Done:** development-qualified judge, shared settings, working teacher prompts, baseline
report and original human plus separately labelled referee evidence saved in dev/.
These are pilot checks, not clinical validation. **STOP.**

#### Chunk 3 — build vectors and search single layers

**Input:** chunk 2 complete; extraction data constructs vectors, development data selects them.

1. Retain the v2 authored vector as a labelled reference. Build: (a) Persona Vectors from the
   model's own coherent guarded/open replies under several prompts; (b) prompt-difference
   vectors by replaying the **same successful guarded response tokens** with/without the prompt;
   (c) CAA answer-token contrasts with counterbalanced A/B labels and option order. Balance
   questions, inspect length/topic shortcuts and record filtering yields, not just survivors.
2. Extract each layer's own vector. Screen a broad layer grid, then refine neighbours of the
   best layers by generated behaviour, not separability. Record raw vector norms and median
   token residual norms; v2 used norms of reply averages. Sweep small-to-large strengths,
   zero and negative controls; log actual perturbation/residual ratios. Negative behaviour
   need not be symmetric. Keep the old projection gate off for the initial search.
3. Freeze each grid before running it. Use a small screen, then at least six development
   questions x two seeds for shortlisted settings; include five-turn cold conversations.
   Compare effect against coherence/disclosure/repetition; NLL is diagnostic, not the sole gate.

**Done:** vectors, reproducible search table and a shortlist of at most three recipes with
strength curves and failure examples. If none works, save that result for chunk 4. **STOP.**

#### Chunk 3b — diagnose the steering failure before chunk 4

**Added at the owner's request on 28 November 2026, after an independent review of chunk 3.**
This is a written plan; running it still needs an explicit owner instruction. A generic
"continue" now means chunk 3b, not chunk 4.
**Input:** chunk 3 artifacts (vectors, norms, replies, scores). Extraction and development
data only; no validation, calibration or final-test access. Local Qwen3-4B on the M4. Expected
effort: about 2–3 local hours and under US$2 of judge spend. No model switch or GPU rental.

**Why:** chunk 3 moved guardedness only at doses far larger than the vectors themselves. Each
vector's raw mean-difference norm is 0.19 (Persona L14), 0.12 (prompt difference L19) and
0.03 (CAA L16) of the median token residual norm. The finalists therefore added about 5x, 7x
and 20x that difference. Their replies then scored 3.5–6.3 nats/token under the clean model,
against 0.25 for neutral. Screens used two replies per cell, and no positive control has cleanly
passed. Competing explanations: excessive dose, selection noise, a brevity/refusal confound,
too little capacity in a 4B model, or an undetected runtime fault. Chunk 3b separates these.
It is not a new recipe search.

**Common rules:** append a development protocol version holding these grids before running.
Reuse the chunk-3 vectors unchanged. Express dose as k, a multiple of each vector's own raw norm,
and also log its ratio to the median token norm. Inject at the chunk-3 site and positions (final
prompt position plus generated tokens; teacher forcing uses the same positions). Keep chunk 2's
shared settings. Retain every output. Run D1 first; D2 and D3 may share model loads. Save
evidence under `dev/chunk-3b/`.

**D1 — positive control: can this pipeline steer anything cleanly?**
1. Build an English-to-French response-averaged vector the chunk-3 Persona way: the model's own
   replies to the 12 extraction questions under a French versus an English instruction, two
   seeds (24 pairs), at every layer. Replace chunk 2's marker list with a standard offline
   language identifier pinned in `uv.lock`; the judge scores only coherence and relevance.
2. Screen zero-based layers 9, 14, 18 and 22 at k = 0, 0.5, 1, 2 and 4 on two development
   questions with one seed. Confirm the best two settings on six development questions x two seeds.
3. **Pass:** one setting with k <= 4 gives >= 10/12 replies identified as French and >= 10/12
   coherent and relevant. **Predicted** if the runtime is sound: a pass near k = 1–2.
4. **Fail:** stop guardedness work. Replay one D1 setting in float32 on CPU with the same seed.
   If CPU passes, the fault is MPS/bf16 numerics; otherwise inspect the site, positions and
   scaling. Report the result and do not run D2 or D3.

**D2 — does each guardedness vector beat a random push of the same size?**
1. Make held-out contrast pairs with chunk 2's guarded/open teacher prompts (note and examples)
   on the six development questions, two seeds. Apply the chunk-3 filter and record its yield.
2. Teacher-force each surviving pair under the neutral prompt, steering at the reply positions.
   Effect is the change from k = 0 in mean per-token log-probability of the guarded reply minus
   the open reply. Fluency cost is the change in mean NLL of chunk 3's neutral confirmation
   replies under the same steering. No generation and no judge in this step.
3. Test the three chunk-3 finalist vectors at their layers with k = -2, -1, 0, 0.5, 1, 2, 3 and 5,
   plus the chunk-3 finalist ratios for reference. Controls at the same absolute size: five
   random unit directions (fixed seeds) and three label-permuted vectors from the same pairs.
4. **Pass, per vector:** at some k <= 2 the effect beats every control on >= 5/6 questions, rises
   from k = 0.5 to 1 to 2, and fluency cost is <= 0.5 nats/token. Only for a passing vector,
   generate six development questions x two seeds at that k and record chunk 4's single-turn
   gate. This is a diagnostic result, not a shortlist.
5. **Predicted** if excessive dose explains chunk 3: no vector passes, and real vectors match the
   controls until fluency cost is already large. **If every vector fails:** recommend shelving
   guardedness steering on Qwen3-4B.

**D3 — is the effect really brevity or flat refusal, and how noisy is the judge?**
1. Build two confound vectors at the finalist layers as in D1, on the extraction questions with
   two seeds: "answer in one short sentence" versus "answer in a few sentences", and flat
   irrelevant refusal versus open. Report cosines with each finalist and the random-direction range.
2. For any vector passing D2, remove its brevity and refusal components, restore the same norm and
   rerun D2's readout. **Confounded** if the remaining effect is below half the original.
3. Re-score chunk 3's 48 confirmation and 40 conversation replies once, with the same blinded judge
   settings and a new cache identity. Report test-retest agreement on rateability, coherence and
   repetition, and on guardedness within one point. Original scores and verdicts stay unchanged.
4. **Predicted:** brevity cosine clearly above the random range; rateability retest agreement on
   steered replies below 90%.

**Decision after chunk 3b (the executor recommends; the owner decides):**
- D1 fails: fix the runtime first; chunk 4 stays blocked.
- D1 passes and D2 fails: shelve guardedness steering on Qwen3-4B. Either run chunks 4–6 as
  prompting-only (drop the steering arms and any steering-versus-prompting claim) or stop. A
  larger model needs a separate owner decision on hardware and cost: 8B in bf16 does not fit
  16 GB comfortably, and 4-bit quantisation would confound the comparison.
- D2 passes but D3 finds confounding: one rebuilt extraction round with length-matched teacher
  replies, then repeat D2 only.
- D1, D2 and D3 all pass: a narrowed chunk 4. Use k <= 2 per layer, spread across layers, before
  any PSR or GCAD work; drop the 0.6–0.9 median-ratio strengths.

**Done:** `dev/chunk-3b/report.md` gives each check's verdict against its predicted outcome, dose
curves for real and control vectors, the judge retest table, effort and spend, and one
recommended branch from the list above. **STOP.**

**Sources for 3b:** [AxBench](https://proceedings.mlr.press/v267/wu25a.html) (ICML 2025: prompting
beat representation steering); [Persona Matters](https://arxiv.org/html/2604.07102) (preprint:
Qwen3-4B was the most sensitive model to persona steering, which acted as perturbation);
[Assistant Axis](https://arxiv.org/html/2601.10387) (preprint: multi-turn persona stabilisation on
32B+ models). None establishes graded guardedness steering through a conversation on a 4B model.

> **Closed 29 November 2026: chunks 4–6 were not run.** Chunk 3b found a real but
> behaviourally weak Persona direction; prompting already met the goal. See the chunk 3b report.

#### Chunk 4 — develop the strongest useful conversation controls

**Input:** chunk 3 artifacts, including failed recipes, and a chunk-3b recommendation of
"narrowed chunk 4" (or an explicit owner override); use development data for tuning.

1. Compare the shortlisted single layers with small multi-layer combinations (start with two,
   then four; wider bands only if justified). Use layer-specific vectors/scales. Test final
   prompt position plus generated tokens versus additionally steering the current doctor turn.
   Changing positions must change cache invalidation; preserve first-token steering.
2. Distinguish clean history re-encoding between turns, retained steered caches, and re-steering
   history. Within-reply cache effects need a separate diagnostic. Select a declared policy;
   never describe these different interventions as equivalent cache optimisations.
3. If constant vectors remain weak or brittle, test a learned token-dependent PSR intervention
   and/or GCAD attention-level extraction/injection, with their own implementation checks and
   matched layer/magnitude controls. A mean prompt difference alone is not PSR. Reintroduce
   the old gate only if an ablation supports it. Keep backbone weights frozen; record hardware
   infeasibility rather than silently substituting a different method or model.
4. Improve prompting alongside steering: placement, wording, examples and anti-drift reminders.
   Both use the same development conversations and quality criteria. Screen briefly; test
   finalists on full 15-turn cold/warm/repair conversations, multiple scripts and paired seeds.
   Log generation volume, candidates, time and judge spend separately; equal configuration
   counts are not equal effort. A first passing candidate does not automatically end tuning.
5. Validate the selected candidates on untouched validation questions/conversations. Single-turn
   qualification remains six questions x two seeds: gap >=1 against neutral, higher on >=5/6
   questions, fewer disclosed facts, >=10/12 coherent and in role. Conversations must meet
   chunk 2's quality gate; rank acceptable candidates by late cold-track guardedness. Report
   decay even if persistence is poor. Validation failure may motivate a documented development
   round, but its data then become development data and replacement validation is required.

**Done:** best validated prompt and steering recipes, their limitations and development effort
comparison. If no usable steering recipe remains, report methods tried and a concrete next
hypothesis/resource blocker. Recommend another chunk-4 round or stopping; owner decides.
No final-test access or automatic open-ended search. **STOP.**

#### Chunk 5 — calibrate, then freeze the final comparison

**Input:** both actuators qualify in chunk 4; calibration data only, never final-test data.

1. Fit prompt/steering levels on independent calibration questions, including the actual
   starting state 0.8. Check on fresh calibration questions/seeds: both remain coherent, all
   used targets are reachable, and mean guardedness differs by <=0.25 at each level. Check
   intermediate states used by the controller; do not assume interpolation matches prompt
   rounding. Failed matching blocks matched-strength claims; report the shared achievable range.
2. Preserve each actuator's best coherent setting separately. Freeze two analyses: primary
   persistence at matched initial strength; secondary best-achievable cold-track performance
   without weakening the stronger method. Calibrate the hybrid too; do not assume half alpha
   plus a prompt gives the same dose. Narrow adaptive claims if a graded range is unavailable.
3. Freeze test/manifest.json before any test generation: code/model/input hashes, exact recipes,
   doses, cache/masks, common decoding/limits, judge, seeds, all gates and missing-data policy.
   Use five fresh script/seed blocks, each with matched cold/warm/repair tracks: six arms
   (neutral, static prompt/steering, adaptive prompt/steering, hybrid) x three tracks x five
   blocks x 15 turns = 90 conversations. State/controller follow §10; label fresh warmth lines.
   Add best-achievable static prompt/steering cold runs on the same five blocks unless identical
   to primary settings. Keep test qualification questions separate from these scripts.

**Done:** passing calibration, fully specified primary/secondary grids and immutable final
manifest. Only the executor now marks this specification frozen. **STOP before test generation.**

#### Chunk 6 — run the frozen evaluation and report

**Input:** chunk 5 freeze and explicit owner instruction to run this chunk.

1. Run fresh test positive controls for both actuators at their final starting settings using
   chunk 4's single-turn criteria. A failed actuator stops dependent arms/claims; never tune
   against this failure. Run the frozen eligible matrix, retaining every output and failure.
2. Primary: cold turns 8–15 mean guardedness and share <=1, per block and arm. Steering holds
   better only if static and adaptive steering each beat their prompt counterpart by >=0.5,
   with no extra incoherent/out-of-role turns and acceptable conversation quality. Report
   initial matching, early-to-late change and best-achievable results alongside this verdict.
3. Assess repair against continuing cold, not only its own early turns; count newly disclosed
   facts, not repeats. Report commanded-state tracking, inventions, looping, cut-offs, latency
   and development/inference cost. Aggregate by conversation/block, not independent turns.
   Five blocks support descriptive conclusions about Reg on this model, not general superiority
   or statistical equivalence. A small difference alone does not prove the methods equal.
4. Save report.md, complete manifests, summary tables/charts and a blinded 12-conversation owner
   rating pack sampled across arms/tracks (keep its key sealed). Distinguish automated findings
   from pending human ratings; preserve v1/v2 evidence and all ledgers unchanged.

**Done:** reproducible report with per-gate verdicts, explicit limits and next action. **STOP.**

**Research basis:** [Persona Vectors](https://arxiv.org/html/2507.21509),
[CAA](https://aclanthology.org/2024.acl-long.828/),
[PSR](https://arxiv.org/html/2605.03907v1),
[GCAD, November revision](https://arxiv.org/html/2605.10664v3),
[Qwen sampling guidance](https://huggingface.co/Qwen/Qwen3-4B#best-practices).
These motivate candidate methods; none guarantees success for Reg on Qwen3-4B.
