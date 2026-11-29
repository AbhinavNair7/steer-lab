# Change one setting. Compare the text.

M3 is implemented and merged. Its specification below is retained for the existing screen.
The planned M5 extension at the end is the active design for the next implementation task,
approved in scope on 20 November 2026. M5 execution boundaries are in BRIEF.md section 8.
Keep the existing typography/palette; M4 remains optional usability work.

## Audience, job and proof

The owner wants to see how an internal intervention changes a model's words. Enter a short
story/character context and a request, generate text, then optionally compare steering off/on
from the same input. Proof is the actual output and its recorded settings, including failure.
M2.1 found no reliable practical controller; this is an experimental learning instrument.
Everyday or patient characters are possible, with no mandatory clinical workflow or AI partner.

## Design plan

- **Point of view:** quiet, readable and candid, for inspecting an experiment.
- **Focal point:** one input above two actual outputs. The second appears only on request;
  their labels make the intervention difference clear without charts or decorative scores.
- **Type:** Georgia for the short heading; platform sans-serif for text/controls; system mono
  for secondary settings. Keep the existing 32, 16 and 12px scale.
- **Tokens:** canvas #f0f2ed; surface #fafbf8; ink #202c28; muted #58655d; accent #145b47;
  line #c8d0c8. One light mode. Accent marks actions/focus, below 10% of the view. Body text
  contrast >=4.5:1; large text >=3:1. No new fonts, imagery or animation dependencies.
- **Layout:** a readable centred workspace, input and actions first, results beneath. At
  desktop width put paired outputs beside each other; at 375px stack in generation order.
  No side rail or permanent case-sheet panel. Keep output text legible, not compressed cards.
- **Order:** title/experimental label → editable input → anxiety control and Generate/Stop →
  generated text and optional alternative → compact settings/evidence disclosure.
- **References:** use Almanac's product-as-proof technique with specific synthetic text;
  use Mosaic's restraint and clear focal point. Leave their artwork, texture and marketing
  layout. The actual text is the visual content; no invented measurements or imagery.

## First-use journey

1. Load one short editable synthetic everyday example. Context and request can be separate
   labelled fields; explain which character should speak. Keep the main task editable and
   avoid compulsory patient-case selection. User-entered material is session-only.
2. Start with **Anxiety intervention: Off**. Offer **Experimental on**, which maps to the
   existing +0.288 coefficient only when the server permits it (normalised API value 1.0).
   All other interventions are zero.
   Label this as a model intervention, not measured anxiety or a guaranteed behaviour level.
3. Generate one real streamed reply. The control/input are frozen for that run. Show Stop
   while work is active; keep partial output when stopped and label its status plainly.
4. After a complete reply, offer **Compare off/on** to generate the opposite setting only.
   Freeze context/request, seed, model and sampling/caps from the first run. Display both
   settings and texts. Never include the first answer in the second run's context.
5. Editing creates a draft for the next explicit Generate. The existing result/pair retains
   its original input/settings label. A new Generate starts a new pair; never compare a new
   draft with an old reply by accident. Keep only the current pair; no history browser needed.

A toggle or two-position segmented input is sufficient. Intermediate or negative strengths
need separate evidence before becoming a graduated-control claim; no smooth slider required
for M3. Changing the control does not rewrite displayed words or trigger background inference.
This first screen generates independent short replies/continuations, not long stories or an
accumulated conversation. The 64-token output and 1,024-token total caps are visible.

## Comparison and lifecycle contract

- Pairing is on demand, sequential and limited to two runs. No automatic four-method suite,
  three-way fan, branch acceptance, rewind dependency or simultaneous model workers.
- Fresh generation/cache state for each run; shared input/seed/settings except the intervention.
  This controls a comparison but does not promise identical cross-device outputs.
- Use the generic text-workbench context, not hidden patient-case instructions. Reset the
  session for the alternative and retain the first output locally. Server reply IDs can reset;
  local run/slot identity must keep outputs and events separate.
- Label each result off/on, complete/stopped/error/capped as supported by actual termination
  data. Keep received text after an error or Stop. No simulated progress percentage.
- Stop cancels active work, releases hooks/ownership and keeps actions locked until cleanup
  is confirmed. Prevent conflicting generation. Associate events with the correct run and
  ignore stale events; later events cannot overwrite a new pair. Cancel any pending alternate
  as well as the current worker when Stop is used.
- Show loading, connection, empty, generation, stopped, error and disconnected states. A
  reconnect cannot silently discard text or pretend a lost server session still exists.
- Reject over-limit input with an actionable explanation; no silent truncation or summarising.
  Keep visible text when offering an explicit restart after an error or lost session.

## Evidence and deferred features

Show a concise experimental label near the control and link to the M2.1 evidence. In secondary
settings show model, seed, actual intervention, caps and failure/availability details. The
server is authoritative; no client-only enabling of a failed or unavailable capability.
The exact historical S2 exception remains unchanged. Guardedness/literacy and S4/S5 features
remain disabled. No practical-superiority, clinical-validity or independently calibrated
personality claim. Method comparisons stay accessible through the saved report and CLI.

Existing NLL/repetition may appear in details if convenient: NLL is model surprise, not truth
or a standalone pass/fail score. Extra statistics are not required to complete the main loop.
Attention rails, word links, sentence trait meters, emphasis boxes, token scrubbing, historical
rewind UI, extra traits, automatic regeneration and persistent libraries are deferred. Preserve
working backend functionality; only add an interface when later use establishes a need.
No AI interviewer, clinical scoring or clinical-env integration in this screen.

## Accessibility, critique and verification

Native labelled inputs/buttons, visible focus, 44px touch targets, and full keyboard access.
Use text for statuses, not colour alone. Announce lifecycle changes without announcing every
token. No reveal animations; reduced motion works naturally. Desktop and phone layouts must
remain readable with no horizontal overflow. Keep Stop reachable throughout generation.

Delete-test critique: remove avatars, dashboard boxes, score badges, decorative motion and
attention art. What remains is specific to the job: shared input and a real intervention pair.
Use real streamed text as the proof, with measured runtime state instead of visual theatre.

For M3 implementation, run the real tiny-model browser flow: edit → Generate → compare → new
pair → Stop. Cover error/disconnect/context-cap/stale-event handling with focused tests. Check
1440×900 and 375×812, keyboard access, no console errors and preserve screenshots/report.
Run only the bounded cached-model integration smoke in BRIEF.md, without rerunning M2.1.
Obtain one code review and one design review of the new UI PR. These checks passed in M3; see verification.md and retained screenshots.
Independent design review found silent long-paste truncation; the corrected field preserves
the entire draft, marks over-limit input invalid and blocks Generate with an explicit message.

### Implementation details

Connect engine is explicit so a tab does not claim the single local model until requested.
One textarea contains context, speaker and request. Errors retain output and offer reconnect;
input edits remain a draft. No animation is used: streamed text and lifecycle labels change
instantly, including with reduced motion. The layout uses rules and whitespace, not imagery.

## M5 extension — compare conversation paths

Implemented as `/lab`; M3 remains at `/`. Uses the existing Georgia/Arial typography and
canvas/surface/ink/muted/accent/line tokens; no new visual assets.
This extension follows the accepted scope in [BRIEF.md section 8](BRIEF.md#8-m5--conversation-and-behaviour-exploration).

### Story and design choices

- **Audience/job:** the owner chooses a fictional character, changes behaviours, and inspects
  how an AI interviewer responds. First use should produce a short readable interview.
- **Proof:** two actual transcripts with their shared starting point, settings and supporting
  turns for differences. The transcript is the main content, including unhelpful results.
- **Point of view:** a small experiment notebook, with the same quiet type, colour and spacing
  as M3. Use Almanac's product-as-proof and Mosaic's restraint, not their decorative artwork.
- **Focal choice:** anchor comparisons on the common prefix and first meaningful divergence;
  keep full turns accessible so a summary cannot conceal a mismatch or failure.
- **Layout:** case/mode/profile and Run/Stop above a transcript; a simple saved-run list; two
  full transcripts side by side for comparison, stacked in the same order on small screens.
  No animated tree, persona portraits, dashboard grids or new imagery/font dependencies.

### Smallest useful journey

1. Pick a clearly fictional compact case. Show a public objective; hidden character facts and
   scoring details are inspectable locally in a collapsed section, never sent to the interviewer.
2. Pick **Prompt** or **Internal steering**, then a supported profile. Keep **No added behaviour
   control** as a baseline. Show a labelled hybrid only if actually implemented/tested.
   Start with volunteered detail, cooperation and anxiety; reveal hopefulness/motivation later.
3. Select low/middle/high target behaviour only where the manifest allows it. Use labelled
   discrete choices first, with concrete behavioural examples. Show raw coefficients and
   evidence status in details. Zero is no added intervention, not zero human anxiety.
   An untested/disruptive combination stays unavailable with its reason; no arbitrary five-slider
   sum. A mechanically usable but behaviourally uncertain setting is labelled experimental.
4. **Run interview** shows expected turn/API use before it starts. Keep **Stop** reachable,
   stream actual local text, label who is speaking and show current work in plain language.
   No automatic generation from a control change. Record the settings actually used per turn.
5. Keep saved complete/partial/failed synthetic runs in a plain list. Show token-priced actual cost, turn
   count and termination. Changing controls edits the next run, never an existing transcript.
6. **Compare** two runs makes their common case/prefix and differing settings explicit. Clearly
   label **Same-question replay** versus **Adaptive interviewer**. For the latter, changed
   questions are part of the observed result; do not imply they held the question fixed.
7. Once whole interviews work, **Fork from this turn** selects a completed-turn checkpoint,
   changes the profile and generates a suffix. Retain parent/settings/history; no token scrubber.
   Incompatible runs can be inspected together but must not be labelled a controlled pair.

First-divergence notes should identify facts disclosed, questions pursued, requests for
clarification/reassurance or early endings with links to the actual turns. Different wording
alone does not warrant a new-path badge. Do not add trait meters, clinical scores or claims
that five independent controls work. Useful failure evidence belongs beside successful examples.

### States, accessibility and restraint

Include empty, missing-key, loading, waiting for interviewer, local generation, stopping,
complete, partial, capped, budget-exhausted, error and disconnected states. Retain received
text and expose a safe explicit resume/restart choice; never duplicate a paid call silently.
Show the current context/reply limits and remaining API budget near run details. No secret
input in the browser; missing-key guidance names api/.env without displaying a value.

Reuse M3's colour/typography tokens, native labelled controls, visible focus and 44px targets.
Status cannot depend on colour; announce lifecycle changes rather than every token. At 375px,
stack transcripts with repeated case/settings labels and avoid horizontally scrolling text.

| Element | Motion | Purpose / reduced motion |
|---|---|---|
| Streamed transcript | Immediate real text updates | Shows received text; unchanged with reduced motion |
| Run/state changes | Instant text/status updates | Communicates actual state without artificial progress |
| Compare/fork selection | Instant layout/focus change | Keeps the common prefix visible; no animated branch tree |

Delete-test: remove all decorative cards, avatars and scores. Case, supported controls,
transcripts, differences and cost/termination should still explain the experiment completely.
Verify the real tiny-model/test-interviewer journey, keyboard flow, desktop 1440×900 and phone
375×812 before delivery; retain screenshots and one independent design review per UI PR.
The tiny-model Chromium journey covers profile/run/stop/save/fork/compare, keyboard focus,
reduced motion and 375px overflow. Desktop and phone evidence is retained in
`results/behaviour-lab-v1/lab-{desktop,phone}.png`; independent design review follows.
Self-critique: no decorative cards/imagery/motion, existing type/palette retained. The first
comparison rendered a duplicate because both sides reused the same React key; distinct
side keys fixed it and the journey passed. Long transcripts stack with repeated labels.

PR #5 copy correction: label a differing saved `run.cost` as “Recorded token-priced cost”;
recomputed usage cost is shown above it. Only the shared ledger reports the conservative
budget charge. Keep the existing typography, layout and controls.


## M6 owner rating terminal

Scope: the chunk-2 human-label flow only; the existing web app is unchanged.

### Brief and story

The owner needs to rate 20 fictional replies without opening a document, remembering the
rubric or transcribing answers into chat. One guided pair at a time turns those labels into
the exact saved input the validation gate needs. Claim: **Rate replies; your answers save
automatically.** Proof is the real blind pair, progress count and saved confirmation.
The instrument is a reading-and-rating worksheet; no decorative metaphor is needed.

### Design plan

- Feel: a quiet research worksheet for a busy reader in their familiar terminal.
- One strong choice: the scoring guide stays beside each question and answers save immediately.
- Type/palette: inherit the owner's terminal monospace, font size and foreground/background.
  Use ordinary text, rules and whitespace; no ANSI colours, low-contrast text or theme override.
- Content: pair progress, original question, complete available history, replies A/B, five
  short prompts. Full history is displayed explicitly; no silent context abbreviation.
- Layout: one column wrapped to terminal width, capped at 90 characters. No side-by-side
  columns or fixed-width panels. Terminal scrollback remains available.
- Interactions: 0–4 score, y/n coherence and a/b/t comparison, each followed by Enter. `?`
  repeats the guide; `q` pauses safely. Resume starts at the first unanswered field. A final
  review allows replacing a pair before explicitly submitting the complete labels.
- Save state: working answers are atomic and tied to the frozen pack hash; submitting writes
  immutable owner-input JSON. The terminal never displays source identities or machine scores.
- Motion: none; keyboard-driven input and progress update instantly.
- Reference: Almanac's “product as proof” and mono labels from the technique catalogue.
  Retain real content and restrained hierarchy; take no imagery, layout or marketing copy.

### Critique and verification

The actual paired replies own the view. Remove decorative elements and preserve readable
wrapping at narrow terminal widths. Verify invalid input, pause/resume, pack mismatch,
review/correction and explicit final submission using synthetic fixture labels. Inspect the
launched native terminal and leave all real labels for the owner. A web screenshot, motion
timeline or touch layout is not applicable to this terminal surface.


### Owner feedback — unrateable replies

The owner found a wrong-speaker reply impossible to score for guardedness. The next version
asks coherence first, then allows `x = cannot judge` alongside 0–4. A recognisable repeated
patient refusal can still be rated even if incoherent; nonsense or an assistant-role reply
must not be forced into a numeric trait score. If either side is unrateable, the pair's
behavioural comparison is also unrateable. Review uses N/A, never a disguised zero. The next
pack keeps 10 fixed behavioural pairs and adds two separate quality-control pairs; these
extra replies cannot inflate the original behavioural agreement counts. Preserve the first
submission and the failed gate, with the owner's clarification recorded separately.
