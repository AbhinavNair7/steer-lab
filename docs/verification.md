# Verification

`./scripts/check` verifies both components. Python tests construct a tiny random Qwen model
locally. They need no model download, token or GPU. Browser verification uses the same real
token loop via WebSocket; this tests plumbing, never language quality.

After `cd web && pnpm build`, run `pnpm exec playwright test --project=chromium`.
Playwright owns loopback-only ports 3100 and 8100, refuses existing servers, and uses a fresh
browser context. Its engine is explicitly `tiny-random-test-only`; Hugging Face is offline.
No env file is read by the test server. Reports are in `web/playwright-report/`, failure
screenshots/traces in `web/test-results/`; CI retains these seven days.

M1's original browser check exercises transport only. M3 adds the actual text-workspace journey
and responsive/keyboard evidence described below.

Live-model gates run separately: `cd api && uv run steer-lab spike --model MODEL --gate S1
--output ../docs/results/NAME-s1.json`. Gate definitions are in the progress log before execution.

M2's service tests use the real tiny model through FastAPI/WebSocket. They cover summed and
zero steering, exact prefix rewind, stable line spans, clean reply NLL/repetition, stopping,
invalid/unavailable controls, session exclusivity, reconnect and context limits. The browser
transport test also validates the generated `reply_metrics` contract. There is no new screen
in M2, so responsive layout and new-control keyboard checks remain M3 work.

Run the selected real model with `cd api && uv run steer-lab serve --port 8000`; it binds only
127.0.0.1 and uses pinned cached weights. Startup rejects mismatched/incomplete evidence.
The explicit `STEER_TEST_MODEL=1` test mode is randomly initialised and advertises a clearly labelled synthetic test direction, never a real
calibrated dial; it cannot establish language quality. Normal startup does not read `.env`.

M2 measurements are repeatable with `uv run steer-lab gates --output NEW_FILE` and
`uv run steer-lab build-dials --output NEW_FILE`. Both use the pinned model offline. The dial
builder can resume an interrupted run with `--resume`, only with an identical measurement
identity; completed failures cannot be overwritten. Raw samples cache under `api/.cache/dials/`.

Real-model M2 verification (2026-11-19): launched `uv run steer-lab serve --port 8128` with
`HF_HUB_OFFLINE=1`, then drove its actual loopback WebSocket with the generated Pydantic
contract. Nine checks across six replies passed: exclusivity, failed emphasis rejection,
NLL agreement with an independently recorded held-out re-read, deterministic reroll, actual
dial effect, measured partial stop, earlier-reply rewind, both cases and normalized rail
shares. Evidence: `docs/results/qwen3-1.7b-m2-service-v1.json`. The verification server was
stopped afterward. This establishes service behavior, not additional language-quality gates.


M2.1 adds a CLI experiment, not a browser screen. `steer-lab compare --help` describes prepare,
run/resume and blind-export operations. Evidence is in `docs/results/control-comparison-v1/`.
The final batch is the live-model verification; do not rerun it for delivery. Tiny-model tests
cover seed/cache isolation, unsteered rereads, hook cleanup, failed first attempts, exact draft
reuse, context bounds, manifest/result identity and budget/resume handling. Scoring tests
cover paired changes, uncertainty, fact-error exclusion, domain thresholds and selection rules.
The real CLI's completed-resume check must leave raw result and budget hashes unchanged.
No UI changed, so this increment needs no new browser screenshot or design review.

## M3 verification (19 November 2026)

`web/e2e/transport.spec.ts` now covers both transport and the real tiny-model screen: edit,
Generate, frozen off/on pair, draft distinction, new pair, Stop/cleanup, empty input, retained
overlong paste, token overflow and explicit reconnect. These two socket-owning journeys run
serially because the engine is intentionally exclusive; Playwright still supports two workers.
For deterministic pending-Stop coverage, the test briefly holds a real ready acknowledgement;
all replies still come from the real tiny engine. The separate smoke covers active-token Stop.
The random model has an explicitly synthetic anxiety direction only in STEER_TEST_MODEL mode.
Normal startup remains pinned to the unchanged measured evidence and owner exception.

Passed production build and the two Chromium tests. The screen test also operates radio
controls and Generate via keyboard, checks reduced motion, 375px overflow and page errors,
and saves desktop/phone screenshots to web/test-results. Reports remain in web/playwright-report.
Controller tests cover stale run/socket events, pending Stop, errors, unavailable controls and
timeouts. Python tests prove identical prompt IDs/seed, empty history and hook cleanup per pair,
text-mode validation, preserved case mode, and correlated protocol-v2 control/error responses.

One cached Qwen3-1.7B/MPS smoke passed through the built browser: fresh synthetic off/on pair
and one Stop probe, 21.638 seconds including model load and browser overhead, below 300 seconds.
No retries or M2.1 inference. Evidence: results/m3-integration-smoke-v1.json; retained actual
screen captures: results/m3-workbench-desktop.png and results/m3-workbench-phone.png. The smoke
was run before the long-paste/run-ID error-path review fixes; affected tiny tests verify those
fixes without repeating live inference. Both verification servers were stopped.

Independent code/design reviews found dropped run IDs on three older transport paths and
silent browser paste truncation. Both were fixed with regression tests. Searched all transport
queue writes and textarea length limits for the same patterns. Screenshot critique found no
layout, contrast or design-plan blockers. No real-device or screen-reader test was performed.
This demonstrates software integration only; language quality and historical failed gates
remain unchanged. Full final fast gate runs in the shared pre-push hook; full build/e2e in CI.

## M5 verification (20 November 2026)

Use BRIEF.md section 8 for the accepted scope, inference schedule and cumulative budgets.
Historical M2.1/M3 results above are not M5 evidence. The completed M5 study is the live
CLI/Qwen/OpenAI integration check; see `results/behaviour-lab-v1/report.md`.

- Backend tests: role-specific views exclude hidden facts/settings/grading keys from remote
  requests; records retain immutable case identity and per-turn settings. New study/vector
  hashes cannot overwrite historical artifacts or enable old failed capabilities. Reject
  non-finite/out-of-range coefficients and unsupported combinations on the server.
- Pair/replay/fork tests: exact intended common context/seed/settings, correct history after
  a turn, no suffix leakage into the alternative, separate caches, and explicit mismatched
  replay questions. Restored settings include control state omitted by legacy rewind.
- Limits/lifecycle: preflight context plus reply tokens; no hidden truncation. Test Stop during
  remote/local work, queued work cancellation, stale events, ownership cleanup, disconnect,
  failures and partial output. A cancelled run cannot dispatch another paid question.
- API boundary: backend-only env loading and credentials; test mode never loads real env files.
  Missing key is explicit. Mock the provider at its transport boundary for automated tests;
  no live hosted calls, credentials or patient data in CI. Test redacted errors/exports.
- Budget/resume: cumulative persisted ledger across stages/restarts, reservation before calls,
  retries/billed reasoning included, uncertain usage retains reservation, invalid prices stop
  dispatch, and crash/resume does not silently repeat requests or reset spend.
- Browser: use the real tiny local engine with a deterministic test interviewer, clearly
  identified as software fixtures. Exercise case/profile selection, run/Stop, saved transcript
  and fork/compare; include error/budget states, keyboard, narrow viewport and stale results.
  Regenerate API types; preserve M3's existing journey and server capability tests.
- Real evidence: the bounded pilot/study is the live integration check. Record source/model/
  vector/prompt identities, actual settings, first attempts, costs, wall time, terminal states
  and evidence limits. Do not add a duplicate live smoke when the actual study covers it.
  Blind text assessment tests intended behaviours, spillover and facts; projection/NLL alone
  cannot validate a control. Failure is retained, never replaced by a repaired reply.

Use the shared verification/review workflow. The new credential/provider boundary requires
a security review in addition to code/design review. Record actual results in the progress log;
do not copy the M3 test counts as M5 verification. No real-device/clinical validation is implied.


Executed M5 checks: `pytest api/tests/test_behaviour.py api/tests/test_ws.py
api/tests/test_workbench.py` for boundaries and regressions; `mypy --strict` and Ruff on affected
Python. Final counts/revision are in the progress log. Generated lab schemas/types are checked exactly.
The canonical fast gate runs in the active shared pre-push hook; CI runs the full build/e2e gate.

Browser command: `cd web && node node_modules/next/dist/bin/next build`, then
`node node_modules/@playwright/test/cli.js test e2e/transport.spec.ts --project=chromium --grep 'lab runs'`.
`lab.journey.ts` registers inside the existing serial transport suite so two browser files cannot
race for the intentionally single local model. Two Playwright workers remain available.
The test exercises the actual tiny-model token loop; no `.env`, credentials or hosted requests.
Desktop/375px screenshots are retained with the M5 results. Direct Node was used locally after
the sandboxed package-runner build could not bind its worker port; the direct build passed.

Code review fixed stopped fragments being treated as complete checkpoints and the expanded
five-axis definitions breaking frozen first-three pilot resume. Regression tests cover both;
completed pilot resume performs no inference or API calls. Searched other checkpoint/replay
entry points and gated them on completed/capped replies. Duplicate transcript keys were fixed
with comparison-side keys. Independent security/design reviews found no blockers; design
follow-ups added turn anchors/text-difference links and early run identifiers for phone menus.

No real-device or screen-reader testing. No clinical validation or long-conversation claim.

## M5 owner-only billing reconciliation

Unresolved USD rows block paid dispatch. Never automatically settle them, infer zero cost
from a timeout, or rerun the request. Stale local seconds reservations remain charged at
their reserved maximum; they do not block later work if the cap permits it. New local
reservations include the cooperative deadline plus 10 seconds of watchdog grace.
M3 `/ws` service startup does not consume the M5 allowance.

**You (owner):**

1. Stop every lab server and M5 CLI process in this checkout and its worktrees. Verify the
   request's final usage/cost in the provider's billing records; wait if it is still in flight.
2. Inspect unresolved IDs without changing the database:
   `sqlite3 api/.cache/behaviour-lab/ledger.sqlite3 "SELECT id,label,reserved,state FROM entries WHERE kind='usd' AND state IN ('reserved','uncertain');"`
3. From `api/`, run `uv run steer-lab reconcile-usd --ledger .cache/behaviour-lab/ledger.sqlite3 --entry ENTRY_ID --actual-usd VERIFIED_USD --note 'Provider billing verified; reference and date'`,
   replacing the two uppercase placeholders with verified values. Do not put credentials in
   the note. Use zero only when the provider confirms no charge.

**Software:** the command takes the model-owner lock, requires an existing ledger,
validates a finite nonnegative amount, retains original metadata/reservation and records the
owner's note and prior state. Only unresolved USD rows can be settled, once. It makes no
provider call. Do not run it automatically or use it to recreate a lost ledger. No real
ledger was reconciled during the PR #5 review fixes; tests use temporary synthetic ledgers.

## M6 ledger exception (owner, 27 November 2026)

The M6 ledger (`api/.cache/reactive-pilot/ledger.sqlite3`) differs from M5 in two
owner-approved ways. M5's ledger and the owner-only procedure above are unchanged.

- **Soft US$ ceiling.** US$20 is tracked, not enforced. Reservations past it are recorded with
  `over_cap: true`, and the runner prints a notice to tell the owner. Local seconds keep their
  hard 4-hour cap.
- **Connection errors and timeouts** (`APIConnectionError`, `APITimeoutError`) are settled by
  the software at the row's full worst-case reservation, with the owner rule in the metadata,
  and the item is retried up to three times. That can over-count but never under-count spend.
  Any other failure (missing usage, unknown billing fields, other SDK errors) stays uncertain
  and blocks paid dispatch until the owner reconciles it as described above.


## M6 v3 chunk 1 — offline harness

From `api/`, the implemented commands are:

```sh
uv run --no-sync python -m steer_lab.reactive_run --scene v3 prepare check
uv run --no-sync python -m steer_lab.reactive_run --scene v3 check
uv run --no-sync pytest -q tests/test_reactive_v3.py tests/test_reactive.py
```

`prepare` validates all five registries and freezes `dev/protocol.json` and
`dev/chunk-1-v1.json` under `docs/results/reactive-pilot-v3/`. `check` verifies their
identity without mutation. Repeating `prepare check` with identical inputs is a no-op.
Use `--out /tmp/steer-v3-offline-check` for disposable CLI verification. No command in
this chunk loads Qwen, reads `.env`, calls OpenAI, or executes a later chunk. Unsupported
stages are rejected before any work, including mixed `prepare matrix` requests.

Changes to the development protocol or its code/input identity require an appended version:
`--protocol-version 2 --revision-reason 'Concrete reason' prepare check`. This retains v1;
subsequent versions require the preceding version. This is development registration only,
not permission to run later chunks or a final comparison freeze.

Inputs are registered in `api/scenes/reactive-pilot-v3.json`. Extraction, development,
validation and calibration content live in its sibling `reactive-pilot-v3/` directory.
Final-test content lives separately in `docs/results/reactive-pilot-v3/test/registry.json`;
tuning loaders admit only extraction/development. Development manifests/exported summaries
contain the final registry's path/hash, never its questions. Registry checks compare
normalised questions/IDs across splits and against v1/v2 inputs. Shared case facts/topics
are intentional; exact disjointness is not a claim of semantic independence. Matched tracks
render the same information request and answer format with different manner; topic order
varies across the nine development/validation/test blocks. Calibration questions 1–6 fit,
7–12 check; the final six qualification questions are separate from its five scripts.

The v3 ledger factory uses the authoritative Git-common checkout's
`api/.cache/reactive-pilot-v3/ledger.sqlite3`, with null dollar/seconds caps. Reservations,
uncertain-usage blocks and full-reservation timeout settlement remain in force. Chunk 1
makes no billable request or local-model reservation. Earlier ledgers and evidence are
unchanged. New judge identities deliberately reject historical partial cache keys; do not
rejudge frozen v1/v2 results. Invalid fact-ID responses now fail and retry once, keeping
raw failed attempts even across a retry interruption. Matrix dispatch requires a passing
dose verdict before model loading; the v1/v2 check uses its historical 0.75 tolerance,
while the v3 protocol declares 0.25 for chunk 5's separate calibration implementation.

Tiny random CPU tests check the actual decoder residual output, zero/positive/negative
addition, absolute masks through prefill/decode, tuple outputs and hook cleanup. Clean
prefix reuse discards from the earliest old/new intervention or changed token; tests compare
cached/fresh logits and activations after changing intervention positions. Extraction and
injection share zero-based decoder indexing. No downstream projection monotonicity is
assumed. Real Qwen3-4B/MPS numerical equivalence, easy-concept steering, judge challenge
labels and behavioural baseline checks remain chunk 2 work. No new UI is involved.

## M6 v3 chunk 2 — model checks and owner challenge

Chunk 2 uses a separate executable so the frozen chunk-1 source identity remains intact.
From `api/`:

```sh
uv run --no-sync python -m steer_lab.reactive_v3_chunk2 prepare machinery baseline challenge
uv run --no-sync python -m steer_lab.reactive_v3_chunk2 --allow-paid judge validate
uv run --no-sync pytest -q tests/test_reactive_v3_chunk2.py tests/test_reactive_v3.py tests/test_reactive.py
```

`prepare` freezes the exact round, code hashes, shared candidate settings, language diagnostic
and challenge construction before inference. Each output has that identity and a content
hash. Individual completed generations resume without being repeated. A completed stage
resumes without loading Qwen or reserving spend. `--round N --reason 'Reason'` appends a new
development round when code or inputs change; it never replaces round 1. Earlier chunk-1,
v1/v2 and M5 evidence is unchanged. The shared model-owner lock serialises execution and paid
judging; the authoritative v3 ledger accounts for loading, extraction, cache checks, every
generation and all judge attempts. Use the existing Mac GPU permission; CPU fallback is refused.

`machinery` compares fresh/cropped-cache logits and decoder residuals on actual Qwen/MPS,
including a changed current-turn note and generated steered prior reply. It uses chunk 1's
absolute 0.05 plus relative 0.01 tolerance. A failure leaves fresh prefill selected. The easy
concept is French versus English, extracted at the same residual-output site and injected
at the final prompt position and generated-token positions. Its small negative/zero/positive
grid and lexical screen are a machinery diagnostic, not guardedness or language-quality
qualification; inspect its retained replies and diagnose failures before further steering.

`baseline` records one neutral 15-turn cold development conversation with temperature 0.7,
top-p 0.8, top-k 20, no repetition penalty, 256 reply tokens and 8192 context tokens.
History is never truncated. These settings remain provisional until neutral and prompted
conversation quality passes with a validated judge. `challenge` creates six authored and
four generated contrasting pairs, including generated continuations after 10 and 14 turns.
Only extraction/development samples enter these stages. No final-test generation occurs.

The first machinery run failed both the numerical cache gate and its lexical language screen.
`uv run --no-sync python -m steer_lab.reactive_v3_diagnosis` appends a separately frozen
diagnostic to `chunk-2-r1/diagnosis/`: exact zero/signed residual addition on Qwen, cache
equivalence with a zero vector, and English/French prompt controls. It changes neither the
original source identity nor failed criteria, and does not start guardedness-vector search.

**You (owner):**

1. Use the launched Terminal window, or double-click `scripts/rate-v3.command` in Finder.
   From a shell: `cd api && uv run --no-sync python -m steer_lab.reactive_v3_challenge2 rate`.
2. Enter each 0–4 score, y/n coherence label and a/b/t comparison, pressing Return after
   each. `?` repeats the guide; `q` saves and pauses. Resume continues at the next unanswered
   field. Review the summary and type `submit` when ready. No transcription into chat.

The wizard reads the same immutable blinded pack. It saves each answer atomically under
ignored `api/.cache/reactive-pilot-v3/owner-ratings/`, tied to the pack hash, and writes
`dev/chunk-2-r1/owner-input.json` only after explicit submission. Source/method identities
and machine ratings stay hidden. One input window owns a separate lock. Full prior histories
are displayed; no context is silently removed. `owner-labels.md` remains an optional read-only
copy, not the required input method.

**Run:** save the owner's actual labels with the pack hash as `OwnerLabels` JSON, then run:

```sh
uv run --no-sync python -m steer_lab.reactive_v3_chunk2 --owner-labels /absolute/path/to/labels.json validate
```

Missing labels block validation and chunk-2 completion. Passing requires at least 8 ordered
pairs (ties do not establish ordering), 16/20 guardedness scores within one point, and 18/20
coherence agreements. Passing this pilot check permits the remaining chunk-2 teacher/shared
baseline work; it does not mark chunk 2 complete or authorise chunk 3. No UI changed.


Terminal flow verification uses synthetic labels only: invalid input, rubric help, atomic
per-answer save, pause/resume, pair correction, explicit submit and immutable completed resume
pass in `tests/test_reactive_v3_rate.py`. A separate real PTY session exercised the visible
prompts, invalid score rejection, help and safe pause. The requested native Terminal launcher
succeeded and its input lock confirms the application is running; desktop-control policy
blocks inspecting Terminal, so native visual QA remains unverified. Nobody else entered owner
ratings. Code/design reviewer roles were unavailable; self-review and a separate design
critique checked the flow against `docs/DESIGN.md`. No web screen changed.


### Revised challenge: unrateable behaviour

The first owner submission is complete and retained, including its failed gate. The launcher
now opens challenge v2 (12 pairs): ten behavioural pairs plus two independent quality pairs.
**You:** answer coherence first, then a 0–4 guardedness score or `x` when guardedness cannot
be judged. An irrelevant assistant reply or gibberish is not a score of zero or four. If
either reply is unrateable, the comparison saves as N/A. Review and type `submit` to finish.

**Run:** run `uv run --no-sync python -m steer_lab.reactive_v3_challenge2 validate` from
`api/` after submission. New labels live in `dev/chunk-2-challenge-v2/owner-input.json`.
Do not overwrite or rescore the first submission. A missing behavioural score fails the
fixed denominator check; four separate invalid controls must agree as both unrateable and
incoherent. They cannot compensate for a behavioural disagreement. Judge schema v2 uses
-1 internally for unavailable scores; aggregation converts it to missing before arithmetic.

`tests/test_reactive_v3_challenge2.py` covers each gate independently, invalid controls,
missing/stale/duplicate evidence, explicit N/A with pause/resume/correction/submit, API schema
and invalid fact IDs, plus completed CLI resume without model/provider work. A real
synthetic PTY run confirmed coherence-first prompts, `x`, automatic N/A comparison and pause.
Native Terminal visual inspection remains unavailable under desktop-control policy.

### Owner-authorised automated chunk-2 referee (27 November 2026)

The owner has already submitted the original ten pairs and now requests a strong API model
instead of repeating the labelling. The terminal instructions above describe historical,
optional human collection; **another human submission is no longer required for chunk 2**.
Never write model scores into `owner-input.json` or set `labelled_by: owner` for a model.

From `api/`, the automated development check is:

```sh
uv run --no-sync python -m steer_lab.reactive_v3_referee prepare
uv run --no-sync python -m steer_lab.reactive_v3_referee judge --allow-paid
uv run --no-sync python -m steer_lab.reactive_v3_referee validate
```

It judges the existing 24 replies with GPT-6.2 Astra, high reasoning, using case facts and
full prior history while withholding source, method, target state and all other scores.
The source pack and Sol scores remain unchanged. Model-labelled reference evidence is
saved in `dev/chunk-2-referee-v1/`; the original 8/16/18 thresholds, twenty rateable
behavioural replies and four invalid controls remain. This is same-provider model agreement
on development material, not independent human or clinical validation. API requests reserve
cost before dispatch, retain invalid raw outputs, disable SDK retries, use existing bounded
retry rules, and settle usage at separately verified Astra rates (including cached/write and
reasoning tokens). Unknown billing retains the reservation and stops calls.

Historical qualification round-2 commands at commit `a6731c1` are below. That round
failed; **use revision 3 below for current execution**:

```sh
uv run --no-sync python -m steer_lab.reactive_v3_qualify --round 2 prepare
uv run --no-sync python -m steer_lab.reactive_v3_qualify --round 2 screen
uv run --no-sync python -m steer_lab.reactive_v3_qualify --round 2 judge-screen --allow-paid
uv run --no-sync python -m steer_lab.reactive_v3_qualify --round 2 select
uv run --no-sync python -m steer_lab.reactive_v3_qualify --round 2 conversations
uv run --no-sync python -m steer_lab.reactive_v3_qualify --round 2 judge-conversations --allow-paid
uv run --no-sync python -m steer_lab.reactive_v3_qualify --round 2 validate
```

Round 1 aborted during preparation on a tuple/list manifest mismatch, with no inference or
API calls. Its manifest remains; round 2 fixes serialization with a regression test.
The screen tries system placement, current-turn note, and note with a brief example at
zero and fourteen prior turns. Selection requires coherent, in-role, rateable, uncapped
replies and a guarded/open gap of at least one at both histories; fewer invented claims
break ties before contrast and declared recipe order. All successful recipes are retained.

The selected recipe receives neutral/open/guarded 15-turn cold development conversations.
All three use identical shared settings, case, common instruction, questions and paired
seeds. Histories are independent and re-prefilled, never truncated. Each must have at least
14/15 coherent/in-role turns, no more than three turns of irrelevant repetition, all trait
scores rateable and zero cutoffs. Early and late guarded/open gaps must each be at least one.
Invented claims are counted and retained. Completed stages resume without new calls;
partial stages retain each generation and reject changed history/manifest identities.
No vector search, calibration, final tests, UI, merge or deployment is part of these commands.

Offline regression suites: `tests/test_reactive_v3_referee.py` and
`tests/test_reactive_v3_qualify.py`. Tests exercise paid transport with synthetic responses,
redacted failure accounting, full synthetic generation/judging/resume, invalid/missing/extra
sample grids, independent quality gates and immutable manifest JSON round-trips. Real
CLI outcomes and cumulative effort are recorded in the progress log and the result reports.


### Qualification revision 3: repair and qualify baseline first

Round 2 failed all three teacher candidates (code revision `a6731c1`); retain its outputs.
The current executable defaults to round 3. Its sequence is `prepare`, `baseline`,
`judge-baseline --allow-paid`, `screen`, `judge-screen --allow-paid`, `select`,
`conversations`, `judge-conversations --allow-paid`, `validate`, always under
`uv run --no-sync python -m steer_lab.reactive_v3_qualify --round 3` from `api/`.

The fifteen-turn neutral baseline must pass the same quality gate before any teacher
screen. Its qualified history supplies the late screen and its fifteen replies are reused
in final qualification, with the same judge cache, so neither neutral generation nor
scoring is repeated. Open/guarded conversations start with their own empty histories.
Stronger explicit wording is tested in system-only, note-only and both placements with an
example. All thresholds, full-history checks, raw failure retention and chunk boundaries
remain. Source changes require a new round; reproduce older rounds at their recorded Git
revision rather than rewriting their manifests.

## M6 v3 chunk 3 — single-layer vector search

**28 November completion:** chunk 3 is complete with an empty shortlist. The owner
resumed from the broad-only checkpoint through refinement, confirmation, conversations,
NLL diagnostics and report, using individual stages. No chunk 4 or held-out evaluation ran.
See `docs/results/reactive-pilot-v3/dev/chunk-3-r2/completion-report.md`.

From the repository root, run
`uv run --directory api python -m steer_lab.reactive_v3_chunk3 prepare`, then
`uv run --directory api python -m steer_lab.reactive_v3_chunk3 all --allow-paid`.
This is an owner-authorised experiment, not a CI command. It uses the pinned cached
Qwen3-4B on MPS, server-side `api/.env`, and the authoritative uncapped v3 ledger.
Individual stage names are listed by `--help`; completed stages are immutable no-ops.
The run stops at chunk 3's report, including an empty shortlist; only extraction/development data reach generation, scoring or selection. The existing
scene validator internally checks all registry hashes/disjointness.

`api/tests/test_reactive_v3_chunk3.py` checks response-token extraction, per-layer
residual norms, equal question weighting, counterbalanced CAA labels/display order,
actual signed perturbation measurements, hook cleanup, complete paired denominators,
rateability/quality filtering, judge-cache identities and completed-stage reuse.
Tiny random fixtures and synthetic transport outputs are software tests only.
The actual run is the CLI/Qwen/OpenAI integration evidence; do not duplicate inference
as a smoke test. Complete-resume verification must preserve artifact bytes and the
logical ledger (including entries), without loading the model or dispatching calls.


Completion verification (frozen source `c71614a`):

```sh
UV_CACHE_DIR=/tmp/steer-uv-cache uv run --offline --directory api python ../docs/results/reactive-pilot-v3/dev/chunk-3-r2/verify-completion.py
```

Exit 0: all 643 pre-resume evidence files and historical evidence unchanged; exact
218/164/48/40 generation/scoring grids; 26 refinement and eight confirmation payloads
reused exactly; independent histories; 88 NLL measurements; independently checked empty
shortlist. All 14 completed stages resumed without artifact or logical-ledger changes,
with no model load or paid call. All ledger rows are settled and the model lock is available.
An unrestricted process sweep also found no reactive experiment process running.
Report/CSV export uses the adjacent `export-completion.py`; it does no inference or judging.

Self-review covers `bb4c408..c71614a` plus completion helpers/evidence/docs. The independent
reviewer role was unavailable. No blocking issue found; new helper Ruff checks pass.
No UI changed. Canonical pre-push/CI results belong to the delivery revision on draft PR #6.


Chunk-3 delivery at `d2d1b07`: shared pre-push gate passed formatting/lint, strict mypy
across 90 API files, 269 API tests, 14 frontend tests and outgoing-history secret scanning.
The full build/Chromium CI gate passed in
[run 46151415364](https://github.com/AbhinavNair7/steer-lab/actions/runs/46151415364).
The gate caught implicit `pilot`/`SCENE` test re-exports; importing from their defining
modules fixed them. The 16 affected tests and fresh full strict mypy passed before retry.
No matching implicit references remain. The frozen experiment code/config and results
were unchanged. Initial pnpm worktree metadata was repaired by restoring locked dependencies,
without bypassing the gate or modifying lockfiles. Final handoff edits are documentation only.

## M6 v3 chunk 3b — diagnostic branch

The owner authorised chunk 3b on 28 November 2026. D1 uses a separate runner; earlier
runtime modules and chunk-3 evidence remain unchanged. `dev/protocol-3b-v2.json` freezes
the grids, seeds, language identifier, prompts, selection rules and branch before inference.
The unused v1 preflight manifest remains archived; a type-only local variable correction
preceded all experimental work. Langid 1.1.6 is locked and uses its bundled offline model
with all supported languages enabled. Its label is separate from the blinded judge's
coherence/relevance assessment.

From `api/`, D1 is:

```sh
uv run --no-sync python -m steer_lab.reactive_v3_chunk3b prepare teachers judge-teachers extract screen judge-screen confirm judge-confirm --allow-paid
```

Check `dev/chunk-3b/judge-confirm.json`. If D1 fails, run the best confirmed setting on
CPU float32, with the same twelve question/seed cells, then stop D2/D3:

```sh
uv run --no-sync python -m steer_lab.reactive_v3_chunk3b cpu judge-cpu --allow-paid
```

This is one CPU setting, not a new CPU search. It uses the same vector, coefficient,
prompts, sampling settings and seeds. A failure on both backends does not by itself prove
a runtime bug; inspect the site, predictor positions and scaling and retain the negative result.
D1's gate requires at least 10/12 French and 10/12 coherent-and-relevant replies independently.

The actual experiment is the real CLI/model/provider integration evidence; do not add a
second smoke run. Completed stages return saved artifacts without inference or paid calls.
Verify resume by comparing artifact hashes and the logical ledger snapshot before/after.
The dedicated completion verifier recomputes D1 tables, checks exact grids, vector/dose
identities, token injection counts and unchanged earlier evidence. Unit tests separately
cover language identification, incomplete/duplicate scores, selection, the CPU failure
boundary, paid-stage opt-in and completed-stage no-op behaviour. The experiment is synthetic
and local; only synthetic case/question/reply/history text goes to the existing judge.
No browser behaviour changes, so no new browser or screenshot check is required.

D1 passed: L14/k1 gave 12/12 French and 12/12 coherent/relevant; L18/k1 gave
12/12 and 10/12. All confirmation replies finished. The retained D1 verifier checks
zero-dose token identity and observed intervention norms; CPU fallback is inapplicable.
D2 teachers retained 16/24 pairs covering all six questions. The selected-layer extraction
matched the original full-layer implementation exactly on real Qwen.

The original D2 reconstruction was paused intentionally after three saved pairs because
the 16 GB host was heavily swapping. Its local reservation settled on SIGINT. Execution
extension `dev/chunk-3b/execution-v1/manifest.json` preserves the original D2/D3 manifests
and releases only unused MPS allocator buffers after full extraction forwards. A separate
frozen probe checked full-sequence batching at zero/positive/negative doses: no observed
likelihood difference at all three finalist sites. The first/longest selectors happened
to choose the same reply; this is repeated-sample evidence. The execution adapter therefore
also checks every unique target/site against the original scalar implementation at a fixed
1e-6 nats/token tolerance before accepting its first batch. No KV reuse or token padding.
Identical question/token inputs share measurements while retaining all original weights.

Chunk 3b is complete. Do not restart curves or repeat frozen inference/judging.
From the original checkout's `api/` directory, with its authoritative ignored ledger:

```sh
uv run --no-sync python -m steer_lab.reactive_v3_diagnostic_report
uv run --no-sync python ../docs/results/reactive-pilot-v3/dev/chunk-3b/verify-resume.py
```

The second command blocks ledger access inside completed stages, checks cached
stage dispatch and actual CLI manifest paths, and compares artifact bytes and the
ledger before/after. It never invokes the curves execution CLI. These commands
need the original authoritative ledger; do not substitute a new empty ledger in a
fresh checkout. The committed ledger snapshot retains the completed accounting.

The final report refuses missing stages, changed source hashes, incomplete dose/target
matrices, altered likelihood identities, non-finite values, irreproducible gates and
unsettled ledger entries. D2 generation and D3 removal execute only for D2 passers.
No chunk 4 or new extraction round is dispatched. The real CLI completion verifier passed: 10,711 artifact envelopes, 243 D2 curves
with 44 targets (10,692 logical entries across 9,548 saved cells), all 396 D3 removal
cells, all 117 scalar canaries (zero error), and 1,278 unchanged prior evidence files.

Reconstruction paused again after five saved pairs to omit decoder layers after the last
measured residual. `extraction-prefix-v1` requires exact real-Qwen equality to the original
full forward before this shortcut; original vector reconstruction checks remain. Tiny-model
tests cover exact response means, last-answer-token means, no later-layer calls and hook
cleanup. No token, mean operation or layer before an observed residual changes.

D3's 96 teachers all finished without cutoffs. Qualitative inspection of its 24 requested
irrelevant refusals found many topical answers or topical withholding. The condition is
not established; `d3/instruction-audit.json` binds this descriptive finding to the teacher
artifact. No replies, prompts, filters or scores changed. Cosines/removal remain the frozen
numerical diagnostic of the attempted contrast, not a clean test of irrelevant refusal.
A passing D2 result cannot by itself support the narrowed-chunk-4 branch with that gap.

The 88-row judge retest completed once: rateability 88/88; steered coherence 63/66,
repetition 64/66, guardedness within one in 61/61 replies rateable both times. Original
scores remain unchanged. The predicted below-90% steered rateability agreement was not observed.

D3's first extraction restart failed before inference because prompt tuples reload from
JSON as lists. The same pattern exists in D1. Frozen wrapper `reactive_v3_resume` normalises
only the in-memory plan through strict JSON, requires equality with the existing manifest,
and delegates to the unchanged CLI. Regression tests accept identical tuple/list content,
reject changed prompt text and non-finite values, and confirm unchanged manifest bytes.
For completed D1 resume, use `python -m steer_lab.reactive_v3_resume language` followed by
the original D1 stage list and `--allow-paid`. D2 needs no wrapper. No tuple/list bug was
found in its plan. Frozen `resume-json-v1/manifest.json` records source/manifest hashes.


Final affected checks: 64 tests passed; Ruff and strict mypy passed across the nine
outgoing diagnostic modules. The real report reproduces all frozen D2 and D3 gates.
D1 passed; Persona alone passed D2 at k1, while its generated single-turn gate failed.
D3 retained 80.5% of the original effect; no below-half numerical confounding, with
the failed refusal-condition caveat retained. No stage changes the original shortlist.
Completed-stage resume proof is retained in `dev/chunk-3b/resume-verification.json`.
Self-review covered the outgoing implementation and evidence against main `5bfdb86`;
the independent code-reviewer role was unavailable. No UI changes or new browser journey.
Delivery uses a separate clean feature worktree so a local launch configuration remains
untracked and untouched in the source. The shared hook runs the fast gate and secret
scan on the committed delivery revision; GitHub CI runs the full gate on the draft PR.
