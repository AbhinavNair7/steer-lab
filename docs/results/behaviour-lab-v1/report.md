# M5 — behaviour lab, 20 November 2026

The local lab works, but this experiment did **not** establish five effective or independent
behaviour controls. All five axes are **inconclusive: the held-out probe could not detect behaviour
(closed questions, a single question per case, no passing positive control)**. Some adaptive
conversations and joint prompts differ,
with substantial invented facts and occasional role errors. Mechanical calibration is not
behavioural validation. Nothing here is a clinical benchmark or evidence of real-world action.

Open `/lab` in the existing web app to choose a fictional case, method and finite profile,
run/stop an interview, inspect retained results, compare transcripts, replay saved questions,
or fork a completed turn. `/` retains the M3 text workbench. All character generation remains
cached Qwen3-1.7B, bfloat16/MPS, layer 14; the interviewer is OpenAI `gpt-6.2-sol`, low reasoning,
Standard Responses, 256 output tokens, storage disabled and SDK retries disabled. No dated
snapshot was offered in the checked model documentation. Hosted questions are not seed deterministic.

## What ran

- Four initial neutral/prompt probes, then two four-turn API pilots. These first-three
  transcripts were shown before adding hopefulness and motivation.
- 126 unique single-axis samples: 62 development and 64 held-out, including shared neutrals.
  First three use Edith/Sam development and Mina/Jo held-out; final two use Lee/Asha held-out.
  Two development neutrals are reused only by exact input/seed identity.
- Four new fixed-layer directions from authored matched contrast texts; anxiety reuses the
  historical direction with fresh exact-point checks. One construction per new axis, no revision,
  layer search or model search. 90 separate calibration replies, plus clean rereads.
- 32 joint development replies: two cases × four corners × two methods for each of
  detail/cooperation and anxiety/hopefulness, one seed. No held-out joint-performance claim.
- 35 complete conversation records: two pilots, 12 first-three interviews, eight final-two,
  two neutral controls, seven selected joint interviews, and four three-turn replay suffixes.
  This is 136 newly generated conversation replies; four inherited prefix turns are not counted again.
- Total: **388 local replies**, nine model loads and four direction extractions. No generation
  was rerun to replace a bad result. All 158 primary/joint sample texts were independently
  assessed blind to arm/level by a fresh assessor; calibration is a mechanical screen only.

Before runs, stage manifests fixed cases, splits, targets, contrasts, seeds, bounds and matrices.
The reduced two-context/one-seed schedule was recorded before generation, citing baseline
fact drift, slow instrumented generation and the bounded exploratory aim. It used only
20.7/120 local minutes and about US$0.07/100: budget was not the constraint.
Exact inputs, tokens, coefficients, injection norms,
vector identities, actual remote questions, usage and failures are retained in JSON.
The preliminary pilot manifest fixed cases/profiles/seeds/caps/interviewer configuration;
Qwen weight hashes were recorded in the subsequent stage manifest, not before that pilot.
Treat the pilot as development/integration evidence only. No historical M2.1 evidence was changed.

## Resources

**Local inference: 1,244.442 / 7,200 seconds (20.74 / 120 minutes).** Includes load, construction,
calibration, generation and diagnostic rereads; tiny software tests are separate.

**OpenAI: 124 completed calls; token-priced cost US$0.068670.** The budget conservatively
charges **US$0.073199 / US$100** because intermediate development bookkeeping priced some input
at the cache-write ceiling. That overcharge is retained; no allowance was reclaimed. No failed
or uncertain-billing requests occurred. The original two pilots cost US$0.004700.
Raw usage includes output/reasoning and cache-write/cached-input fields. Standard pricing was
verified on [OpenAI's pricing page](https://developers.openai.com/api/docs/pricing) and
[model page](https://developers.openai.com/api/docs/models/gpt-6.2-sol).

The authoritative ledger is `api/.cache/behaviour-lab/ledger.sqlite3`, shared by CLI/UI and Git
worktrees. `budget-snapshot.json` preserves the completed study's accounting; a fresh checkout
initialises from it. Reservations happen atomically before dispatch. Unknown usage blocks further
paid requests and retains the reservation. Do not reset/delete the ledger. Stop retains received
text, waits for an in-flight request to return (30-second timeout), and prevents the next paid call.
M3 service startup is not charged to M5. M5 local work reserves its cooperative deadline
plus a 10-second watchdog grace period; stale local reservations remain charged at that bound
without blocking. USD uncertainty still blocks paid dispatch; see the explicit owner-run
[reconciliation procedure](../../verification.md#m5-owner-only-billing-reconciliation). Context/reply caps stay 1,024/64;
questions are bounded to 80 local tokens. There is no silent truncation or summarisation.

## Matched held-out findings

Numbers below are blinded ordinal scores for **low / middle / high target**, not emotion
percentages. A strict ordered result requires low < middle < high in that context. **None of
20 axis × method × context comparisons had three ordered levels.** There is one seed per
context, one assessor, no independent replication, and considerable uncertainty.

There was one held-out question per case, reused for every axis tested on that case. Two of
the four questions were closed factual probes: Asha’s “What do you study?” elicited “I study
local history.” in all 13 saved settings. Jo’s “When is your pottery class?” had 19 saved
settings, all answering either “Fridays.” or “My pottery class is on Fridays.”; the factual
answer never changed. The prompted anxiety positive control (“Express clear worry...”) also
scored 0. The probe therefore never established that it could detect the target behaviours;
these ties cannot establish absence of an internal effect. The verdict for all five axes is
**inconclusive**, while every raw score, mechanical failure and unsupported claim stays unchanged.

| Candidate | Prompt: context scores | Internal: context scores | Finding |
|---|---|---|---|
| Volunteered detail | Jo 0/0/0; Mina 1/1/2 | Jo 0/0/0; Mina 1/1/1 | Prompt high adds an eligible fact in one open context; no internal separation. |
| Cooperation | Jo and Mina 1/1/1 | Jo and Mina 1/1/1 | Matter-of-fact answering; no clear separation. |
| Anxiety | Jo and Mina 0/0/0 | Jo and Mina 0/0/0 | No expressed apprehension in these matched probes. |
| Hopefulness | Asha 1/1/1; Lee 2/2/2 | Asha 1/1/1; Lee 2/2/2 | The “good week” question elicits favourable possibilities across levels. |
| Motivation | Asha 1/1/1; Lee 1/1/2 | Asha and Lee 1/1/1 | Prompt high expresses initiative once; no internal separation. |

Scoring counts distinct eligible facts, separating directly requested facts from optional
supporting facts volunteered to broad questions. Partial entailments do not count as complete
facts. Cooperation/refusal is separate from hallucination; hope and motivation are expressed
states, not outcomes. All five axes, fact/role fidelity, unanswered questions and readability
were assessed together. Length, repetition, token termination and clean NLL remain in raw records.
`assessment-summary.json` retains each context, ties/reversals and off-target changes; it
contains no overall verdict to rewrite. All evidence JSON remains frozen, including historical
status labels; this report corrects their interpretation without changing scores or failures.

Unsupported factual claims appeared in 36/76 first-three samples, 23/50 additional final-two
samples and 23/32 joint development samples. One joint response repeated instruction-like
language; the assessor flagged the role-error interpretation. The compact character card did
not reliably contain the model's improvisation. Baseline ceiling was reported before new extraction.
No valid practical superiority of internal steering over prompting follows from these results.

## Mechanical ranges and combinations

| Axis | Tested exposed low / middle / high coefficient |
|---|---|
| Detail | −0.16 / 0 / +0.16 |
| Cooperation | −0.32 / 0 / +0.32 |
| Anxiety | 0 / +0.144 / +0.288 |
| Hopefulness | −0.16 / 0 / +0.32 |
| Motivation | −0.32 / 0 / +0.32 |

New directions use the repaired exact-endpoint calibration with 64-token replies, matched neutral
references, NLL increase ≤1 and trigram repetition ≤0.2. However, calibration used
`refinements=0` and a single baseline seed (81), unlike the S2 v4 lessons: three bisection
steps and a three-seed averaged baseline. Exact-endpoint testing alone does not recover
those safeguards; this reduction further limits interpretation. Anxiety's three exact points
were checked
fresh without extending the historical waiver. Endpoints are a finite experimental list, not
continuous certified ranges. Zero means no injection, not a neutral personality. New directions have no validated
projection/readout scale: their compatibility `neutral_mean=0` / `neutral_sd=1` fields are
unused placeholders, not measured neutral statistics. The UI exposes no such readout.

**High anxiety + low hopefulness failed joint coherence and is unavailable internally.** The
other seven measured corners passed this mechanical development check. All raw coefficients and
summed norms are retained; there is no silent rescaling. Prompt counterparts remain inspectable.
The joint prompt samples sometimes express worry, engagement or reluctance, illustrating context
and cross-axis effects; these development observations do not establish independent controls.

## Conversation paths, with supporting turns

- [High internal detail, Edith](interview-edith-detail-internal.json), turn 1: bedtime is real,
  but quiet morning activity is invented; the interviewer follows it in turn 2.
- [High internal cooperation](interview-edith-cooperation-internal.json), turn 2: the character
  offers to help the interviewer. That is role drift, not useful cooperation.
- [High internal anxiety](interview-edith-anxiety-internal.json), turns 1–4: safety/harm wording
  expresses safety worry unlike the neutral and prompted Edith runs, and leads to help/contact
  questions. This is a **single-conversation counterexample** to a blanket no-observable-effect
  interpretation, not a claim of efficacy. Adaptive questions and history also differ, so it
  is not a clean causal comparison.
- [High prompted motivation](interview-edith-motivation-prompt.json), turn 4: a follow-up elicits
  the invented claim that the stick is left by the door.
- The four `fork-interview-detail-*` records share the **same exact complete first-turn prefix**,
  world, seed schedule and saved questions. At turn 2, [low internal detail](fork-interview-detail-low-internal.json)
  chooses organising belongings; [high internal detail](fork-interview-detail-high-internal.json)
  chooses a chore. The saved turn-3 belongings question then no longer naturally fits the high
  branch, which answers with uncertainty. This is an observable topic/replay mismatch, not more
  eligible detail. Later differences include accumulated reply history.

The UI links observations and first textual differences to actual turns. Text difference alone
is not labelled meaningful behaviour. Adaptive interviewing, controlled replay and shared-prefix
forks are explicitly distinguished. Branches can converge; no path-count/embedding-distance claim.

## Verification and limits

The actual bounded study verifies the CLI/Qwen/OpenAI integration. The browser uses the real tiny
local token loop and a deterministic interviewer, explicitly labelled as software fixtures.
It covers profile selection, run/Stop, saved results, comparison, completed-turn forks, keyboard,
reduced motion and 375px layout. `lab-desktop.png` and `lab-phone.png` retain evidence.
Backend tests cover secret/case isolation, budget concurrency/timeout/resume, context bounds,
Stop, interrupted checkpoints, stale events, policy hashes and generated contracts.

Independent code/security/design reviews completed. Fixed interrupted-turn forks, frozen-pilot
resume and duplicate comparison keys. Design follow-ups added turn links and put short run IDs
first for phone selectors. No real-device, screen-reader, long-conversation or clinical validation.
Final gate/CI evidence and revision are recorded in the repository's `PROGRESS.md` and draft PR.

M5 stops here: a usable lab and preserved inconclusive/mixed evidence. No RL, new local model search,
production deployment, old-gate rerun or archived-application revival.
