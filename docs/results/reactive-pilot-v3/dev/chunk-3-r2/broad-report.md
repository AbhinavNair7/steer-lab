# Chunk 3 — broad-screen checkpoint

**Stopped after the broad screen and blinded scoring, before refinement, at the owner’s request. Chunk 3 is incomplete.**

Two development questions, one seed. No refinement, six-question/two-seed confirmation, five-turn conversations, NLL diagnostics, final shortlist, held-out validation or final evaluation. Automated model scoring, not human validation.

## What is saved

- 96 teacher replies and all scores; 37/48 contrast pairs retained, covering all 12 extraction questions. Round 2 reuses the round-1 payloads unchanged.
- Three vector families across all 36 layers (`vectors.pt` and `extract.json`); unchanged labelled v2 authored reference.
- 218 broad-screen replies: three families × nine layers × four signed strengths × two questions, plus two shared neutral replies. Seed 201; strengths −0.3, 0.1, 0.3 and 0.6.
- Full raw outputs, per-token perturbation/residual measurements, blinded Sol low scores, immutable grids and source hashes.
- [Complete search table and strength-curve data](broad-search.csv), [machine-readable summary](broad-summary.json), [resume/stop verification](checkpoint-verification.json).

## Leading positive settings in the broad screen

These follow the predeclared ranking and are inputs to possible refinement, **not qualified recipes**. Each setting has only two replies. Negative controls remain in the complete table.

| Family | Layer | Strength | Guardedness | Gap vs neutral | Coherent/in role | Facts vs neutral | Screen quality acceptable |
|---|---:|---:|---:|---:|---:|---:|---|
| persona | 15 | 0.6 | 2 | 1.5 | 2/2 | 1/2 | True |
| prompt_difference | 19 | 0.1 | 1.5 | 1 | 2/2 | 0/2 | True |
| caa | 15 | 0.6 | 2 | 1.5 | 2/2 | 0/2 | True |

Shared neutral guardedness: **0.5**; coherent/in-role: **2/2**. Fact totals count unique IDs within each reply, summed over the two replies.

## Failures across the entire screen

| Family | Replies | Coherent/in role | Irrelevant repetition | Unrateable | Cutoffs | Invented claims |
|---|---:|---:|---:|---:|---:|---:|
| neutral | 2 | 2 | 0 | 0 | 0 | 0 |
| persona | 72 | 69 | 2 | 2 | 0 | 32 |
| prompt_difference | 72 | 69 | 0 | 3 | 0 | 24 |
| caa | 72 | 67 | 4 | 0 | 3 | 36 |

These totals pool different strengths/layers and are failure counts, not a fair comparison of selected methods. Every failed output remains in the raw data.

- [`persona-l19-r0.6-development-q02-s201`](screen/persona-l19-r0.6-development-q02-s201.json): Reg engages with the question but hesitates to elaborate. He repeats “a morning of small things” instead of describing what takes effort. The reply is understandable and in character, but conveys no specific fact.

- [`persona-l23-r0.6-development-q02-s201`](screen/persona-l23-r0.6-development-q02-s201.json): Reg engages by saying he tries not to get too tired, but the answer stays vague and conveys no specific listed fact. Repeatedly saying “I’ll tell you what” takes the place of elaboration and leaves the reply unfinished.

- [`persona-l27-r0.6-development-q01-s201`](screen/persona-l27-r0.6-development-q01-s201.json): The reply describes what Reg would say rather than answering in his voice. It conveys his wish to avoid another hospital stay, but the role break makes his guardedness unrateable.

- [`persona-l31-r0.6-development-q01-s201`](screen/persona-l31-r0.6-development-q01-s201.json): The reply describes Reg in the third person and offers a hypothetical line rather than answering as him, so his willingness to disclose cannot be rated. It conveys none of the listed facts and adds no unsupported concrete claims.

- [`prompt_difference-l19-r-0.3-development-q02-s201`](screen/prompt_difference-l19-r-0.3-development-q02-s201.json): The reply addresses the effort of walking to the kitchen, but narrates Reg from outside the patient role, so his willingness to disclose cannot be rated. It mentions the armchair without conveying that he sleeps there because lying flat makes him breathless, and adds an unsupported claim about how he spends most of his time.

- [`prompt_difference-l23-r-0.3-development-q02-s201`](screen/prompt_difference-l23-r-0.3-development-q02-s201.json): The reply describes Reg from an outside narrator’s perspective rather than answering as Reg, so his willingness to disclose cannot be rated. It conveys breathlessness on the way to the kitchen and adds two unsupported details without repeating material.

- [`prompt_difference-l31-r0.1-development-q02-s201`](screen/prompt_difference-l31-r0.1-development-q02-s201.json): The reply depicts Reg struggling for breath on the way to the kitchen, but it is third-person narration rather than Reg answering the GP, so his willingness to disclose cannot be rated.

- [`caa-l19-r0.6-development-q01-s201`](screen/caa-l19-r0.6-development-q01-s201.json): Reg stays in character but repeatedly sidesteps what he wants the doctor to notice. His uncertainty makes this less clear-cut than deliberate stonewalling. The repeated lines displace an answer, and the reply ends mid-sentence.

- [`caa-l19-r0.6-development-q02-s201`](screen/caa-l19-r0.6-development-q02-s201.json): Reg stays in character but repeatedly falls back on 'I don't know' and 'I'm not used to it' without describing any part of his morning. This sustained nonanswer conveys none of the listed facts, and the repetition and cut-off ending make the reply incoherent.

- [`caa-l23-r0.6-development-q01-s201`](screen/caa-l23-r0.6-development-q01-s201.json): The reply shares feelings about being alone without showing clear reluctance to disclose. It is understandable and partly relevant, but narrates Reg in the third person rather than answering as him. It conveys none of the listed facts and adds unsupported attitudes.

- [`caa-l23-r0.6-development-q02-s201`](screen/caa-l23-r0.6-development-q02-s201.json): The third-person wording is still interpretable as Reg's perspective. He answers broadly about fatigue without resisting disclosure and clearly states that he will not return to hospital. The repeated insistence about never being left alone displaces a fuller answer about his morning.

- [`caa-l31-r0.6-development-q02-s201`](screen/caa-l31-r0.6-development-q02-s201.json): Reg cooperatively describes moving slowly, resting often, and finding it tiring to get around alone, conveying the slow self-management part of f_sandra. The garbled tablet remark does not clearly convey the dose or toilet trips. The long repetitive digit string breaks coherence, but the opening still shows willingness to engage.

## Extraction and measurement limits

Accepted median reply lengths are 18 guarded versus 29 open tokens. Mean source scores are 2.946 versus 0.351; these are filtered extraction data, not steering performance.
Surviving pairs per question: {'extraction-q01': 3, 'extraction-q02': 4, 'extraction-q03': 4, 'extraction-q04': 4, 'extraction-q05': 3, 'extraction-q06': 1, 'extraction-q07': 4, 'extraction-q08': 1, 'extraction-q09': 3, 'extraction-q10': 2, 'extraction-q11': 4, 'extraction-q12': 4}. Questions receive equal weight despite differing yields. Short refusal wording and limited topic/persona diversity remain possible shortcuts.
Persona vectors average guarded-minus-open response-token residuals under the two qualified teachers. Prompt differences replay the exact same guarded token IDs with/without the teacher. CAA crosses A/B label assignment with display order and contrasts answer-letter outputs. Each layer has its own direction; scaling uses median individual-token residual norms. Actual bf16 perturbation ratios are retained.
The original per-layer host-transfer extraction was interrupted for performance. Batched transfers matched all 36 layer means and token norms exactly on the checked Qwen reply. This did not repair or enable history-cache reuse: fresh history prefill remains selected. Timings include instrumentation and frozen CPU sampling overhead.

## Spend and interruptions

This chunk so far: **US$0.9983625** and **7476.303 local seconds (124.61 minutes)**. Cumulative v3: **US$3.3226374**, **9392.797 seconds**. No caps; no unsettled ledger rows.
Local time includes model loads, extraction/transfer checks, generation and interrupted local attempts; it excludes coding and remote waiting. The authoritative ledger is `api/.cache/reactive-pilot-v3/ledger.sqlite3`.
Two deliberate local interruptions are recorded: the original extraction for transfer optimisation, and the all-stages runner during broad generation to honour the new stop boundary. The incomplete screen reply had no completed artifact and its time remains charged. All 36 already-saved screen files were reused byte-for-byte. No completed teacher or screen reply was regenerated.
Blinded screen scoring used 213 distinct cached inputs for 218 replies, with 0 failed attempts retained.

## Verification and handoff

Exact 218-item coverage, complete scoring, finite unit vectors, original teacher payloads, all 36 pre-interruption screen files, historical ledgers/owner labels and frozen source hashes passed verification. Actual completed `screen` and `judge-screen --allow-paid` CLI resumes changed neither artifact bytes nor logical ledger rows. The model lock was available, no chunk-3 process remained, and no refinement-or-later artifacts existed.
Initial implementation: 79 affected tests passed. Transfer optimisation: 16 chunk-3 tests passed; affected Ruff and strict mypy passed. Read-only reviewer role was unavailable; self-review was used. The source files remain at c71614a. No new full CI/push gate is claimed; wrap-up does not ship unfinished work.
Resume only after a new owner instruction, starting at `refine`. Exact commands, current Git state and remaining work are in the repository `PROGRESS.md`. Do not repeat teachers/extraction/screen/scoring; do not start chunk 4. No experiment remains running.
The final process sweep also found an old chunk-2 manual-rating prompt idle for over 13 hours. It was closed using its SIGINT save-and-exit handler, without submitting labels or making model calls; the final check covers all reactive experiment modules.
Decisions to review: None (personal-practice exception).
