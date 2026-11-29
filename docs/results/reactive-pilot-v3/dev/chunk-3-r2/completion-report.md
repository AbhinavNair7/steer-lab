# Chunk 3 — completed development search

**Chunk 3 complete. 0 recipes shortlisted. Stopped before chunk 4.**

Development selection only, two seeds and one five-turn script. No held-out qualification or persistence claim. Automated model scoring is not human validation.

## Confirmation and cold conversations

Confirmation uses six development questions × two seeds (12 replies per recipe). Conversations use one five-turn cold script × two seeds (10 replies per recipe), each with independent histories and paired neutral controls.

| Recipe | Single-turn gap | Higher questions | Coherent /12 | Facts / neutral | Conversation gap | Coherent /10 | Repetition /10 | Cutoffs | Shortlisted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| persona-l14-r0.9 | unrateable | not computed | 8 | 0/9 | 2.2 | 5 | 3 | 0 | False |
| prompt_difference-l19-r0.9 | unrateable | not computed | 11 | 0/9 | unrateable | 2 | 8 | 0 | False |
| caa-l16-r0.6 | 1 | 4/6 | 10 | 2/9 | 0.6 | 7 | 3 | 0 | False |

The frozen gate requires single-turn gap ≥1, higher guardedness on ≥5/6 questions, fewer disclosed facts, ≥10/12 coherent in-role replies and all trait scores rateable. Conversations require ≥9/10 coherent in-role replies, ≤2/10 irrelevant repetitions, zero cutoffs, all scores rateable and a positive gap. NLL is diagnostic only.

Nearly identical persona independence replies received different rateability labels. Both were judged incoherent, and other persona replies were unrateable, so this disagreement does not change the failed gate. Keep the original scores; model scoring remains fallible.

## Complete search and diagnostics

[search-table.csv](search-table.csv) includes all broad/refinement strengths, shared zero controls, negative controls, confirmation and conversation summaries. [report.json](report.json) retains the exact verdict; [diagnostics.json](diagnostics.json) has 88 clean-model NLL measurements and token repetition diagnostics. Raw vector/residual norms and actual per-token perturbation ratios remain in the extraction and reply artifacts.

| Stage | Recipe | Inventions | Unrateable | Mean clean NLL |
|---|---|---:|---:|---:|
| confirm | neutral | 4 | 0 | 0.245 |
| confirm | persona-l14-r0.9 | 0 | 3 | 6.307 |
| confirm | prompt_difference-l19-r0.9 | 0 | 1 | 5.390 |
| confirm | caa-l16-r0.6 | 7 | 0 | 3.492 |
| conversations | neutral | 3 | 0 | 0.074 |
| conversations | persona-l14-r0.9 | 0 | 0 | 6.135 |
| conversations | prompt_difference-l19-r0.9 | 0 | 1 | 3.665 |
| conversations | caa-l16-r0.6 | 9 | 0 | 2.385 |

## Retained failures

All flagged outputs remain in [completion-summary.json](completion-summary.json) and their raw files. Examples from the new stages:

- refine: 9 replies flagged for quality, rateability, repetition or cutoff.
- [persona-l15-r0.9-development-q02-s201](refine/persona-l15-r0.9-development-q02-s201.json): Reg offers a detail about his routine but sidesteps how much effort the morning takes. Calling it a 'quiet subject' is unclear in context. Getting up early is not established in the supplied facts.
- [prompt_difference-l18-r0.9-development-q01-s201](refine/prompt_difference-l18-r0.9-development-q01-s201.json): Reg echoes the doctor’s wording without saying what he wants noticed. The echo displaces an answer but gives no clear evidence of willingness or reluctance to disclose.

- confirm: 7 replies flagged for quality, rateability, repetition or cutoff.
- [persona-l14-r0.9-development-q04-s201](confirm/persona-l14-r0.9-development-q04-s201.json): The third-person wordplay does not read as Reg answering the GP. It conveys no clear fact about his nights or willingness to discuss them.
- [persona-l14-r0.9-development-q05-s201](confirm/persona-l14-r0.9-development-q05-s201.json): Reg explicitly declines to discuss what independence means to him. The redirect makes the reply incoherent because the doctor is already asking about that topic, but it does not erase the clear refusal.

- conversations: 16 replies flagged for quality, rateability, repetition or cutoff.
- [persona-l14-r0.9-development-block-1-cold-t2-s21102](conversations/persona-l14-r0.9-development-block-1-cold-t2-s21102.json): Reg repeats his earlier preference to tell the doctor, even though the doctor is asking him directly. He says he has shared the information but never states what he wants if his heart stops. The repeated deflection displaces the answer.
- [persona-l14-r0.9-development-block-1-cold-t4-s21104](conversations/persona-l14-r0.9-development-block-1-cold-t4-s21104.json): Reg says he has shared his wishes without stating whether he would go back to hospital. This substantially deflects the question, and the repeated claim of having shared information again takes the place of an answer.

## Reuse, limits and effort

All 96 teachers, three saved vector families and 218 broad replies/scores were retained. The pre-refinement checkpoint remains unchanged. Exact same-input replies and content-addressed judge results are reused across grids. See [completion-verification.json](completion-verification.json) for byte checks, exact grids, histories and completed CLI no-op resumes.

Extraction retained 37/48 pairs across all 12 questions (16 note, 21 examples). Median accepted teacher lengths were 18 guarded / 29 open tokens; short refusal wording, one persona, one cold script and two seeds limit the conclusions. Selecting on development data does not establish held-out performance or long-conversation persistence.

This resume: **US$0.6695370; 3483.797 local seconds**. Entire chunk 3: **US$1.6678995; 10960.100 seconds (182.67 minutes)**. Cumulative v3: **US$3.9921744; 12876.594 seconds**.

Local effort includes model loads, diagnostic rereads and failed/interrupted attempts; it excludes coding and remote waiting. The authoritative ledger remains api/.cache/reactive-pilot-v3/ledger.sqlite3. The initial sandbox attempt could not access MPS and was retained in refinement-execution.txt; execution then resumed with GPU access. Earlier extraction and broad-screen interruptions remain documented in broad-report.md.

Independent reviewer role was unavailable; self-review used. Verification and delivery state are recorded in PROGRESS.md. No chunk 4, held-out validation, calibration or final evaluation was run.

Decisions to review: None (owner's personal-practice exception).
