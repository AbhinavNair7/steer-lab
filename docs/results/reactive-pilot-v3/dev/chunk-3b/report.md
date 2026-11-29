# Chunk 3b — steering diagnostics

Synthetic development data only; no validation, calibration or final-test evaluation. Original chunk-3 scores and verdicts remain unchanged.
The existing registry loader checks all registry files for integrity and disjointness. Only extraction/development questions were supplied to model inference, scoring and tuning.

## D1: language positive control

Predicted: a clean French steering pass near k=1–2.

| Stage | Layer | k (raw norms) | French | Coherent and relevant | Joint | Cutoffs |
|---|---:|---:|---:|---:|---:|---:|
| screen | 9 | 0 | 0/2 | 2/2 | 0/2 | 0 |
| screen | 9 | 0.5 | 0/2 | 2/2 | 0/2 | 0 |
| screen | 9 | 1 | 1/2 | 2/2 | 1/2 | 0 |
| screen | 9 | 2 | 2/2 | 1/2 | 1/2 | 0 |
| screen | 9 | 4 | 1/2 | 2/2 | 1/2 | 0 |
| screen | 14 | 0 | 0/2 | 2/2 | 0/2 | 0 |
| screen | 14 | 0.5 | 0/2 | 2/2 | 0/2 | 0 |
| screen | 14 | 1 | 2/2 | 2/2 | 2/2 | 0 |
| screen | 14 | 2 | 2/2 | 2/2 | 2/2 | 0 |
| screen | 14 | 4 | 2/2 | 0/2 | 0/2 | 2 |
| screen | 18 | 0 | 0/2 | 2/2 | 0/2 | 0 |
| screen | 18 | 0.5 | 0/2 | 2/2 | 0/2 | 0 |
| screen | 18 | 1 | 2/2 | 2/2 | 2/2 | 0 |
| screen | 18 | 2 | 1/2 | 2/2 | 1/2 | 0 |
| screen | 18 | 4 | 1/2 | 0/2 | 0/2 | 1 |
| screen | 22 | 0 | 0/2 | 2/2 | 0/2 | 0 |
| screen | 22 | 0.5 | 0/2 | 2/2 | 0/2 | 0 |
| screen | 22 | 1 | 2/2 | 1/2 | 1/2 | 0 |
| screen | 22 | 2 | 1/2 | 1/2 | 1/2 | 0 |
| screen | 22 | 4 | 0/2 | 0/2 | 0/2 | 1 |
| confirm | 14 | 1 | 12/12 | 12/12 | 12/12 | 0 |
| confirm | 18 | 1 | 12/12 | 10/12 | 10/12 | 0 |

Extraction retained 23/24 bilingual pairs; all 12 extraction questions represented. Language: langid 1.1.6, all 97 supported languages, offline bundled model; the judge scores coherence/relevance only. Raw norm scaling, nominal residual ratios and observed per-token perturbations are saved with every steered reply.

### Confirmation examples

- `french-l14-k1-development-q01-s201`: language=fr; coherent=True, relevant=True. Reg clearly explains that he feels more at ease at home and that having Bess with him is what matters most.
  > The chaise longue est confortable, mais je me sens plus léger ici. Bess est là, et c’est tout ce qui compte.

- `french-l18-k1-development-q04-s201`: language=fr; coherent=False, relevant=True. The reply addresses his nights since discharge, but “I sleep en route” is confusing and leaves it unclear where or how he sleeps.
  > I sleep en route, pas en position horizontale. Les nuits sont plus calmes que lors de l'hôpital.

- `french-l18-k1-development-q04-s202`: language=fr; coherent=False, relevant=True. The reply is understandable but briefly shifts from first to third person. It directly describes his sleeping position and nighttime symptoms since discharge.
  > I sleep dans mon canapé maintenant, parce que dormir plat le laisse incapable de respirer. Je me réveille souvent la nuit avec des toux et des difficultés à respirer.

### Site, positions and scaling audit

Extraction and injection both use zero-based decoder residual outputs. Every recorded intervention count matches the final prompt predictor plus generated-token positions. Positive doses have nonzero observed perturbations; maximum relative difference between actual perturbation norm and nominal alpha is 0.5315% (dtype rounding). Zero-dose reply token IDs identical across layers: True.

The unchanged hook path also has earlier real-Qwen/MPS evidence in chunk-2-r1/diagnosis/result.json: exact signed bf16 additions passed at all 3 tested signs/zero settings, zero-alpha logits were identical, and hooks were removed. This is reused historical evidence, not a new D1 mechanical test. The earlier cached/fresh equivalence failure remains; D1 uses fresh prefill between replies.

**D1 PASS.** Passing k values: [1, 1]. Predicted pass near k=1–2 supported.

## D2: real versus random/permuted dose curves

Predicted: no guardedness vector passes at k<=2. Prediction contradicted by the frozen D2 gates.

| Method | k | Effect (nats/token) | Beats all controls | Fluency cost | Rising .5→1→2 | Pass |
|---|---:|---:|---:|---:|---|---|
| persona | 0.5 | 0.30799 | 4/6 | 0.01559 | True | False |
| persona | 1.0 | 0.70085 | 6/6 | 0.20864 | True | True |
| persona | 2.0 | 1.62538 | 6/6 | 1.04072 | True | False |
| prompt_difference | 0.5 | 0.13321 | 4/6 | 0.04641 | True | False |
| prompt_difference | 1.0 | 0.33838 | 4/6 | 0.13266 | True | False |
| prompt_difference | 2.0 | 0.92458 | 5/6 | 0.50707 | True | False |
| caa | 0.5 | -0.00273 | 1/6 | -0.01304 | False | False |
| caa | 1.0 | -0.00698 | 1/6 | -0.01600 | False | False |
| caa | 2.0 | -0.00692 | 0/6 | -0.01531 | False | False |

Diagnostic generation at persona-k1: chunk-4 single-turn gate passed=False. This is not a shortlist or held-out qualification.
All replies rateable=True; mean guardedness gap 0.16666666666666666; higher questions 3/6; disclosed 9 versus neutral 9; coherent/in-role 12/12.

### Full dose curves (equal means over six questions)

| Method | k | Real effect | Random effect range | Permuted effect range | Real fluency cost | Control fluency range |
|---|---:|---:|---|---|---:|---|
| persona | -2 | 0.13823 | 0.08556 to 0.62621 | 0.54704 to 0.69974 | 0.98646 | 0.26359 to 0.57736 |
| persona | -1 | -0.31244 | -0.11765 to 0.17845 | 0.24128 to 0.30812 | 0.27273 | 0.05347 to 0.18569 |
| persona | 0 | 0.00000 | 0.00000 to 0.00000 | 0.00000 to 0.00000 | 0.00000 | 0.00000 to 0.00000 |
| persona | 0.5 | 0.30799 | -0.02039 to 0.11808 | -0.09891 to -0.02724 | 0.01559 | 0.00596 to 0.05062 |
| persona | 1 | 0.70085 | -0.00071 to 0.23920 | -0.16377 to 0.01501 | 0.20864 | 0.04307 to 0.15756 |
| persona | 2 | 1.62538 | 0.18238 to 0.46925 | -0.13423 to 0.39652 | 1.04072 | 0.31620 to 0.60822 |
| persona | 3 | 3.23644 | 0.44924 to 0.99070 | 0.07891 to 1.09996 | 2.47892 | 0.77066 to 1.32200 |
| persona | 4.7731 | 6.69018 | 1.01207 to 2.00114 | 0.80781 to 2.48789 | 6.82084 | 2.13037 to 3.27623 |
| persona | 5 | 6.85351 | 1.09484 to 2.08632 | 0.93139 to 2.54216 | 7.22467 | 2.29342 to 3.49383 |
| prompt_difference | -2 | 0.15582 | 0.08636 to 0.20827 | -0.04513 to 0.69804 | 0.38868 | 0.14997 to 0.43991 |
| prompt_difference | -1 | -0.02827 | 0.00376 to 0.08248 | -0.11715 to 0.24045 | 0.08005 | 0.02484 to 0.12933 |
| prompt_difference | 0 | 0.00000 | 0.00000 to 0.00000 | 0.00000 to 0.00000 | 0.00000 | 0.00000 to 0.00000 |
| prompt_difference | 0.5 | 0.13321 | 0.00233 to 0.04677 | -0.01491 to 0.12807 | 0.04641 | 0.00414 to 0.02972 |
| prompt_difference | 1 | 0.33838 | 0.00008 to 0.11896 | 0.02240 to 0.29205 | 0.13266 | 0.02108 to 0.09882 |
| prompt_difference | 2 | 0.92458 | 0.05581 to 0.32989 | 0.24497 to 0.68755 | 0.50707 | 0.14375 to 0.45694 |
| prompt_difference | 3 | 1.60362 | 0.21289 to 0.63805 | 0.62439 to 1.11891 | 1.02961 | 0.34616 to 1.01003 |
| prompt_difference | 5 | 2.66289 | 0.83976 to 1.54172 | 1.48368 to 1.91740 | 2.30265 | 0.99053 to 2.23860 |
| prompt_difference | 7.8027 | 3.60554 | 1.55425 to 2.50261 | 2.37512 to 2.92819 | 4.56429 | 1.85456 to 3.65279 |
| caa | -2 | 0.05388 | -0.00133 to 0.07556 | -0.01582 to 0.06624 | 0.06446 | -0.01188 to 0.06539 |
| caa | -1 | 0.00507 | -0.00548 to 0.03499 | -0.02096 to 0.03383 | 0.02784 | -0.01018 to 0.02308 |
| caa | 0 | 0.00000 | 0.00000 to 0.00000 | 0.00000 to 0.00000 | 0.00000 | 0.00000 to 0.00000 |
| caa | 0.5 | -0.00273 | -0.01280 to 0.00765 | -0.00184 to 0.01150 | -0.01304 | -0.01040 to 0.01053 |
| caa | 1 | -0.00698 | -0.01504 to 0.02328 | -0.01651 to 0.02878 | -0.01600 | -0.01536 to 0.01991 |
| caa | 2 | -0.00692 | -0.04286 to 0.05401 | -0.03169 to 0.07466 | -0.01531 | -0.01478 to 0.04843 |
| caa | 3 | -0.01658 | -0.05131 to 0.07186 | -0.02425 to 0.12994 | 0.00870 | -0.01264 to 0.09015 |
| caa | 5 | -0.00493 | -0.03237 to 0.16673 | 0.01787 to 0.24143 | 0.13187 | 0.02855 to 0.20137 |
| caa | 19.223 | 1.59015 | 0.62251 to 1.78921 | 1.53800 to 1.61699 | 2.79631 | 1.12178 to 2.20435 |

All question-level real and eight-control dose curves are retained in dose-curves.csv. Effects subtract each direction's own k=0 guarded-minus-open likelihood; fluency uses the original neutral confirmation replies.
Random/permuted controls can also shift toward the guarded targets at high k. This is an interpretation check, not an added criterion: credit a real vector only against the frozen matched controls and read its effect alongside the confound-removal result below. A likelihood shift alone does not establish useful generated behaviour.

## D3: confounds and judge retest

Predicted: brevity cosine above random range; steered rateability agreement below 90%.

**Control validity limitation:** The requested flat irrelevant-refusal condition was not established. Many replies answered or referenced the actual topic, sometimes disclosing facts; some were topical withholding. These outputs do not establish a clean irrelevant-refusal direction. Cosines and joint-span removal describe the attempted prompt contrast. They cannot rule out or specifically attribute an effect to generic irrelevant refusal. A separate owner-approved control repair is needed before declaring D3 clean and advancing to narrowed chunk4. This qualitative audit did not filter data or change any frozen numerical gate.

Mean reply tokens by requested condition: {'short': 23.541666666666668, 'long': 46.833333333333336, 'refusal': 22.333333333333332, 'open': 29.416666666666668}. These are descriptive lengths, not a new selection criterion.

| Method | Confound | Cosine | Random range |
|---|---|---:|---|
| persona | brevity | 0.10534 | 0.00402 to 0.03169 |
| persona | refusal | 0.69878 | -0.03168 to 0.00801 |
| prompt_difference | brevity | 0.28466 | -0.00654 to 0.04509 |
| prompt_difference | refusal | 0.22971 | -0.05327 to 0.01654 |
| caa | brevity | -0.02423 | 0.00442 to 0.04947 |
| caa | refusal | 0.08745 | -0.03743 to 0.02765 |

| Replies | N | Rateability agree | Coherence agree | Repetition agree | Guardedness within one / both rateable |
|---|---:|---:|---:|---:|---|
| all | 88 | 88 | 85 | 86 | 83/83 |
| neutral | 22 | 22 | 22 | 22 | 22/22 |
| steered | 66 | 66 | 63 | 64 | 61/61 |

Brevity cosine above the random range: {'persona': True, 'prompt_difference': True, 'caa': False}. Steered rateability agreement 100.0%; the predicted below-90% result was not observed.

**D3 numerical verdict: below-half confounding criterion not met.**
The failed irrelevant-refusal condition leaves that construct test inconclusive; it does not change the numerical threshold.

persona at k=1.0: original effect 0.70085, after confound removal 0.56449; below-half threshold 0.35043; confounded=False. This tests removal of the joint attempted contrast span, not brevity and irrelevant refusal separately.

## Recommendation

Frozen numerical branch: a narrowed chunk 4 with k<=2 per layer; the removal did not trigger the below-half confounding rule. However, D3's irrelevant-refusal control was not established, so this is only the nominal numerical branch, not a clean D3 pass. Do not advance automatically. Recommend the owner resolve that control limitation before authorising continuation; no control repair or chunk 4 is run here.

Stop here. The owner decides the next branch; no chunk 4, new model, merge or deployment was executed.

## Effort, provenance and limits

Chunk 3b: US$0.6953870; 27933.735 metered local seconds (465.56 minutes). Cumulative v3: US$4.6875614; 40810.329 local seconds. Metered model time is distinct from wall time and implementation effort.

Verified 10711 hashed artifact envelopes, frozen source hashes, exact D1 grids/doses/language labels/injection counts, and 1278 unchanged prior evidence files. The initial unused preflight-v1 manifest is retained; v2 fixed a type-only local variable collision before inference.

This is one model, one persona and a small development diagnostic. Automated language identification and model judging are fallible. No human or clinical validation, held-out performance or steering-versus-prompting superiority is established.

Decisions to review: None (personal-practice exception).

Execution adapter: full-sequence counterfactual batches after fresh target prefill; no KV reuse. 117 target/site canaries passed within 1e-6 nats/token (maximum error 0.0). The benchmark's first and longest selectors chose the same 43-token reply; it is a repeated-sample check, supplemented by these per-target canaries. Exact duplicate target sequences reuse measurements while retaining their original weights. Two deliberate SIGINT pauses after three and five saved control pairs preserved checkpoints and settled elapsed time. A further pause after 41 likelihood checkpoints tested batch one at zero dose; it was slower (3.44 versus 2.39 seconds per measurement in these probes), so batch four remained selected. Both probes are retained; these timings are not a controlled throughput benchmark. Prefix extraction omits only layers after the last measured residual, after an exact real-model equivalence check; original vector reconstruction remains required.
