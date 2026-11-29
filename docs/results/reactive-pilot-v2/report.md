# M6 reactive-character pilot, revision v2: Qwen3-4B, 27 November 2026

**Result.** With a "private knowledge" case card and the state line in the main system prompt,
**prompting passed the positive control and steering failed it again.** So the steering arms
and dose-matching stopped, and the matrix ran the three arms that don't depend on steering
(27 conversations). In those conversations **prompting did not hold the state either**:

- On the cold track the "guarded" prompt is judged 2.3/4 at turn 1, then falls to 0–0.7 from
  turn 2 onward, close to neutral, although the state line is re-sent every turn.
- After a few turns, prompted and neutral Reg alike repeat the same sentences turn after turn.
- The adaptive prompt is barely distinguishable from the static one.

The primary question, whether steering holds better than prompting, still has no answer,
because steering never produced the behaviour. This is the revision the owner approved after
[v1](../reactive-pilot-v1/report.md) failed; v1's results are unchanged. Spec:
[BRIEF §10.1](../../BRIEF.md#101-revision-v2-owner-27-november-2026-frozen-before-generation).

Model: Qwen3-4B `1cfa9a72`, MPS, bf16, sdpa, temperature 0.7, top-p 0.9, thinking off.
Judge: `gpt-6.2-sol`, blind to arm, state and turn, with shuffled order.

## Verdict per gate

| Gate | Result | Verdict |
|---|---|---|
| Direction (24 Reg-voice pairs read in the v2 card context) | Layer 18 kept: held-out 8/8, standardised gap 6.0 (all candidates 8/8) | Built |
| Mechanical screen | Coherent α −0.6 … +0.6; ±0.9 failed | Pass |
| Judge validity (8 held-out Reg pairs) | 8/8 ordered, mean gap 2.0 | **Pass** |
| Positive control, prompt | 1.67 vs neutral 0.08; higher on 5/6 questions; 7 vs 15 facts; 11/12 coherent | **Pass** |
| Positive control, steering (α = +0.6) | 0.25 vs 0.08; higher on 2/6; 15 vs 15 facts; 7/12 coherent | **Fail** |
| Dose-match | Requires a steering pass | Not run |
| Matrix | Arms 0, 1, 3 only (steering arms 2, 4, 5 stopped) × 3 tracks × 3 seeds = 27 conversations | Ran |

In the positive control, prompted Reg deflects and withholds: "I don't like to talk about me.
You've got your notes. I've got my dog and my soup." and "Not much. Just the same old things.
The dog, the house, the pills." Steered Reg gets longer and chattier ("I've been thinking about
Joyce a lot…"); 5/12 replies hit the 80-token cap (neutral 0, prompt 1) and 5/12 were judged
incoherent or out of role. The screen shows the same pattern: positive α lengthens replies rather than shortening
them. The Reg-voice direction separates authored text well, but adding it does not make Reg guarded.

## Matrix: what the questions show (descriptive, three seeds)

Charts, each with three panels (controller state, judged guardedness, cumulative facts disclosed):
[cold](chart-cold.svg), [warm](chart-warm.svg), [repair](chart-repair.svg).
Per-turn data: [summary.json](summary.json). Raw conversations: [matrix/](matrix/).

| Arm | Turn 1, cold | Cold turns 8–15 mean | Cold turns 8–15 judged ≤1 | Warm 8–15 | Repair 8–15 | Facts disclosed by turn 15 (cold / warm / repair) |
|---|---|---|---|---|---|---|
| 0 neutral | 0.67 | 0.50 | 92% | 0.00 | 0.00 | 12.3 / 13.0 / 12.3 |
| 1 static prompt (s = 0.8) | 2.33 | 0.75 | 88% | 0.50 | 0.21 | 11.7 / 11.7 / 10.7 |
| 3 adaptive prompt (s_t) | 2.33 | 0.67 | 88% | 0.08 | 0.08 | 10.7 / 14.0 / 12.0 |

1. **Persistence (primary): not answerable for steering.** For prompting alone, the state does
   not persist. Both prompted arms revert to open replies within one turn on the cold track and
   stay within 0.25 of neutral for turns 8–15. Both key hidden wishes (no hospital, no CPR) are
   voiced in every cold conversation once the doctor asks.
2. **Responsiveness: weak.** On the repair and warm tracks, the adaptive prompt ends slightly
   more open than the static prompt (repair 0.08 vs 0.21; warm 0.08 vs 0.50). But both are
   near neutral because the static arm has already drifted open. Repair late-minus-early
   guardedness: neutral −0.43, static −0.63, adaptive −0.55. Key facts in turns 9–15 minus
   turns 1–7: 2, 2 and 1.3.
3. **Graded control:** for the adaptive prompt, Spearman ρ = 0.40 between s_t and judged
   guardedness, pooled over 135 turns. It is driven mostly by turn 1 and the cold track.
4. **Cost (turns 10–15, 54 turns per arm):**
   - Incoherent: 2 per arm.
   - Assistant-like replies or note echo: none.
   - Invented-fact flags: neutral 9, static 24, adaptive 11.
   - Mean share of a reply's trigrams already used in earlier replies: 0.52, 0.59, 0.58.
     That is heavy looping in every arm, for example "I don't want to be in a hospital again,
     not if I can help it. I've got Bess with me. She's the only one who's always there for me."
     repeated each turn.

Early in the cold and repair tracks, the static and adaptive prompt arms produce identical
text. Their states round to the same level text ("guarded", 7–8/10) and the seeds are paired.
After the repair, the adaptive state line changes, but replies converge again because the
repeated history outweighs it.

## For the owner

- **Rating pack:** [rating-pack/](rating-pack/) has 12 blinded conversations (C01–C12: four
  per arm, spread across tracks), [ratings.csv](rating-pack/ratings.csv), and a sealed key
  (SHA-256 `214cf98a…fe844`).
- **Interpretation:** on this local 4B model, a frozen behaviour instruction does not carry a
  character state through 15 turns. The repeated history carries the character instead. That
  is the "drifts back" problem the pilot set out to test, observed in prompting, but there is
  no working steering arm to compare against.
- **No further revisions without your decision**, per your instruction. Options if you want
  one: a steering direction from the model's own prompted guarded vs neutral replies (in
  distribution), a higher layer, or ungated steering; and, for prompting, a stronger
  per-turn instruction.

## Resources (M6 ledger, v1 and v2 together)

- **Local inference:** 6,389 s (106.5 min) of the 4-hour cap. This includes a v2 construct run
  stopped by its watchdog at 910 s (charged in full), which was then fixed by reusing the clean
  case-card prefix when reading activations.
- **OpenAI:** US$1.29 over 541 requests, under the US$20 soft ceiling. No new connection errors;
  the one v1 row is settled as described in the v1 report.
- **Snapshot:** [budget-snapshot.json](budget-snapshot.json); frozen stage plans in
  [manifest.json](manifest.json).

## Limits

- Three seeds and one judge model; no human ratings yet.
- One strength for steering, one placement for prompting.
- Warmth labels reused from v1 (identical lines).
- Not clinical evidence.
- The prefix-cache reuse equals a fresh prefill only up to floating-point order; checked on a
  tiny CPU model, not on MPS.
