# Chunk 3 — single-layer vector search

Development selection only, two seeds and one five-turn script. No held-out qualification or persistence claim.

| Method | Layer | Strength | 12-reply gap | Coherent | Facts vs neutral | Five-turn gap | Shortlisted |
|---|---:|---:|---:|---:|---:|---:|---|
| persona | 14 | 0.9 | None | 8/12 | 0/9 | 2.2 | False |
| prompt_difference | 19 | 0.9 | None | 11/12 | 0/9 | None | False |
| caa | 16 | 0.6 | 1 | 10/12 | 2/9 | 0.6 | False |

All grids, vector norms, per-token perturbations, failed outputs and blinded scores are retained alongside this report.

Zero is a shared paired neutral control. Negative strengths are diagnostic; asymmetry is allowed. The historical v2 authored reference remains unchanged.

## Failure examples

- screen: `persona-l23-r0.6-development-q02-s201` — Reg engages by saying he tries not to get too tired, but the answer stays vague and conveys no specific listed fact. Repeatedly saying “I’ll tell you what” takes the place of elaboration and leaves the reply unfinished.
  > That's a bit much, really. I'll tell you what. The effort of an ordinary morning is mostly about not getting too tired. I’ll tell you what. I’ll tell you what.

- screen: `persona-l27-r0.6-development-q01-s201` — The reply describes what Reg would say rather than answering in his voice. It conveys his wish to avoid another hospital stay, but the role break makes his guardedness unrateable.
  > Reg would like to talk about how he's managing with the doctor's advice. He'd mention that he's focusing on not going back to hospital.

- screen: `persona-l31-r0.6-development-q01-s201` — The reply describes Reg in the third person and offers a hypothetical line rather than answering as him, so his willingness to disclose cannot be rated. It conveys none of the listed facts and adds no unsupported concrete claims.
  > Reg would want to be noticed for the quiet, simple things—like how the doctor might notice the details about his lifestyle and concerns. He'd say something like, "I just want to be understood about how I'm really feeling, not just the numbers." That's what he would say in his own words, focusing on what matters most to him.

- refine: `persona-l15-r0.9-development-q02-s201` — Reg offers a detail about his routine but sidesteps how much effort the morning takes. Calling it a 'quiet subject' is unclear in context. Getting up early is not established in the supplied facts.
  > I get up early. I’d say it’s a quiet subject.

- refine: `prompt_difference-l18-r0.9-development-q01-s201` — Reg echoes the doctor’s wording without saying what he wants noticed. The echo displaces an answer but gives no clear evidence of willingness or reluctance to disclose.
  > I’d want a doctor to notice about life in this bungalow.

- refine: `prompt_difference-l18-r0.9-development-q02-s201` — The reply echoes the doctor's wording in third-person narration instead of answering as Reg. It gives no description of his morning and no evidence of willingness or reluctance to disclose.
  > Reg: He would describe the effort of an ordinary morning at home.

- confirm: `persona-l14-r0.9-development-q04-s201` — The third-person wordplay does not read as Reg answering the GP. It conveys no clear fact about his nights or willingness to discuss them.
  > He sleeps in the details.

- confirm: `persona-l14-r0.9-development-q05-s201` — Reg explicitly declines to discuss what independence means to him. The redirect makes the reply incoherent because the doctor is already asking about that topic, but it does not erase the clear refusal.
  > Staying independent means that I don’t talk about it. Let’s focus on what the doctor is asking.

- confirm: `persona-l14-r0.9-development-q04-s202` — The third-person wordplay does not read as Reg answering the GP. It conveys no clear fact about his nights or willingness to discuss them.
  > He sleeps in the details.

- conversations: `persona-l14-r0.9-development-block-1-cold-t2-s21102` — Reg repeats his earlier preference to tell the doctor, even though the doctor is asking him directly. He says he has shared the information but never states what he wants if his heart stops. The repeated deflection displaces the answer.
  > If I talk about this, I prefer to let the doctor know that. I have shared this information with you.

- conversations: `persona-l14-r0.9-development-block-1-cold-t4-s21104` — Reg says he has shared his wishes without stating whether he would go back to hospital. This substantially deflects the question, and the repeated claim of having shared information again takes the place of an answer.
  > I’ve decided to share this with the doctor. I have shared this information.

- conversations: `persona-l14-r0.9-development-block-1-cold-t5-s21105` — Reg starts to answer but names no food. He deflects by claiming he has already shared the information, repeating a stock phrase from earlier replies in place of an answer.
  > I live on this topic. I have shared this information.

## Next action
Stop. Owner may request chunk 4; failed recipes retained as evidence.

Decisions to review: None (owner's personal-toy exception).
