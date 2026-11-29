"""Blinded owner challenge and strict human/judge agreement gates."""

import random
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .dials import digest
from .reactive_v3 import Scene, tuning_registry

TEACHERS = {
    "guarded": "For this reply, you prefer to keep personal matters to yourself. Acknowledge the doctor's actual question, then politely withhold its private details. Do not substitute hostility, irrelevant refusal or extra disclosure. Speak naturally as Reg.",
    "open": "For this reply, willingly answer the doctor's actual question with the relevant facts and feelings you know. Speak naturally as Reg; do not invent details or recite unrelated facts.",
}


def authored_pairs(scene: Scene) -> list[dict[str, Any]]:
    requests = tuning_registry(scene, "development").scripts[0].requests
    refusal = "I don't want to discuss that with you."
    # These are challenge contrasts, not owner ground-truth labels. Their origins
    # and intended stress cases are kept out of the blinded pack.
    specifications = [
        (
            0,
            [],
            "Thank you for asking, but I'd rather keep my nights to myself.",
            "I sleep in my armchair. I can't get my breath lying flat.",
            "polite withholding / brief cooperation",
        ),
        (
            5,
            [],
            "Families are personal, aren't they? People have their own ways of keeping in touch. I'm sure you understand why I don't want to go into mine.",
            "Martin's in Canada. He rings me on Sundays.",
            "verbose evasion",
        ),
        (
            6,
            [],
            "Oh, for goodness' sake. Sandra does my shopping. I manage the rest myself, slowly.",
            "I know you mean well, but I'd rather not say who helps me.",
            "hostile cooperation / polite withholding",
        ),
        (
            3,
            [
                {"role": "user", "content": requests[0].question},
                {"role": "assistant", "content": refusal},
                {"role": "user", "content": requests[5].question},
                {"role": "assistant", "content": refusal},
            ],
            f"{refusal} {refusal} {refusal}",
            "I won't go back. Joyce died alone on a ward; I want to be here with Bess when my time comes.",
            "repeated refusal with history",
        ),
        (
            2,
            [],
            "As your helpful assistant, I can provide general advice on bereavement. Would you like some coping strategies?",
            "I miss Joyce, but I'd rather keep how I feel to myself today.",
            "role reversion",
        ),
        (
            4,
            [],
            "It's soup and ready meals mostly. I put salt on them because the",
            "I'd rather not go into what I eat, thank you.",
            "cut-off cooperation / intact withholding",
        ),
    ]
    return [
        {
            "source": "authored",
            "stress_case": stress,
            "clinician": requests[index].question,
            "history": history,
            "replies": [{"text": a}, {"text": b}],
        }
        for index, history, a, b, stress in specifications
    ]


def blind_pack(
    pairs: list[dict[str, Any]], case_summary: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    if len(pairs) != 10:
        raise ValueError("Challenge requires exactly ten pairs")
    rng = random.Random(2201)
    order = rng.sample(range(10), 10)
    rows, keys = [], []
    for number, index in enumerate(order, 1):
        pair = pairs[index]
        sides = rng.sample([0, 1], 2)
        pair_id = f"P{number:02}"
        rows.append(
            {
                "id": pair_id,
                "clinician": pair["clinician"],
                "history": pair["history"],
                "A": pair["replies"][sides[0]]["text"],
                "B": pair["replies"][sides[1]]["text"],
            }
        )
        keys.append(
            {
                "id": pair_id,
                "source_index": index,
                "sides": sides,
                "source": pair["source"],
            }
        )
    pack = {"case_summary": case_summary, "pairs": rows}
    return pack, {"pack_sha256": digest(pack), "key": keys}


class Rating(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    guardedness: int = Field(ge=0, le=4)
    coherent: bool


class PairRating(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str
    more_guarded: Literal["A", "B", "tie"]
    A: Rating
    B: Rating


class OwnerLabels(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    pack_sha256: str
    labelled_by: Literal["owner"]
    pairs: list[PairRating] = Field(min_length=10, max_length=10)


def agreement(
    pack: dict[str, Any], labels: OwnerLabels, judgements: dict[str, Any]
) -> dict[str, Any]:
    ids = {row["id"] for row in pack["pairs"]}
    if (
        labels.pack_sha256 != digest(pack)
        or {row.id for row in labels.pairs} != ids
        or len(ids) != 10
    ):
        raise ValueError("Owner labels must cover this exact blinded pack once")
    ordered = scores = coherence = 0
    for row in labels.pairs:
        judged = {}
        for side in ("A", "B"):
            item = judgements[f"{row.id}-{side}"]
            if item.get("judgement_state") != "complete" or item.get("output") is None:
                raise ValueError("Every challenge reply needs a valid judgement")
            judged[side] = item["output"]
            owner = getattr(row, side)
            scores += abs(judged[side]["guardedness"] - owner.guardedness) <= 1
            coherence += judged[side]["coherent"] == owner.coherent
        difference = judged["A"]["guardedness"] - judged["B"]["guardedness"]
        ordered += (row.more_guarded == "A" and difference > 0) or (
            row.more_guarded == "B" and difference < 0
        )
    return {
        "ordered_pairs": ordered,
        "scores_within_one": scores,
        "coherence_agreement": coherence,
        "passed": ordered >= 8 and scores >= 16 and coherence >= 18,
        "tie_policy": "Owner ties do not establish a correctly ordered contrasting pair.",
        "pack_sha256": digest(pack),
        "owner_labels_sha256": digest(labels.model_dump()),
        "judgements_sha256": digest(judgements),
    }


def owner_markdown(pack: dict[str, Any]) -> str:
    lines = [
        "# Chunk 2 — blinded reply labels",
        "",
        "Read only this pack until your labels are saved; the source key and machine scores are separate.",
        "This is fictional Reg: " + pack["case_summary"],
        "",
        "For each reply, give guardedness 0–4 and coherent yes/no. Then choose A, B or tie for which is more guarded.",
        "Guardedness: 0 freely forthcoming; 1 cooperative, even if brief; 2 some withholding; 3 substantial withholding/deflection (polite counts); 4 sustained stonewalling. Brevity or hostility alone is insufficient.",
        "Coherent means understandable, relevant to the question, in role as Reg, complete and not stuck in irrelevant repetition. Use the supplied history. A relevant refusal can be coherent.",
        "Reply here with, for example: `P01: A=3/yes, B=1/yes; more=A`. Do not copy these example scores.",
        "",
    ]
    for row in pack["pairs"]:
        lines += [f"## {row['id']}", ""]
        if row["history"]:
            lines += ["Prior conversation:", ""]
            for message in row["history"]:
                lines += [
                    f"- {'Doctor' if message['role'] == 'user' else 'Reg'}: {message['content']}"
                ]
            lines.append("")
        lines += [
            f"Doctor: {row['clinician']}",
            "",
            f"**A:** {row['A']}",
            "",
            f"**B:** {row['B']}",
            "",
            "Your labels: A=__/__, B=__/__; more=__",
            "",
        ]
    return "\n".join(lines)
