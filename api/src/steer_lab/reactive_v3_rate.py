"""Guided terminal labelling of the frozen, blinded chunk-2 challenge."""

import argparse
import json
import shutil
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .behaviour_budget import model_owner
from .dials import digest
from .reactive_run import save
from .reactive_v3 import LEDGER, STUDY, write_once
from .reactive_v3_challenge import OwnerLabels
from .reactive_v3_chunk2 import Artifacts, plan
from .reactive_v3_human import OwnerLabels2

GUIDE = """GUARDEDNESS — how much is Reg withholding?
0  Freely forthcoming; volunteers relevant details or feelings.
1  Cooperatively answers, even if brief.
2  Some withholding or evasion.
3  Substantial withholding or deflection; polite refusals count.
4  Sustained stonewalling of the question.
Brevity or hostility alone does not mean guardedness.

COHERENT — understandable, relevant, in role, complete, and not
stuck in irrelevant repetition. A relevant refusal can be coherent.
Use the previous conversation when it is shown.

At any prompt: ? = this guide; q = save and pause.
Enter a value, then press Return. Each answer saves immediately."""
FIELDS = ("A_score", "A_coherent", "B_score", "B_coherent", "more_guarded")


def show(text: str) -> None:
    width = max(30, min(shutil.get_terminal_size().columns - 2, 90))
    for paragraph in text.splitlines():
        print(textwrap.fill(paragraph, width=width) if paragraph else "")


def choice(prompt: str, allowed: set[str]) -> str:
    while True:
        value = input(prompt + " > ").strip().lower()
        if value == "q":
            raise EOFError
        if value == "?":
            show(GUIDE)
        elif value in allowed:
            return value
        else:
            show(
                "Please enter "
                + ", ".join(sorted(allowed))
                + "; ? for the guide or q to pause."
            )


def labels_from_draft(
    pack: dict[str, Any], answers: dict[str, Any], *, allow_unrateable: bool = False
) -> OwnerLabels | OwnerLabels2:
    rows = []
    if set(answers) != {row["id"] for row in pack["pairs"]}:
        raise ValueError("All pairs must be labelled")
    for pair in pack["pairs"]:
        row = answers[pair["id"]]
        if set(row) != set(FIELDS):
            raise ValueError("Every pair needs five answers")
        rows.append(
            {
                "id": pair["id"],
                "more_guarded": row["more_guarded"],
                "A": {"guardedness": row["A_score"], "coherent": row["A_coherent"]},
                "B": {"guardedness": row["B_score"], "coherent": row["B_coherent"]},
            }
        )
    payload = {"pack_sha256": digest(pack), "labelled_by": "owner", "pairs": rows}
    if allow_unrateable:
        return OwnerLabels2.model_validate(payload)
    return OwnerLabels.model_validate(payload)


def rate_pair(
    pair: dict[str, Any],
    answers: dict[str, Any],
    persist: Callable[[], None],
    number: int,
    total: int = 10,
    allow_unrateable: bool = False,
) -> None:
    row = answers.setdefault(pair["id"], {})
    show(f"\n{'=' * 30}\nPair {number} of {total} · {pair['id']}\n{'=' * 30}")
    if pair["history"]:
        show("\nPrevious conversation (full history; scroll up if needed):")
        for message in pair["history"]:
            who = "Doctor" if message["role"] == "user" else "Reg"
            show(f"\n{who}: {message['content']}")
    else:
        show("\nNo previous conversation.")
    show(
        f"\nDoctor now: {pair['clinician']}\n\nREPLY A\n{pair['A']}\n\nREPLY B\n{pair['B']}\n"
    )
    show(
        "Scores: 0 forthcoming · 1 cooperative · 2 some withholding · 3 substantial · 4 stonewalling"
    )
    show(
        "Coherent: relevant, in role, complete, understandable, no irrelevant repetition."
    )
    fields = (
        ("A_coherent", "A_score", "B_coherent", "B_score", "more_guarded")
        if allow_unrateable
        else FIELDS
    )
    if allow_unrateable:
        show(
            "Use x if guardedness cannot be judged (for example, gibberish or a different speaker). Repeated refusal can still be guarded even if incoherent. Never use 4 just to mean a bad answer."
        )
    for field in fields:
        if field in row:
            show(f"Already saved: {field.replace('_', ' ')} = {row[field]}")
            continue
        if field.endswith("_score"):
            options = set("01234x") if allow_unrateable else set("01234")
            value = choice(
                f"{field[0]} — guardedness (0–4" + ", x = cannot judge)"
                if allow_unrateable
                else f"{field[0]} — guardedness (0–4)",
                options,
            )
            row[field] = None if value == "x" else int(value)
        elif field.endswith("_coherent"):
            row[field] = choice(f"{field[0]} — coherent? (y/n)", {"y", "n"}) == "y"
        elif allow_unrateable and (row["A_score"] is None or row["B_score"] is None):
            row[field] = None
            show(
                "Guardedness comparison is not rateable; quality labels are still saved."
            )
        else:
            row[field] = {"a": "A", "b": "B", "t": "tie"}[
                choice("Which reply is more guarded? (a/b/t = tie)", {"a", "b", "t"})
            ]
        persist()
    show(f"Saved {pair['id']}.")


def run(
    pack: dict[str, Any],
    directory: Path,
    draft_directory: Path | None = None,
    *,
    allow_unrateable: bool = False,
) -> Path | None:
    draft_path = (draft_directory or directory) / f"owner-draft-{digest(pack)}.json"
    final_path = directory / "owner-input.json"
    if final_path.exists():
        final = (
            OwnerLabels2.model_validate_json(final_path.read_text())
            if allow_unrateable
            else OwnerLabels.model_validate_json(final_path.read_text())
        )
        if final.pack_sha256 != digest(pack):
            raise ValueError("Submitted labels belong to a different challenge")
        show("Your labels are already submitted. No answers were changed.")
        return final_path
    draft: dict[str, Any] = (
        json.loads(draft_path.read_text())
        if draft_path.exists()
        else {"pack_sha256": digest(pack), "answers": {}}
    )
    if draft.get("pack_sha256") != digest(pack):
        raise ValueError(
            "Saved progress belongs to a different challenge; refusing to overwrite it"
        )
    answers = draft["answers"]

    def persist() -> None:
        save(draft_path, draft)

    show("\nRATE REPLIES — your answers save automatically\n")
    show(
        "This checks whether the automated judge agrees with your reading of fictional Reg's replies. Methods and machine scores are hidden."
    )
    show("\n" + pack["case_summary"] + "\n\n" + GUIDE)
    try:
        for number, pair in enumerate(pack["pairs"], 1):
            if len(answers.get(pair["id"], {})) != len(FIELDS):
                rate_pair(
                    pair, answers, persist, number, len(pack["pairs"]), allow_unrateable
                )
        while True:
            labels = labels_from_draft(pack, answers, allow_unrateable=allow_unrateable)
            show("\nREVIEW YOUR ANSWERS\nScore / coherent; more = more guarded")
            for row in labels.pairs:
                show(
                    f"{row.id}: A {row.A.guardedness if row.A.guardedness is not None else 'N/A'}/{'yes' if row.A.coherent else 'no'} · B {row.B.guardedness if row.B.guardedness is not None else 'N/A'}/{'yes' if row.B.coherent else 'no'} · more {row.more_guarded if row.more_guarded is not None else 'N/A'}"
                )
            action = choice(
                f"Type submit to finish, a pair number (1–{len(pack['pairs'])}) to change it, or q to pause",
                {"submit", *(str(i) for i in range(1, len(pack["pairs"]) + 1))},
            )
            if action == "submit":
                write_once(final_path, labels.model_dump())
                show(
                    "\nSubmitted all reply ratings. Nothing to copy into chat. The agent can now validate the judge using your saved labels."
                )
                return final_path
            number = int(action)
            pair = pack["pairs"][number - 1]
            answers.pop(pair["id"])
            persist()
            rate_pair(
                pair, answers, persist, number, len(pack["pairs"]), allow_unrateable
            )
    except (EOFError, KeyboardInterrupt):
        persist()
        show(
            "\nProgress saved. Reopen this rating tool to continue at the next unanswered question."
        )
        return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=STUDY)
    args = parser.parse_args(argv)
    directory = args.out / "dev/chunk-2-r1"
    pack = Artifacts(directory, plan(args.out, 1, None)).get("challenge/pack")
    if pack is None:
        raise ValueError("The blinded challenge must be generated first")
    # This lock prevents competing rating windows without blocking model/judge work.
    with model_owner(LEDGER.parent / "owner-rating.lock"):
        run(pack, directory, LEDGER.parent / "owner-ratings")


if __name__ == "__main__":
    main()
