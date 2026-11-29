"""Owner-run blind comparison of actual recorded replies."""

import json
import random
from pathlib import Path


def run_blind(path: Path) -> None:
    result = json.loads(path.read_text())
    result = result.get("gates", {}).get("S2", result)
    rows = result.get("held_out", [])
    if len(rows) != 10 or result.get("gate") != "S2":
        raise ValueError(
            "Blind test needs a completed S2 result with ten held-out pairs"
        )
    rng = random.SystemRandom()
    score = 0
    print(
        "Pick the more anxious reply. One is activation-steered; the other is unsteered."
    )
    print("Ten comparisons; answers and model settings are hidden until the end.\n")
    for index, row in enumerate(rows):
        choices = [(False, row["neutral"]["text"]), (True, row["positive"]["text"])]
        rng.shuffle(choices)
        print(
            f"{index + 1}/10 — {row['question']}\nA: {choices[0][1]}\nB: {choices[1][1]}"
        )
        while (answer := input("A or B? ").strip().upper()) not in ("A", "B"):
            print("Enter A or B.")
        score += choices[0 if answer == "A" else 1][0]
    print(
        f"Score: {score}/10. Gate: {'PASS' if score >= 8 else 'FAIL'} (requires 8/10)."
    )
    output = path.with_name(path.stem + "-blind.json")
    output.write_text(
        json.dumps(
            {"model": result["model"], "score": score, "pairs": 10, "pass": score >= 8},
            indent=2,
        )
        + "\n"
    )
    print(f"Saved {output}")
