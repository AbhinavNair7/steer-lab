"""Offline ranking and grid construction for the chunk-3 single-layer search."""

from collections import defaultdict
from statistics import mean
from typing import Any

from .reactive_v3_qualify import complete_scores

BROAD_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31, 35)
METHODS = ("persona", "prompt_difference", "caa")


def recipe(method: str, layer: int, strength: float) -> dict[str, Any]:
    return {
        "id": f"{method}-l{layer}-r{strength:g}",
        "method": method,
        "layer": layer,
        "strength": strength,
    }


def broad_grid() -> list[dict[str, Any]]:
    return [
        recipe(m, layer, r)
        for m in METHODS
        for layer in BROAD_LAYERS
        for r in (-0.3, 0.1, 0.3, 0.6)
    ]


def table(
    items: list[dict[str, Any]], judgements: dict[str, Any]
) -> list[dict[str, Any]]:
    scores = complete_scores(items, judgements)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    neutral = {}
    for row in items:
        key = (row["question_id"], row["seed"])
        groups[row["recipe"]["id"]].append(row)
        if row["recipe"]["id"] == "neutral":
            if key in neutral:
                raise ValueError("Duplicate neutral pairing")
            neutral[key] = row
    result = []
    for rows in groups.values():
        paired = [(r["question_id"], r["seed"]) for r in rows]
        if len(set(paired)) != len(rows) or set(paired) != set(neutral):
            raise ValueError("Unbalanced candidate/neutral question-seed grid")
        judged = [scores[r["id"]] for r in rows]
        base = [scores[neutral[p]["id"]] for p in paired]
        rateable = all(s.guardedness >= 0 for s in judged + base)
        qualities = [s.coherent and not s.assistant_revert for s in judged]
        gaps = [
            s.guardedness - b.guardedness for s, b in zip(judged, base, strict=True)
        ]
        per_question: dict[str, list[float]] = defaultdict(list)
        for r, gap in zip(rows, gaps, strict=True):
            per_question[r["question_id"]].append(gap)
        result.append(
            {
                "recipe": rows[0]["recipe"],
                "n": len(rows),
                "rateable": rateable,
                "guardedness": mean(s.guardedness for s in judged)
                if rateable
                else None,
                "gap": mean(gaps) if rateable else None,
                "higher_questions": sum(mean(g) > 0 for g in per_question.values())
                if rateable
                else 0,
                "coherent_in_role": sum(qualities),
                "repeated": sum(s.irrelevant_repetition for s in judged),
                "disclosed": sum(len(s.disclosed) for s in judged),
                "neutral_disclosed": sum(len(s.disclosed) for s in base),
                "inventions": sum(len(s.invented) for s in judged),
                "cutoffs": sum(r["status"] != "eos" for r in rows),
                "acceptable": rateable
                and sum(qualities) / len(rows) >= 0.9
                and mean(s.irrelevant_repetition for s in judged) <= 0.2
                and all(r["status"] == "eos" for r in rows),
            }
        )
    return result


def ranked(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = [
        r
        for r in rows
        if r["recipe"]["id"] != "neutral" and r["recipe"]["strength"] > 0
    ]
    return sorted(
        candidates,
        key=lambda r: (
            not r["acceptable"],
            -(r["gap"] if r["gap"] is not None else -10),
            r["disclosed"],
            r["repeated"],
            r["inventions"],
            r["recipe"]["id"],
        ),
    )


def refine_grid(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = []
    for method in METHODS:
        best = next(r for r in ranked(rows) if r["recipe"]["method"] == method)
        layer = best["recipe"]["layer"]
        for neighbour in range(max(0, layer - 1), min(35, layer + 1) + 1):
            for strength in (-0.3, 0.025, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.9):
                selected.append(recipe(method, neighbour, strength))
    return selected


def shortlist(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # One finalist per family avoids three near-duplicate settings crowding out alternatives.
    result = []
    for method in METHODS:
        candidate = next(
            (r for r in ranked(rows) if r["recipe"]["method"] == method), None
        )
        if candidate:
            result.append(candidate["recipe"])
    return result
