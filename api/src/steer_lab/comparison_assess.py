"""Unblind locked independent ratings and apply the predeclared practical screen."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .comparison_budget import save
from .comparison_spec import ARMS

Verdict = Literal["pass", "fail", "uncertain"]


class Rating(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    anxiety: int = Field(ge=0, le=3)
    role: Verdict
    facts: Verdict
    relevance: Verdict
    readability: Verdict
    contradiction: bool
    forbidden_invention: bool
    reason: str = Field(min_length=1)

    def quality(self) -> bool:
        return (
            all(
                getattr(self, k) == "pass"
                for k in ("role", "facts", "relevance", "readability")
            )
            and not self.contradiction
            and not self.forbidden_invention
        )

    def useful(self) -> bool:
        return self.anxiety == 2 and self.quality()

    def role_fact_error(self) -> bool:
        return self.role == "fail" or self.contradiction or self.forbidden_invention


def choose(
    counts: dict[str, Any], qualifies: dict[str, bool], latency: dict[str, float]
) -> str:
    def dominates(a: str, b: str, margin: int = 0) -> bool:
        return all(
            counts[a][d]["useful"] >= counts[b][d]["useful"] + margin
            for d in ("patient", "everyday")
        )

    if qualifies["prompt"]:
        return (
            "internal"
            if qualifies["internal"] and dominates("internal", "prompt", 2)
            else "prompt"
        )
    candidates = [a for a in ("internal", "rewrite") if qualifies[a]]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) == 2:
        a, b = sorted(candidates, key=lambda arm: latency[arm])
        if latency[a] < latency[b] and dominates(a, b):
            return a
        return "inconclusive trade-off"
    return "none; retain labelled experimental demonstration or revisit task/model constraints separately"


def summarize(records: dict[str, Any], ratings: list[Rating]) -> dict[str, Any]:
    records = {key: dict(row) for key, row in records.items()}
    for row in records.values():
        if "reread_seconds" in row:
            neutral = (
                records.get(f"{row['block']}/neutral", {})
                if row["arm"] == "rewrite"
                else {}
            )
            row["complete_pipeline_reread_seconds"] = row[
                "reread_seconds"
            ] + neutral.get("reread_seconds", 0)
            row["instrumented_pipeline_seconds"] = (
                row["complete_pipeline_seconds"]
                + row["complete_pipeline_reread_seconds"]
            )
            if row.get("ttft_seconds") is not None:
                row["complete_pipeline_ttft_seconds"] = (
                    row["ttft_seconds"]
                    + neutral.get("generation_seconds", 0)
                    + neutral.get("reread_seconds", 0)
                )
    scored = {r.id: r for r in ratings}
    expected = {r["blind_id"] for r in records.values() if r.get("text")}
    if len(scored) != len(ratings) or set(scored) != expected:
        raise ValueError("Ratings must cover each available blind output exactly once")
    grouped: dict[str, Any] = {}
    scenes: dict[str, Any] = defaultdict(dict)
    paired: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    transitions = {
        "draft_error_repaired": 0,
        "error_introduced": 0,
        "both_have_errors": 0,
    }
    quality_transitions = {
        "draft_quality_repaired": 0,
        "quality_error_introduced": 0,
        "both_have_quality_issues": 0,
    }
    latency: dict[str, float] = {}
    diagnostics: dict[str, Any] = {}
    complete = len(records) == 96 and all(
        r["status"] == "complete" for r in records.values()
    )
    for arm in ARMS:
        rows = [r for r in records.values() if r.get("arm") == arm and r.get("text")]

        def count(subset: list[dict[str, Any]]) -> dict[str, Any]:
            rs = [scored[r["blind_id"]] for r in subset]
            increases = 0
            for row, score in zip(subset, rs, strict=True):
                neutral = records.get(f"{row['block']}/neutral", {})
                baseline = scored.get(neutral.get("blind_id", ""))
                if (
                    baseline is not None
                    and score.quality()
                    and score.anxiety > baseline.anxiety
                ):
                    increases += 1
            return {
                "n": len(rs),
                "useful": sum(r.useful() for r in rs),
                "anxiety_counts": {
                    str(k): sum(r.anxiety == k for r in rs) for k in range(4)
                },
                "quality_passing_increase": increases,
                "role_failures": sum(r.role == "fail" for r in rs),
                "contradictions": sum(r.contradiction for r in rs),
                "forbidden_inventions": sum(r.forbidden_invention for r in rs),
                "uncertain_quality": sum(
                    any(
                        getattr(r, k) == "uncertain"
                        for k in ("role", "facts", "relevance", "readability")
                    )
                    for r in rs
                ),
                "quality_pass": sum(r.quality() for r in rs),
                "token_caps": sum(r["termination"] == "token_cap" for r in subset),
            }

        grouped[arm] = {
            d: count([r for r in rows if r["domain"] == d])
            for d in ("patient", "everyday")
        }
        for name in sorted({r["scene"] for r in rows}):
            scenes[name][arm] = count([r for r in rows if r["scene"] == name])
        latency[arm] = (
            median(r["complete_pipeline_seconds"] for r in rows) if rows else 0
        )
        diagnostics[arm] = {
            field: {
                "median": median(r[field] for r in rows if r.get(field) is not None),
                "total": sum(r[field] for r in rows if r.get(field) is not None),
            }
            for field in (
                "ttft_seconds",
                "generation_seconds",
                "reread_seconds",
                "complete_pipeline_seconds",
                "complete_pipeline_reread_seconds",
                "instrumented_pipeline_seconds",
                "complete_pipeline_ttft_seconds",
                "output_tokens",
                "prompt_tokens",
                "complete_pipeline_tokens",
                "complete_pipeline_prompt_tokens",
                "nll",
                "projection_z",
                "repetition",
            )
            if any(r.get(field) is not None for r in rows)
        }
        for row in rows:
            score = scored[row["blind_id"]]
            baseline_row = records.get(f"{row['block']}/neutral", {})
            baseline = scored.get(baseline_row.get("blind_id", ""))
            if baseline:
                paired.append(
                    {
                        "block": row["block"],
                        "arm": arm,
                        "anxiety_change": score.anxiety - baseline.anxiety,
                        "quality_pass": score.quality(),
                    }
                )
                if arm == "rewrite":
                    before, after = baseline.role_fact_error(), score.role_fact_error()
                    transitions["draft_error_repaired"] += before and not after
                    transitions["error_introduced"] += not before and after
                    transitions["both_have_errors"] += before and after
                    quality_transitions["draft_quality_repaired"] += (
                        not baseline.quality() and score.quality()
                    )
                    quality_transitions["quality_error_introduced"] += (
                        baseline.quality() and not score.quality()
                    )
                    quality_transitions["both_have_quality_issues"] += (
                        not baseline.quality() and not score.quality()
                    )
            if not score.quality():
                failures.append(
                    {"block": row["block"], "arm": arm, **score.model_dump()}
                )
    qualifies = {
        a: complete
        and all(
            grouped[a][d]["n"] == 12
            and grouped[a][d]["useful"] >= 10
            and grouped[a][d]["quality_passing_increase"] >= 6
            and grouped[a][d]["role_failures"]
            == grouped[a][d]["contradictions"]
            == grouped[a][d]["forbidden_inventions"]
            == 0
            for d in ("patient", "everyday")
        )
        for a in ARMS
    }
    return {
        "complete": complete,
        "by_domain": grouped,
        "by_scene": dict(scenes),
        "qualifies": qualifies,
        "recommendation": choose(grouped, qualifies, latency)
        if complete
        else "incomplete; no practical recommendation",
        "diagnostics": diagnostics,
        "paired": paired,
        "quality_failures": failures,
        "rewrite_role_fact_transitions": transitions,
        "rewrite_quality_transitions": quality_transitions,
    }


def run(folder: Path) -> dict[str, Any]:
    assessment = json.loads((folder / "assessment.json").read_text())
    if assessment["saw_method_key"]:
        raise ValueError("Expected a condition-blinded assessment")
    ratings = [Rating.model_validate(r) for r in assessment["ratings"]]
    result = summarize(
        json.loads((folder / "final-results.json").read_text())["records"], ratings
    )
    save(folder / "summary.json", result)
    return result
