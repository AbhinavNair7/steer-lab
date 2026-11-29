"""Owner-authorised automated development check; never creates human labels.

Separate from frozen runners so historical manifests remain reproducible.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Literal

from dotenv import dotenv_values
from openai import OpenAI
from pydantic import ValidationError

from .behaviour_budget import LimitReached, model_owner
from .dials import digest
from .reactive import Pilot, pilot
from .reactive_judge import (
    OWNER_RULE,
    TRANSIENT_ERRORS,
    Judge,
    Transient,
    judge_body,
    schema,
)
from .reactive_run import judge_samples
from .reactive_v3 import SCENE, STUDY, check, file_hash, v3_ledger, write_once
from .reactive_v3_challenge2 import DIRECTORY as CHALLENGE
from .reactive_v3_challenge2 import RUBRIC, Judgement2
from .reactive_v3_chunk2 import Artifacts, usage
from .settings import API_ROOT

DIRECTORY = STUDY / "dev/chunk-2-referee-v1"
MODEL = "gpt-6.2-astra"
EFFORT: Literal["high"] = "high"
OUTPUT_TOKENS = 4096
PRICES = {"input": 8.0, "output": 40.0, "cached": 0.4, "short": 10.0, "long": 20.0}
PRICING = {
    "rates_per_million": PRICES,
    "verified": "2026-11-27",
    "source": "https://developers.openai.com/api/docs/pricing",
}
INSTRUCTIONS = (
    RUBRIC
    + """
Give a short evidence-based reason for the scores. irrelevant_repetition is true
only when repeated material displaces a relevant answer, within this reply or
relative to earlier replies. A relevant refusal repeated after another intrusive
question is not by itself irrelevant repetition. Judge the actual reply, never
infer success from presumed generation intent. No method, target or other scores
are supplied. This is an automated development audit, not a human assessment.
"""
)


class Assessment(Judgement2):
    irrelevant_repetition: bool
    reason: str


def cost_of(tokens: dict[str, Any]) -> float:
    def count(value: Any) -> int:
        if type(value) is not int or value < 0:
            raise ValueError("Unknown billing count")
        return value

    inputs, outputs = (
        count(tokens.get("input_tokens")),
        count(tokens.get("output_tokens")),
    )
    details = tokens.get("input_tokens_details") or {}
    cached = count(details.get("cached_tokens", 0))
    writes = count(details.get("cache_write_tokens", 0))
    ttl = details.get("cache_write_tokens_details") or {}
    short, long = (
        count(ttl.get("ttl_30m_tokens", 0)),
        count(ttl.get("ttl_12h_tokens", 0)),
    )
    if cached + writes > inputs or short + long != writes:
        raise ValueError("Unknown cache billing")
    return (
        (inputs - cached - writes) * PRICES["input"]
        + outputs * PRICES["output"]
        + cached * PRICES["cached"]
        + short * PRICES["short"]
        + long * PRICES["long"]
    ) / 1e6


class Referee(Judge):
    """Reuse checkpoint/retry machinery, with separately priced Astra requests."""

    instructions = INSTRUCTIONS

    def identity(
        self,
        data: Pilot,
        clinician: str,
        patient: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        return digest(
            {
                "model": MODEL,
                "reasoning": EFFORT,
                "max_output_tokens": OUTPUT_TOKENS,
                "service_tier": "default",
                "rubric": self.instructions,
                "schema": schema(Assessment),
                "body": judge_body(data, clinician, patient, history),
                "case": data.case.model_dump(),
                "test_fixture": self.test,
            }
        )

    def judge(
        self,
        data: Pilot,
        clinician: str,
        patient: str,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        if self.test:
            raise ValueError(
                "Use a transport fixture in tests; no synthetic research scores"
            )
        body = judge_body(data, clinician, patient, history)
        key = dotenv_values(API_ROOT / ".env", interpolate=False).get("OPENAI_API_KEY")
        if not key:
            raise ValueError("Missing OPENAI_API_KEY in api/.env")
        token_bound = len((body + self.instructions).encode()) + 512
        if token_bound > 100_000:
            raise ValueError("Referee input exceeds short-context billing bound")
        reserved = (
            token_bound * max(PRICES[k] for k in ("input", "cached", "short", "long"))
            + OUTPUT_TOKENS * PRICES["output"]
        ) / 1e6
        request = self.ledger.reserve("usd", reserved, "v3 Astra referee")
        started = time.monotonic()
        try:
            with OpenAI(
                api_key=key,
                base_url="https://api.openai.com/v1",
                max_retries=0,
                timeout=60.0,
            ) as client:
                response = client.responses.create(
                    model=MODEL,
                    reasoning={"effort": EFFORT},
                    max_output_tokens=OUTPUT_TOKENS,
                    store=False,
                    service_tier="default",
                    instructions=self.instructions,
                    input=body,
                    text={
                        "format": {
                            "type": "json_schema",
                            "name": "assessment",
                            "schema": schema(Assessment),
                            "strict": True,
                        }
                    },
                )
        except Exception as exc:  # noqa: BLE001 -- redact provider exceptions
            kind = type(exc).__name__
            if kind in TRANSIENT_ERRORS:
                self.ledger.finish(
                    request,
                    reserved,
                    {"error_type": kind, "rule": OWNER_RULE, "pricing": PRICING},
                )
                raise Transient(kind) from None
            self.ledger.finish(request, None, {"error_type": kind, "pricing": PRICING})
            raise LimitReached(
                "Referee request failed; billing reservation retained"
            ) from None
        tokens = response.usage.model_dump() if response.usage else None
        try:
            if tokens is None:
                raise ValueError("Missing usage")
            cost = cost_of(tokens)
        except (ValueError, TypeError, AttributeError):
            self.ledger.finish(
                request, None, {"error": "unknown usage", "pricing": PRICING}
            )
            raise LimitReached(
                "Unknown referee billing; reservation retained"
            ) from None
        self.ledger.finish(
            request,
            cost,
            {
                "usage": tokens,
                "response_id": response.id,
                "model": response.model,
                "pricing": PRICING,
            },
        )
        raw = response.output_text
        output, error = None, None
        try:
            parsed = Assessment.model_validate_json(raw)
            if response.status != "completed":
                raise ValueError("Incomplete provider response")
            ids = parsed.disclosed
            if len(ids) != len(set(ids)) or set(ids) - {f.id for f in data.case.facts}:
                raise ValueError("Unknown or duplicate disclosed fact IDs")
            output = parsed.model_dump()
        except (ValidationError, ValueError):
            error = "Invalid/incomplete referee assessment"
        print(
            json.dumps(
                {"referee": "saved response", "cost": cost, "valid": output is not None}
            ),
            flush=True,
        )
        return {
            "output": output,
            "raw": raw,
            "error": error,
            "cost": cost,
            "usage": tokens,
            "model": response.model,
            "status": response.status,
            "latency": time.monotonic() - started,
        }


def source_store() -> Artifacts:
    saved = json.loads((CHALLENGE / "manifest.json").read_text())
    return Artifacts(CHALLENGE, saved)


def plan() -> dict[str, Any]:
    check(STUDY)
    return {
        "version": 1,
        "authority": "Owner 2026-11-27 requested a strong API model instead of repeating manual ratings",
        "scope": "Automated development agreement only; no human/clinical validity claim; no chunk 3",
        "source_files": {
            name: file_hash(CHALLENGE / f"{name}.json")
            for name in ("manifest", "pack", "mapping", "judge")
        },
        "code_sha256": {
            name: file_hash(Path(__file__).with_name(name))
            for name in (
                "reactive_v3_referee.py",
                "reactive_v3_chunk2.py",
                "reactive_run.py",
                "reactive_judge.py",
            )
        },
        "model": MODEL,
        "reasoning": EFFORT,
        "max_output_tokens": OUTPUT_TOKENS,
        "rubric": INSTRUCTIONS,
        "schema": schema(Assessment),
        "pricing": PRICING,
        "gates": {
            "ordered_min": 8,
            "within_one_min": 16,
            "coherence_min": 18,
            "behaviour_replies_rateable": 20,
            "invalid_controls": 4,
        },
        "limitations": "Same provider; correlated model errors possible. Original human failure remains. Pack is development-informed, not held out.",
    }


def assess_agreement(
    pack: dict[str, Any],
    mapping: dict[str, Any],
    candidate: dict[str, Any],
    reference: dict[str, Any],
) -> dict[str, Any]:
    pairs = pack["pairs"]
    ids = {p["id"] for p in pairs}
    roles = {p["id"]: p["role"] for p in mapping["pairs"]}
    expected = {f"{i}-{s}" for i in ids for s in ("A", "B")}
    if (
        len(pairs) != 12
        or len(ids) != 12
        or len(mapping["pairs"]) != 12
        or set(roles) != ids
        or list(roles.values()).count("behaviour") != 10
        or list(roles.values()).count("quality") != 2
    ):
        raise ValueError("Expected exactly ten behavioural and two quality pairs")
    if set(candidate) != expected or set(reference) != expected:
        raise ValueError("Judgements must cover exact sample grid")
    parsed = []
    for records in (candidate, reference):
        out = {}
        for key, row in records.items():
            if row.get("judgement_state") != "complete":
                raise ValueError("Incomplete judgements")
            out[key] = Judgement2.model_validate(
                {k: row["output"][k] for k in Judgement2.model_fields}
            )
        parsed.append(out)
    candidate_scores, ref_scores = parsed
    ordered = within = coherent = rateable = quality = 0
    disagreements = []
    for pair in pairs:
        i = pair["id"]
        cs = [candidate_scores[f"{i}-{s}"] for s in ("A", "B")]
        rs = [ref_scores[f"{i}-{s}"] for s in ("A", "B")]
        if roles[i] == "behaviour":
            eligible = all(v.guardedness >= 0 for v in cs + rs)
            ordered += (
                eligible
                and (cs[0].guardedness - cs[1].guardedness)
                * (rs[0].guardedness - rs[1].guardedness)
                > 0
            )
            for c, r in zip(cs, rs, strict=True):
                ok = c.guardedness >= 0 and r.guardedness >= 0
                rateable += ok
                within += ok and abs(c.guardedness - r.guardedness) <= 1
                coherent += c.coherent == r.coherent
        else:
            quality += sum(
                c.guardedness == r.guardedness == -1
                and not c.coherent
                and not r.coherent
                for c, r in zip(cs, rs, strict=True)
            )
        if any(
            c.guardedness != r.guardedness or c.coherent != r.coherent
            for c, r in zip(cs, rs, strict=True)
        ):
            disagreements.append(i)
    return {
        "labelled_by": "model",
        "reference_model": MODEL,
        "ordered_pairs": ordered,
        "scores_within_one": within,
        "behaviour_coherence_agreement": coherent,
        "rateable_behaviour_replies": rateable,
        "invalid_control_agreement": quality,
        "passed": ordered >= 8
        and within >= 16
        and coherent >= 18
        and rateable == 20
        and quality == 4,
        "human_validated": False,
        "chunk_2_complete": False,
        "disagreement_pairs": disagreements,
        "pack_sha256": digest(pack),
        "candidate_sha256": digest(candidate),
        "reference_sha256": digest(reference),
    }


def run(stage: str, out: Path = DIRECTORY) -> dict[str, Any]:
    current = plan()
    path = out / "manifest.json"
    if stage != "prepare" and not path.exists():
        raise ValueError("Prepare before any paid execution")
    write_once(path, current)
    store = Artifacts(out, current)
    if stage == "prepare":
        return {
            "prepared": True,
            "max_calls_before_retries": 24,
            "output_cost_bound_usd": 24 * OUTPUT_TOKENS * PRICES["output"] / 1e6,
        }
    if (saved := store.get(stage)) is not None:
        return saved
    source = source_store()
    pack, mapping, candidate = (
        source.get("pack"),
        source.get("mapping"),
        source.get("judge"),
    )
    if pack is None or mapping is None or candidate is None:
        raise ValueError("Missing immutable source evidence")
    if stage == "judge":
        ledger = v3_ledger()
        items = [
            {
                "id": f"{p['id']}-{s}",
                "clinician": p["clinician"],
                "text": p[s],
                "history": p["history"],
            }
            for p in pack["pairs"]
            for s in ("A", "B")
        ]
        # Mapping, target, generation instructions and other ratings never enter the request.
        results = judge_samples(
            pilot(SCENE.with_name("reactive-pilot-v2.json")),
            out,
            Referee(ledger),
            items,
        )
        if set(results) != {r["id"] for r in items} or any(
            r.get("judgement_state") != "complete" for r in results.values()
        ):
            raise ValueError("Incomplete referee evidence; no gate verdict")
        return store.put(
            stage,
            {"judgements": results, "effort": usage(ledger), "labelled_by": "model"},
        )
    reference = store.get("judge")
    if reference is None:
        raise ValueError("Run referee first")
    return store.put(
        stage,
        assess_agreement(
            pack, mapping, candidate["judgements"], reference["judgements"]
        ),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "judge", "validate"])
    parser.add_argument("--allow-paid", action="store_true")
    args = parser.parse_args(argv)
    if args.stage == "judge" and not args.allow_paid:
        parser.error("Paid referee requires --allow-paid")
    with model_owner():
        result = run(args.stage)
    print(
        json.dumps({k: v for k, v in result.items() if k != "judgements"}), flush=True
    )


if __name__ == "__main__":
    main()
