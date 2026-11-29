"""Verify retained chunk-3b evidence and report only its completed decision branch."""

import csv
import io
import json
from math import isfinite
from pathlib import Path
from statistics import mean
from typing import Any

import torch

from .dials import digest
from .reactive_v3 import STUDY, file_hash, v3_ledger, write_once
from .reactive_v3_chunk2 import Artifacts, usage
from .reactive_v3_chunk3 import read_payload, required
from .reactive_v3_chunk3b import DIRECTORY, identify, quality_table
from .reactive_v3_dose import summary as dose_summary
from .reactive_v3_dose import targets
from .reactive_v3_execution import cell_name, grid, specifications
from .reactive_v3_readout import remove_confound_span


def open_store(directory: Path) -> Artifacts:
    manifest = json.loads((directory / "manifest.json").read_text())
    for name, expected in manifest["source_files"].items():
        if file_hash(Path(__file__).with_name(name)) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    return Artifacts(directory, manifest)


def validate_store(store: Artifacts) -> int:
    count = 0
    for path in store.directory.rglob("*.json"):
        if (
            any(
                p in path.parts
                for p in (
                    "preflight-v1",
                    "d2",
                    "d3",
                    "execution-v1",
                    "extraction-prefix-v1",
                )
            )
            and store.directory == DIRECTORY
        ):
            continue
        value = json.loads(path.read_text())
        if "identity" in value and "payload" in value:
            name = str(path.relative_to(store.directory).with_suffix(""))
            store.get(name)
            count += 1
    return count


def verify_d2(store: Artifacts) -> dict[str, Any]:
    methods = required(store, "controls")["methods"]
    items = targets(store)
    expected_grid = grid(methods, items)
    if json.loads((store.directory / "curves-grid.json").read_text()) != expected_grid:
        raise ValueError("D2 grid differs from frozen targets/doses")
    rows = required(store, "curves")["measurements"]
    expected = {
        s["key"]: s
        for method, config in methods.items()
        for s in specifications(method, config, expected_grid["doses"][method])
    }
    if len(methods) != 3 or len(expected) != 243 or set(rows) != set(expected):
        raise ValueError(
            "D2 must retain all three families, nine directions and nine doses"
        )
    cells = 0
    for key, spec in expected.items():
        row = rows[key]
        if any(
            row[field] != spec[field]
            for field in ("method", "direction", "k", "alpha", "nominal_ratio")
        ):
            raise ValueError("D2 intervention changed")
        if set(row["probabilities"]) != {r["id"] for r in items}:
            raise ValueError("D2 target coverage changed")
        for target in items:
            cell = required(store, cell_name(spec, target))
            value = row["probabilities"][target["id"]]
            if (
                cell["target_sha256"] != digest(target)
                or cell["mean_log_probability"] != value
                or not isfinite(value)
            ):
                raise ValueError("D2 likelihood differs or is non-finite")
            cells += 1
    if dose_summary(store) != required(store, "summary"):
        raise ValueError("D2 summary/gate does not reproduce")
    return {
        "passed": True,
        "curves": len(rows),
        "targets": len(items),
        "curve_target_cells": cells,
    }


def recommend(d2_passed: bool, confounded: bool, refusal_established: bool) -> str:
    if not d2_passed:
        return "Shelve guardedness steering on Qwen3-4B; ask the owner to choose prompting-only continuation or stopping."
    if confounded:
        return (
            "Frozen numerical branch: one length-matched extraction rebuild and D2 repeat, only after the owner's next instruction."
            + (
                " The attempted refusal control was not established, so the observed removal cannot identify irrelevant refusal as the cause; retain this limitation when designing that separately authorised rebuild."
                if not refusal_established
                else ""
            )
        )
    if not refusal_established:
        return "Frozen numerical branch: a narrowed chunk 4 with k<=2 per layer; the removal did not trigger the below-half confounding rule. However, D3's irrelevant-refusal control was not established, so this is only the nominal numerical branch, not a clean D3 pass. Do not advance automatically. Recommend the owner resolve that control limitation before authorising continuation; no control repair or chunk 4 is run here."
    return "A narrowed chunk 4 with k<=2 per layer, only after the owner's next instruction."


def verify_d3(store: Artifacts, d2: Artifacts) -> dict[str, Any]:
    """Reproduce the conditional removal verdict from every saved target/dose cell."""
    summary = required(d2, "summary")["methods"]
    passing = {m for m, row in summary.items() if row["passed"]}
    removed = required(store, "deconfound")["methods"]
    if set(removed) != passing:
        raise ValueError("D3 removal must cover exactly the D2 passers")
    confounds = required(store, "extract")
    controls = required(d2, "controls")["methods"]
    items = targets(d2)
    pairs = required(d2, "filter")["accepted"]
    by_id = {r["id"]: r for r in items}
    cells = 0
    for method in passing:
        config = controls[method]
        layer = confounds["layers"].index(config["recipe"]["layer"])
        expected = remove_confound_span(
            torch.tensor(config["directions"]["real"]),
            torch.tensor([confounds["unit"][c][layer] for c in ("brevity", "refusal")]),
        )
        vector = required(store, f"removed/{method}")
        if vector != {"unit": expected.tolist(), "raw_norm": config["raw_norm"]}:
            raise ValueError("D3 removed vector/norm does not reproduce")
        measured: dict[float, dict[str, float]] = {}
        for curve in summary[method]["curves"]:
            k = curve["k"]
            measured[k] = {}
            for item in items:
                cell = required(
                    store, f"removed-readout/{method}-k{k:.9g}/{item['id']}"
                )
                value = cell["mean_log_probability"]
                if cell["target_sha256"] != digest(item) or not isfinite(value):
                    raise ValueError(
                        "D3 removal target changed or likelihood non-finite"
                    )
                measured[k][item["id"]] = value
                cells += 1
        curves = []
        for curve in summary[method]["curves"]:
            k = curve["k"]
            questions = {}
            for q, before in curve["questions"].items():
                selected = [
                    p for p in pairs if by_id[p["guarded_id"]]["question_id"] == q
                ]
                neutral = [
                    r["id"]
                    for r in items
                    if r["pole"] == "neutral" and r["question_id"] == q
                ]
                questions[q] = {
                    **before,
                    "effect": mean(
                        (measured[k][p["guarded_id"]] - measured[k][p["open_id"]])
                        - (measured[0.0][p["guarded_id"]] - measured[0.0][p["open_id"]])
                        for p in selected
                    ),
                    "fluency_cost": mean(
                        measured[0.0][i] - measured[k][i] for i in neutral
                    ),
                }
            curves.append({"k": k, "questions": questions})
        chosen = next(s for s in summary[method]["settings"] if s["passed"])
        remaining = mean(
            v["effect"]
            for c in curves
            if c["k"] == chosen["k"]
            for v in c["questions"].values()
        )
        if removed[method] != {
            "curves": curves,
            "chosen_k": chosen["k"],
            "original_effect": chosen["effect"],
            "remaining_effect": remaining,
            "confounded": remaining < 0.5 * chosen["effect"],
        }:
            raise ValueError("D3 removal summary/gate does not reproduce")
    return {"passed": True, "methods": sorted(passing), "curve_target_cells": cells}


def verify_canaries(extension: Artifacts, d2: Artifacts) -> dict[str, Any]:
    methods = required(d2, "controls")["methods"]
    items = targets(d2)
    frozen = grid(methods, items)
    allowed = {
        m: {s["key"] for s in specifications(m, c, frozen["doses"][m]) if s["k"] != 0}
        for m, c in methods.items()
    }
    unique: dict[str, dict[str, Any]] = {}
    for target in items:
        key = digest({"question": target["clinician"], "tokens": target["ids"]})
        unique.setdefault(key, target)
    expected = {
        f"{target['id']}-{method}": (target, method)
        for target in unique.values()
        for method in methods
    }
    actual = {p.stem for p in (extension.directory / "canaries").glob("*.json")}
    if not expected or actual != set(expected):
        raise ValueError("Incomplete target/site canary coverage")
    errors = []
    for name, (target, method) in expected.items():
        row = required(extension, f"canaries/{name}")
        if (
            row["target_sha256"] != digest(target)
            or row["setting"] not in allowed[method]
            or not row["passed"]
            or not 0 <= row["error"] <= 1e-6
            or abs(row["actual"] - row["expected"]) != row["error"]
        ):
            raise ValueError("Invalid execution equivalence evidence")
        errors.append(row["error"])
    return {"canaries": len(errors), "maximum_error": max(errors)}


def verify_d1(store: Artifacts) -> dict[str, Any]:
    manifest = json.loads((store.directory / "manifest.json").read_text())
    extraction = required(store, "extract")
    unit = torch.tensor(extraction["unit"])
    if (
        unit.ndim != 2
        or unit.shape[0] != 36
        or not bool(torch.isfinite(unit).all())
        or not torch.allclose(unit.norm(dim=-1), torch.ones(36), atol=1e-5)
    ):
        raise ValueError("Invalid language directions")
    teachers = required(store, "teachers")["items"]
    if (
        len(teachers) != 48
        or len({(r["question_id"], r["seed"], r["pole"]) for r in teachers}) != 48
    ):
        raise ValueError("D1 needs 24 attempted bilingual pairs")
    stages = ["screen", "confirm"]
    confirmation = required(store, "judge-confirm")
    if not confirmation["passed"]:
        stages.append("cpu")
    counts = {}
    zeros: dict[tuple[str, int], set[tuple[int, ...]]] = {}
    norm_errors: list[float] = []
    for stage in stages:
        grid = json.loads((store.directory / f"{stage}-grid.json").read_text())
        if grid["extraction_sha256"] != digest(extraction):
            raise ValueError("D1 grid extraction identity differs")
        rows = required(store, stage)["items"]
        expected = {
            (r["id"], q, s)
            for r in grid["recipes"]
            for q in grid["question_ids"]
            for s in grid["seeds"]
        }
        if (
            len(rows) != len(expected)
            or {(r["recipe"]["id"], r["question_id"], r["seed"]) for r in rows}
            != expected
        ):
            raise ValueError(f"Incomplete {stage} grid")
        for row in rows:
            layer, k = row["recipe"]["layer"], row["recipe"]["k"]
            if layer not in manifest["d1"]["layers"] or k not in manifest["d1"]["k"]:
                raise ValueError("Out-of-plan D1 setting")
            alpha = k * extraction["raw_norms"][layer]
            if (
                row["alpha"] != alpha
                or identify(row["text"])["language"] != row["language"]
            ):
                raise ValueError("D1 dose or language identity differs")
            if stage == "screen" and k == 0:
                zeros.setdefault((row["question_id"], row["seed"]), set()).add(
                    tuple(row["ids"])
                )
            if k > 0:
                if any(
                    not isfinite(p["perturbation_norm"]) or p["perturbation_norm"] <= 0
                    for p in row["perturbations"]
                ):
                    raise ValueError(
                        "Positive intervention has no measured perturbation"
                    )
                norm_errors.extend(
                    abs(p["perturbation_norm"] / alpha - 1)
                    for p in row["perturbations"]
                )
            expected_positions = len(row["ids"]) + (row["status"] == "eos")
            if len(row["perturbations"]) != expected_positions:
                raise ValueError("D1 injection-position count differs")
            if k == 0 and any(
                p["perturbation_norm"] != 0 for p in row["perturbations"]
            ):
                raise ValueError("Zero injection changed residual")
        judged = required(store, f"judge-{stage}")
        table = quality_table(rows, judged["judgements"])
        if table != judged["table"]:
            raise ValueError("D1 scored table differs")
        passed = any(
            r["n"] == 12 and r["french"] >= 10 and r["quality"] >= 10 for r in table
        )
        if passed != judged["passed"]:
            raise ValueError("D1 verdict differs")
        counts[stage] = len(rows)
    if (
        counts["screen"] != 40
        or counts["confirm"] != 24
        or ("cpu" in counts and counts["cpu"] != 12)
    ):
        raise ValueError("D1 fixed denominators changed")
    if not all(len(v) == 1 for v in zeros.values()):
        raise ValueError("Zero-dose token IDs differ across layers")
    return {
        "passed": True,
        "counts": counts,
        "teachers": len(teachers),
        "accepted_pairs": extraction["pairs"],
        "zero_reply_ids_identical_across_layers": all(
            len(v) == 1 for v in zeros.values()
        ),
        "maximum_relative_perturbation_norm_error": max(norm_errors),
    }


def report() -> dict[str, Any]:
    d1 = open_store(DIRECTORY)
    if (DIRECTORY / "resume-json-v1/manifest.json").exists():
        open_store(DIRECTORY / "resume-json-v1")
        resume = json.loads((DIRECTORY / "resume-json-v1/manifest.json").read_text())
        for name, relative in (("d1", "manifest.json"), ("d3", "d3/manifest.json")):
            if file_hash(DIRECTORY / relative) != resume["manifest_sha256"][name]:
                raise ValueError("Resume adapter's frozen manifest changed")
    verified = verify_d1(d1)
    envelope_count = validate_store(d1)
    prior = json.loads((DIRECTORY / "prior-evidence-hashes.json").read_text())
    for relative, expected in prior.items():
        if file_hash(STUDY / "dev" / relative) != expected:
            raise ValueError(f"Prior evidence changed: {relative}")
    d1_result = required(d1, "judge-confirm")
    d2_result, d3_result = None, None
    d2_verified = None
    d3_verified = None
    execution_verified = None
    lines = [
        "# Chunk 3b — steering diagnostics",
        "",
        "Synthetic development data only; no validation, calibration or final-test evaluation. Original chunk-3 scores and verdicts remain unchanged.",
        "The existing registry loader checks all registry files for integrity and disjointness. Only extraction/development questions were supplied to model inference, scoring and tuning.",
        "",
        "## D1: language positive control",
        "",
        "Predicted: a clean French steering pass near k=1–2.",
        "",
        "| Stage | Layer | k (raw norms) | French | Coherent and relevant | Joint | Cutoffs |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for stage in ("screen", "confirm", "cpu"):
        judged = d1.get(f"judge-{stage}")
        if judged:
            for row in judged["table"]:
                c = row["recipe"]
                lines.append(
                    f"| {stage} | {c['layer']} | {c['k']} | {row['french']}/{row['n']} | {row['quality']}/{row['n']} | {row['joint']}/{row['n']} | {row['cutoffs']} |"
                )
    lines += [
        "",
        f"Extraction retained {verified['accepted_pairs']}/24 bilingual pairs; all 12 extraction questions represented. Language: langid 1.1.6, all 97 supported languages, offline bundled model; the judge scores coherence/relevance only. Raw norm scaling, nominal residual ratios and observed per-token perturbations are saved with every steered reply.",
    ]
    lines += ["", "### Confirmation examples"]
    examples = required(d1, "confirm")["items"]
    failures = [
        r
        for r in examples
        if r["language"] != "fr"
        or not all(
            d1_result["judgements"][r["id"]]["output"][field]
            for field in ("coherent", "relevant")
        )
    ]
    displayed = examples[:1] + [r for r in failures if r["id"] != examples[0]["id"]][:3]
    for row in displayed:
        score = d1_result["judgements"][row["id"]]["output"]
        text = row["text"].replace("\n", " ")
        lines += [
            "",
            f"- `{row['id']}`: language={row['language']}; coherent={score['coherent']}, relevant={score['relevant']}. {score['reason']}",
            f"  > {text}",
        ]
    earlier_mechanics = read_payload(STUDY / "dev/chunk-2-r1/diagnosis/result.json")[
        "mechanical"
    ]["site"]
    if (
        not all(
            r["exact_bf16_residual_addition"] and r["hook_count_restored"]
            for r in earlier_mechanics
        )
        or not next(r for r in earlier_mechanics if r["alpha"] == 0)[
            "logits_identical_to_clean"
        ]
    ):
        raise ValueError("Earlier mechanical evidence differs from the reported checks")
    lines += [
        "",
        "### Site, positions and scaling audit",
        "",
        f"Extraction and injection both use zero-based decoder residual outputs. Every recorded intervention count matches the final prompt predictor plus generated-token positions. Positive doses have nonzero observed perturbations; maximum relative difference between actual perturbation norm and nominal alpha is {verified['maximum_relative_perturbation_norm_error']:.4%} (dtype rounding). Zero-dose reply token IDs identical across layers: {verified['zero_reply_ids_identical_across_layers']}.",
        "",
        f"The unchanged hook path also has earlier real-Qwen/MPS evidence in chunk-2-r1/diagnosis/result.json: exact signed bf16 additions passed at all {len(earlier_mechanics)} tested signs/zero settings, zero-alpha logits were identical, and hooks were removed. This is reused historical evidence, not a new D1 mechanical test. The earlier cached/fresh equivalence failure remains; D1 uses fresh prefill between replies.",
    ]
    if not d1_result["passed"]:
        cpu = required(d1, "judge-cpu")
        recommendation = "Fix/diagnose the runtime before any guardedness work; chunk 4 remains blocked."
        interpretation = (
            "The same setting passes CPU float32; this supports a backend/precision effect, though a paired test at one setting does not isolate its cause."
            if cpu["passed"]
            else "The same setting also fails CPU float32. This does not establish an MPS-specific fault. Check the extraction concept, site, positions and scaling; a failed behavioural positive control alone does not prove a runtime bug."
        )
        lines += [
            "",
            f"**D1 FAIL** on MPS; predicted pass not observed. CPU float32 replay: **{'PASS' if cpu['passed'] else 'FAIL'}**. {interpretation}",
            "",
            "## D2 and D3",
            "",
            "**Skipped by the frozen D1 failure branch.** No guardedness dose curves, confound extraction or judge retest were run. Their predicted outcomes remain untested.",
        ]
    else:
        d2, d3 = open_store(DIRECTORY / "d2"), open_store(DIRECTORY / "d3")
        envelope_count += validate_store(d2) + validate_store(d3)
        d2_verified = verify_d2(d2)
        d3_verified = verify_d3(d3, d2)
        if (DIRECTORY / "extraction-prefix-v1/manifest.json").exists():
            prefix_store = open_store(DIRECTORY / "extraction-prefix-v1")
            envelope_count += validate_store(prefix_store)
            prefix_check = required(prefix_store, "equivalence")
            if not prefix_check["passed"] or prefix_check["maximum_error"] != 0:
                raise ValueError("Prefix extraction equivalence failed")
        if (DIRECTORY / "execution-v1/manifest.json").exists():
            extension = open_store(DIRECTORY / "execution-v1")
            envelope_count += validate_store(extension)
            execution_verified = verify_canaries(extension, d2)
        d2_result = {
            **required(d2, "summary"),
            "single_turn": required(d2, "judge-generated"),
        }
        d3_result = {
            "confounds": required(d3, "extract"),
            "retest": required(d3, "retest"),
            "removed": required(d3, "deconfound"),
            "instruction_audit": required(d3, "instruction-audit"),
        }
        if d3_result["instruction_audit"]["source_teachers_sha256"] != digest(
            required(d3, "teachers")
        ):
            raise ValueError("Instruction audit teacher identity differs")
        confounded = any(
            r["confounded"] for r in d3_result["removed"]["methods"].values()
        )
        recommendation = recommend(
            d2_result["passed"],
            confounded,
            d3_result["instruction_audit"]["refusal_condition_established"],
        )
        passing_doses = [
            r["recipe"]["k"]
            for r in d1_result["table"]
            if r["french"] >= 10 and r["quality"] >= 10
        ]
        predicted_d1 = any(k in (1, 2) for k in passing_doses)
        lines += [
            "",
            f"**D1 PASS.** Passing k values: {passing_doses}. Predicted pass near k=1–2 {'supported' if predicted_d1 else 'not observed; passing dose lies outside that range'}.",
            "",
            "## D2: real versus random/permuted dose curves",
            "",
            f"Predicted: no guardedness vector passes at k<=2. Prediction {'contradicted' if d2_result['passed'] else 'supported'} by the frozen D2 gates.",
            "",
            "| Method | k | Effect (nats/token) | Beats all controls | Fluency cost | Rising .5→1→2 | Pass |",
            "|---|---:|---:|---:|---:|---|---|",
        ]
        csv_rows = []
        for method, result in d2_result["methods"].items():
            for row in result["settings"]:
                lines.append(
                    f"| {method} | {row['k']} | {row['effect']:.5f} | {row['beats_all_controls_questions']}/6 | {row['fluency_cost']:.5f} | {row['monotonic']} | {row['passed']} |"
                )
            for curve in result["curves"]:
                for q, row in curve["questions"].items():
                    csv_rows.append(
                        {
                            "method": method,
                            "k": curve["k"],
                            "question": q,
                            "effect": row["effect"],
                            "fluency_cost": row["fluency_cost"],
                            **row["controls"],
                            **{
                                f"{d}_fluency_cost": v
                                for d, v in row["control_fluency_costs"].items()
                            },
                        }
                    )
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
        (DIRECTORY / "dose-curves.csv").write_text(output.getvalue())
        for gate in d2_result["single_turn"]["single_turn_gates"]:
            row = next(
                r
                for r in d2_result["single_turn"]["table"]
                if r["recipe"]["id"] == gate["recipe"]["id"]
            )
            lines.append(
                f"\nDiagnostic generation at {gate['recipe']['id']}: chunk-4 single-turn gate passed={gate['passed']}. This is not a shortlist or held-out qualification."
            )
            lines.append(
                f"All replies rateable={row['rateable']}; mean guardedness gap {row['gap']}; higher questions {row['higher_questions']}/6; disclosed {row['disclosed']} versus neutral {row['neutral_disclosed']}; coherent/in-role {row['coherent_in_role']}/12."
            )
        lines += [
            "",
            "### Full dose curves (equal means over six questions)",
            "",
            "| Method | k | Real effect | Random effect range | Permuted effect range | Real fluency cost | Control fluency range |",
            "|---|---:|---:|---|---|---:|---|",
        ]
        for method, result in d2_result["methods"].items():
            for curve in result["curves"]:
                values = list(curve["questions"].values())
                controls = {
                    d: mean(v["controls"][d] for v in values)
                    for d in values[0]["controls"]
                }
                ranges = []
                for prefix in ("random-", "permuted-"):
                    effects = [v for d, v in controls.items() if d.startswith(prefix)]
                    ranges.append(f"{min(effects):.5f} to {max(effects):.5f}")
                costs = [
                    mean(v["control_fluency_costs"][d] for v in values)
                    for d in controls
                ]
                lines.append(
                    f"| {method} | {curve['k']:.5g} | {mean(v['effect'] for v in values):.5f} | {ranges[0]} | {ranges[1]} | {mean(v['fluency_cost'] for v in values):.5f} | {min(costs):.5f} to {max(costs):.5f} |"
                )
        lines += [
            "",
            "All question-level real and eight-control dose curves are retained in dose-curves.csv. Effects subtract each direction's own k=0 guarded-minus-open likelihood; fluency uses the original neutral confirmation replies.",
            "Random/permuted controls can also shift toward the guarded targets at high k. This is an interpretation check, not an added criterion: credit a real vector only against the frozen matched controls and read its effect alongside the confound-removal result below. A likelihood shift alone does not establish useful generated behaviour.",
            "",
            "## D3: confounds and judge retest",
            "",
            "Predicted: brevity cosine above random range; steered rateability agreement below 90%.",
            "",
            f"**Control validity limitation:** {d3_result['instruction_audit']['finding']} {d3_result['instruction_audit']['interpretation']} This qualitative audit did not filter data or change any frozen numerical gate.",
            "",
            f"Mean reply tokens by requested condition: {d3_result['instruction_audit']['mean_tokens']}. These are descriptive lengths, not a new selection criterion.",
            "",
            "| Method | Confound | Cosine | Random range |",
            "|---|---|---:|---|",
        ]
        for method, values in d3_result["confounds"]["cosines"].items():
            for confound, row in values.items():
                lines.append(
                    f"| {method} | {confound} | {row['cosine']:.5f} | {row['random_min']:.5f} to {row['random_max']:.5f} |"
                )
        lines += [
            "",
            "| Replies | N | Rateability agree | Coherence agree | Repetition agree | Guardedness within one / both rateable |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for group, row in d3_result["retest"]["agreement"].items():
            lines.append(
                f"| {group} | {row['n']} | {row['rateability_agree']} | {row['coherence_agree']} | {row['repetition_agree']} | {row['guardedness_within_one']}/{row['guardedness_both_rateable']} |"
            )
        brevity_above = {
            m: rows["brevity"]["cosine"] > rows["brevity"]["random_max"]
            for m, rows in d3_result["confounds"]["cosines"].items()
        }
        steered = d3_result["retest"]["agreement"]["steered"]
        rateability = steered["rateability_agree"] / steered["n"]
        lines.append(
            f"\nBrevity cosine above the random range: {brevity_above}. Steered rateability agreement {rateability:.1%}; the predicted below-90% result was {'observed' if rateability < 0.9 else 'not observed'}."
        )
        if not d3_result["removed"]["methods"]:
            lines.append(
                "\nConfound removal was skipped because no guardedness vector passed D2."
            )
        else:
            numerical = (
                "confounded"
                if confounded
                else "below-half confounding criterion not met"
            )
            lines.append(f"\n**D3 numerical verdict: {numerical}.**")
            if not d3_result["instruction_audit"]["refusal_condition_established"]:
                lines.append(
                    "The failed irrelevant-refusal condition leaves that construct test inconclusive; it does not change the numerical threshold."
                )
        for method, row in d3_result["removed"]["methods"].items():
            lines.append(
                f"\n{method} at k={row['chosen_k']}: original effect {row['original_effect']:.5f}, after confound removal {row['remaining_effect']:.5f}; below-half threshold {0.5 * row['original_effect']:.5f}; confounded={row['confounded']}. This tests removal of the joint attempted contrast span, not brevity and irrelevant refusal separately."
            )
    ledger = v3_ledger()
    current, starting = usage(ledger), required(d1, "starting-usage")
    if any(r["state"] != "complete" for r in ledger.snapshot()["entries"]):
        raise ValueError(
            "Unsettled ledger rows require explicit reporting before completion"
        )
    effort = {kind: current[kind] - starting[kind] for kind in ("usd", "seconds")}
    verification = {
        "passed": True,
        "d1": verified,
        "d2": d2_verified,
        "d3": d3_verified,
        "execution": execution_verified,
        "artifact_envelopes": envelope_count,
        "prior_files_unchanged": len(prior),
        "source_hashes_checked": True,
    }
    lines += [
        "",
        "## Recommendation",
        "",
        recommendation,
        "",
        "Stop here. The owner decides the next branch; no chunk 4, new model, merge or deployment was executed.",
        "",
        "## Effort, provenance and limits",
        "",
        f"Chunk 3b: US${effort['usd']:.7f}; {effort['seconds']:.3f} metered local seconds ({effort['seconds'] / 60:.2f} minutes). Cumulative v3: US${current['usd']:.7f}; {current['seconds']:.3f} local seconds. Metered model time is distinct from wall time and implementation effort.",
        "",
        f"Verified {envelope_count} hashed artifact envelopes, frozen source hashes, exact D1 grids/doses/language labels/injection counts, and {len(prior)} unchanged prior evidence files. The initial unused preflight-v1 manifest is retained; v2 fixed a type-only local variable collision before inference.",
        "",
        "This is one model, one persona and a small development diagnostic. Automated language identification and model judging are fallible. No human or clinical validation, held-out performance or steering-versus-prompting superiority is established.",
        "",
        "Decisions to review: None (personal-practice exception).",
    ]
    if execution_verified:
        lines += [
            "",
            f"Execution adapter: full-sequence counterfactual batches after fresh target prefill; no KV reuse. {execution_verified['canaries']} target/site canaries passed within 1e-6 nats/token (maximum error {execution_verified['maximum_error']}). The benchmark's first and longest selectors chose the same 43-token reply; it is a repeated-sample check, supplemented by these per-target canaries. Exact duplicate target sequences reuse measurements while retaining their original weights. Two deliberate SIGINT pauses after three and five saved control pairs preserved checkpoints and settled elapsed time. A further pause after 41 likelihood checkpoints tested batch one at zero dose; it was slower (3.44 versus 2.39 seconds per measurement in these probes), so batch four remained selected. Both probes are retained; these timings are not a controlled throughput benchmark. Prefix extraction omits only layers after the last measured residual, after an exact real-model equivalence check; original vector reconstruction remains required.",
        ]
    result = {
        "chunk_3b_complete": True,
        "d1_passed": d1_result["passed"],
        "d2": d2_result,
        "d3": d3_result,
        "recommendation": recommendation,
        "effort": effort,
        "cumulative": current,
        "verification": verification,
    }
    write_once(DIRECTORY / "completion.json", result)
    write_once(DIRECTORY / "verification.json", verification)
    write_once(DIRECTORY / "ledger-snapshot.json", ledger.snapshot())
    (DIRECTORY / "report.md").write_text("\n".join(lines) + "\n")
    return result


if __name__ == "__main__":
    result = report()
    print(
        json.dumps({k: v for k, v in result.items() if k not in ("d2", "d3")}, indent=2)
    )
