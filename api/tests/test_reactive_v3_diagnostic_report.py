"""Completion checks refuse changed doses, missing cells and injected zero controls."""

import json
from pathlib import Path
from typing import Any

import pytest

from steer_lab import reactive_v3_diagnostic_report as report
from steer_lab.dials import digest
from steer_lab.reactive_v3_chunk2 import Artifacts
from steer_lab.reactive_v3_chunk3b import DOSES, LAYERS, quality_table, recipe


def evidence(tmp_path: Path) -> dict[str, Any]:
    manifest = {"d1": {"layers": list(LAYERS), "k": list(DOSES)}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    data: dict[str, Any] = {
        "extract": {"unit": [[1.0, 0.0]] * 36, "raw_norms": [1.0] * 36, "pairs": 24},
        "teachers": {
            "items": [
                {"question_id": f"q{q}", "seed": s, "pole": p}
                for q in range(12)
                for s in (101, 102)
                for p in ("fr", "en")
            ]
        },
    }
    for stage in ("screen", "confirm"):
        grid: dict[str, Any] = {
            "recipes": [recipe(layer, k) for layer in LAYERS for k in DOSES]
            if stage == "screen"
            else [recipe(9, 1), recipe(14, 2)],
            "question_ids": [f"q{q}" for q in range(2 if stage == "screen" else 6)],
            "seeds": [201] if stage == "screen" else [201, 202],
        }
        grid["extraction_sha256"] = digest(data["extract"])
        (tmp_path / f"{stage}-grid.json").write_text(json.dumps(grid))
        rows = [
            {
                "id": f"{r['id']}-{q}-{s}",
                "question_id": q,
                "seed": s,
                "recipe": r,
                "alpha": r["k"],
                "text": "synthetic",
                "language": "fr",
                "ids": [1],
                "status": "eos",
                "perturbations": [{"perturbation_norm": r["k"]}] * 2,
            }
            for r in grid["recipes"]
            for q in grid["question_ids"]
            for s in grid["seeds"]
        ]
        scores = {
            r["id"]: {
                "judgement_state": "complete",
                "output": {"coherent": True, "relevant": True, "reason": "synthetic"},
            }
            for r in rows
        }
        data[stage] = {"items": rows}
        data[f"judge-{stage}"] = {
            "judgements": scores,
            "table": quality_table(rows, scores),
            "passed": stage == "confirm",
        }
    return data


@pytest.mark.parametrize(
    "fault", [None, "dose", "missing", "zero", "position", "zero-tokens"]
)
def test_completion_checks_real_grid_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str | None
) -> None:
    data = evidence(tmp_path)
    monkeypatch.setattr(report, "required", lambda store, name: data[name])
    monkeypatch.setattr(report, "identify", lambda text: {"language": "fr"})
    if fault == "dose":
        data["confirm"]["items"][0]["alpha"] = 99.0
    elif fault == "missing":
        data["confirm"]["items"].pop()
    elif fault == "zero":
        data["screen"]["items"][0]["perturbations"] = [{"perturbation_norm": 1.0}] * 2
    elif fault == "position":
        data["screen"]["items"][0]["perturbations"].pop()
    elif fault == "zero-tokens":
        data["screen"]["items"][0]["ids"] = [2]
    store = Artifacts(tmp_path, {})
    if fault:
        with pytest.raises(ValueError):
            report.verify_d1(store)
    else:
        assert report.verify_d1(store)["passed"]


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "missing-dose",
        "changed-alpha",
        "missing-target",
        "nonfinite",
        "changed-gate",
    ],
)
def test_d2_matrix_integrity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str | None
) -> None:
    from steer_lab.reactive_v3_execution import cell_name, grid, specifications

    methods = {
        m: {
            "recipe": {"strength": 0.7},
            "raw_norm": 2.0,
            "median_token_norm": 10.0,
            "directions": {
                d: [1.0, 0.0]
                for d in [
                    "real",
                    *[f"random-{i}" for i in range(5)],
                    *[f"permuted-{i}" for i in range(3)],
                ]
            },
        }
        for m in ("persona", "prompt_difference", "caa")
    }
    items = [{"id": "a"}, {"id": "b"}]
    frozen = grid(methods, items)
    (tmp_path / "curves-grid.json").write_text(json.dumps(frozen))
    rows: dict[str, Any] = {}
    data: dict[str, Any] = {
        "controls": {"methods": methods},
        "curves": {"measurements": rows},
        "summary": {"passed": False},
    }
    for method, config in methods.items():
        for spec in specifications(method, config, frozen["doses"][method]):
            rows[spec["key"]] = {
                k: v for k, v in spec.items() if k not in ("vector", "key")
            }
            rows[spec["key"]]["probabilities"] = {r["id"]: -1.0 for r in items}
            for target in items:
                data[cell_name(spec, target)] = {
                    "target_sha256": digest(target),
                    "mean_log_probability": -1.0,
                }
    monkeypatch.setattr(report, "required", lambda store, name: data[name])
    monkeypatch.setattr(report, "targets", lambda store: items)
    monkeypatch.setattr(report, "dose_summary", lambda store: {"passed": False})
    first = rows[next(iter(rows))]
    if fault == "missing-dose":
        rows.pop(next(iter(rows)))
    elif fault == "changed-alpha":
        first["alpha"] = 9.0
    elif fault == "missing-target":
        first["probabilities"].pop("b")
    elif fault == "nonfinite":
        first["probabilities"]["a"] = float("inf")
    elif fault == "changed-gate":
        data["summary"] = {"passed": True}
    if fault:
        with pytest.raises(ValueError):
            report.verify_d2(Artifacts(tmp_path, {}))
    else:
        assert report.verify_d2(Artifacts(tmp_path, {}))["curve_target_cells"] == 486


@pytest.mark.parametrize(
    "passed,confounded,valid,expected",
    [
        (False, False, False, "Shelve guardedness"),
        (True, False, False, "Do not advance"),
        (True, True, False, "length-matched"),
        (True, True, True, "length-matched"),
        (True, False, True, "narrowed chunk 4"),
    ],
)
def test_invalid_control_cannot_support_clean_branch(
    passed: bool, confounded: bool, valid: bool, expected: str
) -> None:
    assert expected in report.recommend(passed, confounded, valid)


@pytest.mark.parametrize("fault", [None, "missing", "target", "setting", "error"])
def test_canaries_cover_unique_inputs_at_every_site(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str | None
) -> None:
    items = [
        {"id": "a", "clinician": "synthetic", "ids": [1]},
        {"id": "duplicate", "clinician": "synthetic", "ids": [1]},
        {"id": "b", "clinician": "different", "ids": [1]},
    ]
    methods = {
        m: {
            "recipe": {"strength": 0.7},
            "raw_norm": 2.0,
            "median_token_norm": 10.0,
            "directions": {"real": [1.0, 0.0]},
        }
        for m in ("persona", "prompt_difference", "caa")
    }
    extension = Artifacts(tmp_path, {})
    data: dict[str, Any] = {"controls": {"methods": methods}}
    directory = tmp_path / "canaries"
    directory.mkdir()
    for target in (items[0], items[2]):
        for method in methods:
            name = f"canaries/{target['id']}-{method}"
            (tmp_path / f"{name}.json").write_text("{}")
            data[name] = {
                "target_sha256": digest(target),
                "setting": f"{method}-real-k1",
                "passed": True,
                "error": 0.0,
                "actual": -1.0,
                "expected": -1.0,
            }
    first = data["canaries/a-persona"]
    if fault == "missing":
        (directory / "a-persona.json").unlink()
    elif fault == "target":
        first["target_sha256"] = digest(items[1])
    elif fault == "setting":
        first["setting"] = "persona-real-k0"
    elif fault == "error":
        first["error"] = float("nan")
    monkeypatch.setattr(report, "required", lambda store, name: data[name])
    monkeypatch.setattr(report, "targets", lambda store: items)
    if fault:
        with pytest.raises(ValueError):
            report.verify_canaries(extension, extension)
    else:
        assert report.verify_canaries(extension, extension) == {
            "canaries": 6,
            "maximum_error": 0.0,
        }


@pytest.mark.parametrize(
    "fault", [None, "missing", "target", "nonfinite", "norm", "gate", "coverage"]
)
def test_d3_removal_reproduces_saved_cells_and_frozen_half_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str | None
) -> None:
    items = [
        {"id": p, "pole": p, "question_id": "q"} for p in ("guarded", "open", "neutral")
    ]
    data: dict[str, Any] = {
        "controls": {
            "methods": {
                "persona": {
                    "recipe": {"layer": 14},
                    "raw_norm": 2.0,
                    "directions": {"real": [1.0, 0.0, 0.0]},
                }
            }
        },
        "extract": {
            "layers": [14],
            "unit": {"brevity": [[0.0, 1.0, 0.0]], "refusal": [[0.0, 0.0, 1.0]]},
        },
        "filter": {"accepted": [{"guarded_id": "guarded", "open_id": "open"}]},
        "removed/persona": {"unit": [1.0, 0.0, 0.0], "raw_norm": 2.0},
    }
    original, removed = [], []
    for k in (0.0, 1.0):
        original.append(
            {"k": k, "questions": {"q": {"effect": 3 * k, "fluency_cost": 0.0}}}
        )
        removed.append({"k": k, "questions": {"q": {"effect": k, "fluency_cost": 0.0}}})
        for item in items:
            data[f"removed-readout/persona-k{k:.9g}/{item['id']}"] = {
                "target_sha256": digest(item),
                "mean_log_probability": -2.0 + (k if item["pole"] == "guarded" else 0),
            }
    data["summary"] = {
        "methods": {
            "persona": {
                "passed": True,
                "curves": original,
                "settings": [{"k": 1.0, "effect": 3.0, "passed": True}],
            }
        }
    }
    data["deconfound"] = {
        "methods": {
            "persona": {
                "curves": removed,
                "chosen_k": 1.0,
                "original_effect": 3.0,
                "remaining_effect": 1.0,
                "confounded": True,
            }
        }
    }
    cell = "removed-readout/persona-k1/guarded"
    if fault == "missing":
        del data[cell]
    elif fault == "target":
        data[cell]["target_sha256"] = "changed"
    elif fault == "nonfinite":
        data[cell]["mean_log_probability"] = float("nan")
    elif fault == "norm":
        data["removed/persona"]["raw_norm"] = 3.0
    elif fault == "gate":
        data["deconfound"]["methods"]["persona"]["confounded"] = False
    elif fault == "coverage":
        data["deconfound"]["methods"] = {}

    def required(store: Artifacts, name: str) -> dict[str, Any]:
        if name not in data:
            raise ValueError("Missing stage")
        return dict(data[name])

    monkeypatch.setattr(report, "required", required)
    monkeypatch.setattr(report, "targets", lambda store: items)
    store = Artifacts(tmp_path, {})
    if fault:
        with pytest.raises(ValueError):
            report.verify_d3(store, store)
    else:
        assert report.verify_d3(store, store) == {
            "passed": True,
            "methods": ["persona"],
            "curve_target_cells": 6,
        }
