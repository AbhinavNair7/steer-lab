import copy
from dataclasses import replace
from typing import Any

import pytest
import torch
from pydantic import ValidationError

from steer_lab.build_dials import load_questions
from steer_lab.dials import (
    BUILD_PROTOCOL,
    CalibratedDial,
    DirectionRecord,
    definition_hash,
    load_dials,
)
from steer_lab.scenes import load_scene
from steer_lab.settings import API_ROOT
from steer_lab.tiny import tiny_model
from steer_lab.vectors import Direction


def fixture_report() -> tuple[Any, Any, dict[str, Any]]:
    loaded = replace(tiny_model(), revision="synthetic-test-revision")
    scene = load_scene(API_ROOT / "scenes/patient.json")
    direction = {
        "unit": [1.0] + [0.0] * 31,
        "typical_size": 3.0,
        "neutral_mean": 0.0,
        "neutral_sd": 0.5,
    }
    records = {
        dial.id: {
            "definition_hash": definition_hash(scene, dial),
            "layer": 1,
            "direction": direction,
            "dial_scales": {"negative": 0.2, "positive": 0.3},
            "automatic_pass": dial.id != "minimising",
            "status": "complete",
        }
        for dial in scene.dials
    }
    report = {
        "model": loaded.model_id,
        "revision": loaded.revision,
        "device": loaded.device,
        "dtype": str(loaded.model.dtype),
        "scene_id": scene.id,
        "layer": 1,
        "protocol": BUILD_PROTOCOL,
        "status": "complete",
        "dials": records,
    }
    return loaded, scene, {"dials": report}


def test_all_held_out_questions_are_fresh_and_disjoint() -> None:
    scene = load_scene(API_ROOT / "scenes/patient.json")
    questions = load_questions(scene)
    assert len(questions) == 4
    assert len({q for d in questions.values() for q in d.held_out_questions}) == 40


def test_loader_preserves_failed_validation_and_refuses_failed_controls() -> None:
    loaded, scene, evidence = fixture_report()
    dials = load_dials(loaded, scene, evidence)
    assert dials["guardedness"].enabled
    assert not dials["minimising"].enabled
    assert dials["minimising"].amount(0) == 0
    with pytest.raises(ValueError, match="unavailable"):
        dials["minimising"].amount(0.1)
    assert dials["guardedness"].amount(-1) == pytest.approx(-0.6)
    assert dials["guardedness"].amount(1) == pytest.approx(0.9)


@pytest.mark.parametrize(
    "field,value",
    [
        ("model", "another"),
        ("revision", "another"),
        ("device", "mps"),
        ("dtype", "torch.bfloat16"),
        ("scene_id", "another"),
        ("status", "running"),
        ("protocol", "another"),
    ],
)
def test_loader_rejects_mismatched_measurement(field: str, value: str) -> None:
    loaded, scene, evidence = fixture_report()
    evidence["dials"][field] = value
    with pytest.raises(ValueError):
        load_dials(loaded, scene, evidence)


def test_loader_rejects_missing_or_changed_definition() -> None:
    loaded, scene, evidence = fixture_report()
    with pytest.raises(ValueError, match="not been built"):
        load_dials(loaded, scene, {})
    changed = copy.deepcopy(scene)
    changed.cases[0].persona += " Changed persona."
    with pytest.raises(ValueError, match="definition changed"):
        load_dials(loaded, changed, evidence)
    del evidence["dials"]["dials"]["anxiety"]
    with pytest.raises(ValueError, match="cover"):
        load_dials(loaded, scene, evidence)


def test_inherited_anxiety_keeps_acceptance_separate_from_new_failed_measurement() -> (
    None
):
    loaded, scene, evidence = fixture_report()
    record = evidence["dials"]["dials"]["anxiety"]
    record["automatic_pass"] = False
    record["source_s2_sha256"] = "synthetic-accepted-evidence"
    evidence["owner_exception"] = {"evidence_sha256": "synthetic-accepted-evidence"}
    evidence["gates"] = {
        "S2": {
            "direction": copy.deepcopy(record["direction"]),
            "dial_scales": copy.deepcopy(record["dial_scales"]),
            "layer": 1,
        }
    }
    dial = load_dials(loaded, scene, evidence)["anxiety"]
    assert dial.enabled
    assert "fresh M2 validation failed" in dial.status
    assert record["automatic_pass"] is False
    record["dial_scales"]["positive"] = 0.8
    with pytest.raises(ValueError, match="accepted S2"):
        load_dials(loaded, scene, evidence)


def test_dial_values_and_vector_records_reject_nonfinite_values() -> None:
    direction = Direction(torch.tensor([1.0, 0.0]), 3.0, 0.0, 1.0, 1)
    dial = CalibratedDial("x", "low", "high", direction, 0.2, 0.3, True, "passed")
    for value in [float("nan"), float("inf"), 1.01]:
        with pytest.raises(ValueError):
            dial.amount(value)
    for vector in [[float("nan"), 0.0], [2.0, 0.0], [0.0, 0.0]]:
        with pytest.raises(ValidationError):
            DirectionRecord(unit=vector, typical_size=3, neutral_mean=0, neutral_sd=1)


def test_zero_scale_never_becomes_enabled_even_if_result_claims_success() -> None:
    loaded, scene, evidence = fixture_report()
    evidence["dials"]["dials"]["guardedness"]["dial_scales"]["negative"] = 0.0
    dial = load_dials(loaded, scene, evidence)["guardedness"]
    assert not dial.enabled
    assert dial.status == "no calibrated range"


def test_loader_rejects_wrong_layer_or_direction_width() -> None:
    loaded, scene, evidence = fixture_report()
    record = evidence["dials"]["dials"]["guardedness"]
    record["layer"] = 2
    with pytest.raises(ValueError, match="layer"):
        load_dials(loaded, scene, evidence)
    record["layer"] = 1
    record["direction"]["unit"] = [1.0, 0.0]
    with pytest.raises(ValueError, match="width"):
        load_dials(loaded, scene, evidence)


def test_historical_protocol_still_accepts_exact_owner_exception() -> None:
    from steer_lab.dials import HISTORICAL_BUILD_PROTOCOL

    loaded, scene, evidence = fixture_report()
    evidence["dials"]["protocol"] = HISTORICAL_BUILD_PROTOCOL
    record = evidence["dials"]["dials"]["anxiety"]
    record["automatic_pass"] = False
    record["source_s2_sha256"] = "historical-hash"
    evidence["owner_exception"] = {"evidence_sha256": "historical-hash"}
    evidence["gates"] = {
        "S2": {
            "layer": record["layer"],
            "direction": record["direction"],
            "dial_scales": record["dial_scales"],
        }
    }
    dials = load_dials(loaded, scene, evidence)
    assert dials["anxiety"].enabled
    assert "fresh M2 validation failed" in dials["anxiety"].status
    assert not dials["minimising"].enabled
    evidence["gates"]["S2"]["dial_scales"] = {"negative": 0.2, "positive": 0.4}
    with pytest.raises(ValueError, match="accepted S2"):
        load_dials(loaded, scene, evidence)
