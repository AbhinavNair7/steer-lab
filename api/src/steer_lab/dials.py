"""Calibrated fixed directions, bound to their model and scene evidence."""

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .model import LoadedModel, layer_stack
from .scenes import Dial, Scene
from .vectors import Direction

BUILD_PROTOCOL = "m2-s2-v5-exact-endpoint-v2"
HISTORICAL_BUILD_PROTOCOL = "m2-s2-v4-60pct-v1"


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def definition_hash(scene: Scene, dial: Dial) -> str:
    # A direction measured under another role or sheet is not evidence for this scene.
    return digest({"scene": scene.model_dump(), "dial": dial.model_dump()})


class DirectionRecord(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    unit: list[float] = Field(min_length=1)
    typical_size: float = Field(gt=0)
    neutral_mean: float
    neutral_sd: float = Field(gt=0)

    @field_validator("unit")
    @classmethod
    def unit_vector(cls, values: list[float]) -> list[float]:
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Direction must be finite")
        if not math.isclose(sum(v * v for v in values), 1.0, rel_tol=1e-4):
            raise ValueError("Direction must have unit length")
        return values

    def direction(self, layer: int) -> Direction:
        return Direction(
            torch.tensor(self.unit),
            self.typical_size,
            self.neutral_mean,
            self.neutral_sd,
            layer,
        )


class Scales(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    negative: float = Field(ge=0)
    positive: float = Field(ge=0)


class DialRecord(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    definition_hash: str
    layer: int = Field(ge=0)
    direction: DirectionRecord
    dial_scales: Scales
    automatic_pass: bool
    source_s2_sha256: str | None = None
    status: str


class DialReport(BaseModel):
    model: str
    revision: str
    device: str
    dtype: str
    scene_id: str
    layer: int = Field(ge=0)
    protocol: str
    status: str
    dials: dict[str, DialRecord]


@dataclass
class CalibratedDial:
    id: str
    negative: str
    positive: str
    direction: Direction
    negative_scale: float
    positive_scale: float
    enabled: bool
    status: str

    def amount(self, value: float) -> float:
        if not math.isfinite(value) or not -1 <= value <= 1:
            raise ValueError("Dial value must be finite and in [-1, 1]")
        if not self.enabled and value != 0:
            raise ValueError(f"Dial {self.id} is unavailable: {self.status}")
        scale = self.positive_scale if value >= 0 else self.negative_scale
        return value * scale * self.direction.typical_size


def load_dials(
    loaded: LoadedModel, scene: Scene, evidence: dict[str, Any]
) -> dict[str, CalibratedDial]:
    if "dials" not in evidence:
        raise ValueError("Fixed dials have not been built and calibrated")
    report = DialReport.model_validate(evidence["dials"])
    if report.status != "complete" or report.protocol not in {
        BUILD_PROTOCOL,
        HISTORICAL_BUILD_PROTOCOL,
    }:
        raise ValueError(
            "Dial measurement report is incomplete or uses another protocol"
        )
    if (
        report.model,
        report.revision,
        report.device,
        report.dtype,
        report.scene_id,
    ) != (
        loaded.model_id,
        loaded.revision,
        loaded.device,
        str(loaded.model.dtype),
        scene.id,
    ):
        raise ValueError(
            "Dial evidence does not match the loaded model, device or scene"
        )
    if set(report.dials) != {d.id for d in scene.dials}:
        raise ValueError("Dial evidence does not cover this scene's fixed dials")
    result = {}
    for dial in scene.dials:
        record = report.dials[dial.id]
        if record.status != "complete" or record.definition_hash != definition_hash(
            scene, dial
        ):
            raise ValueError(f"Dial {dial.id} is incomplete or its definition changed")
        if record.layer != report.layer or record.layer >= len(
            layer_stack(loaded.model)
        ):
            raise ValueError(
                "Dial layer differs from the report or is outside the model"
            )
        selected_layer = evidence.get("gates", {}).get("S2", {}).get("layer")
        if selected_layer is not None and record.layer != selected_layer:
            raise ValueError("Dial layer differs from the selected layer")
        if len(record.direction.unit) != loaded.model.config.hidden_size:
            raise ValueError("Direction width differs from the model")
        calibrated = min(record.dial_scales.negative, record.dial_scales.positive) > 0
        enabled = calibrated and record.automatic_pass
        status = "passed" if enabled else "held-out validation failed"
        if not calibrated:
            status = "no calibrated range"
        if record.source_s2_sha256 is not None:
            accepted = evidence.get("owner_exception")
            s2 = evidence.get("gates", {}).get("S2", {})
            if (
                dial.id != "anxiety"
                or not isinstance(accepted, dict)
                or record.source_s2_sha256 != accepted.get("evidence_sha256")
                or record.direction.model_dump() != s2.get("direction")
                or record.dial_scales.model_dump() != s2.get("dial_scales")
                or record.layer != s2.get("layer")
            ):
                raise ValueError(
                    "Inherited direction does not match accepted S2 evidence"
                )
            enabled = calibrated
            status = "owner-accepted S2 v4; fresh M2 validation " + (
                "passed" if record.automatic_pass else "failed"
            )
        result[dial.id] = CalibratedDial(
            dial.id,
            dial.negative,
            dial.positive,
            record.direction.direction(record.layer),
            record.dial_scales.negative,
            record.dial_scales.positive,
            enabled,
            status,
        )
    return result
