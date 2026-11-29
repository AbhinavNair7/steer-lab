"""Selection requires core evidence, with one narrowly recorded owner exception."""

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

API_ROOT = Path(__file__).resolve().parents[2]


class OwnerException(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["DECISIONS.md#2026-11-19-qwen3-1.7b-s2-coherence-tail"]
    # Bind consent to the actual failed run, not an arbitrary future S2 failure.
    evidence_sha256: Literal[
        "615b4f45f778d40f4f3b5e7283504c355705f79ca1c369d73c8cbfb3fde2b750"
    ]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scene_file: str
    model: str | None = None
    device: Literal["mps", "cpu", "cuda"] = "mps"
    dtype: Literal["float16", "bfloat16", "float32"] = "bfloat16"
    spike_result: str | None = None
    s1_result: str | None = None
    gate_result: str | None = None
    dial_results: str | None = None
    owner_exception: OwnerException | None = None

    def evidence(self) -> dict[str, Any]:
        if not self.model or not self.spike_result:
            raise ValueError(
                "No model selected. Complete the spike before configuring the instrument."
            )
        source = (API_ROOT / self.spike_result).read_bytes()
        result = json.loads(source)
        if self.s1_result:
            result = {
                "model": result.get("model"),
                "gates": {
                    "S1": json.loads((API_ROOT / self.s1_result).read_text()),
                    "S2": result,
                },
            }
        if result.get("model") != self.model:
            raise ValueError("Configured model does not match spike evidence")
        gates = result.get("gates", {})
        exception_accepted = False
        if self.owner_exception:
            if (
                hashlib.sha256(source).hexdigest()
                != self.owner_exception.evidence_sha256
            ):
                raise ValueError(
                    "Owner exception does not match the recorded S2 evidence"
                )
            exception_accepted = True
        if not gates.get("S1", {}).get("pass") or not (
            gates.get("S2", {}).get("automatic_pass") or exception_accepted
        ):
            raise ValueError("Selected model has not passed both core gates")
        for name in ("S1", "S2"):
            gate = gates[name]
            if gate.get("model", self.model) != self.model:
                raise ValueError("Configured model does not match spike evidence")
            if (
                gate.get("device") != self.device
                or gate.get("dtype") != f"torch.{self.dtype}"
            ):
                raise ValueError("Configured device/dtype differs from spike evidence")
        if (
            not gates["S2"].get("revision")
            or gates["S1"].get("revision") != gates["S2"]["revision"]
        ):
            raise ValueError("Core gates must use the same pinned model revision")
        if self.gate_result:
            measured = json.loads((API_ROOT / self.gate_result).read_text())
            expected = {
                "model": self.model,
                "revision": gates["S2"]["revision"],
                "device": self.device,
                "dtype": f"torch.{self.dtype}",
                "status": "complete",
            }
            if any(measured.get(key) != value for key, value in expected.items()):
                raise ValueError(
                    "M2 gates must be complete and match the selected model"
                )
            if set(measured.get("gates", {})) != {"S3", "S4", "S5", "S6"}:
                raise ValueError(
                    "M2 evidence requires S3–S6 results, including failures"
                )
            gates.update(measured["gates"])
        evidence = {
            **result,
            "owner_exception": self.owner_exception.model_dump()
            if exception_accepted and self.owner_exception
            else None,
        }
        if self.dial_results:
            evidence["dials"] = json.loads((API_ROOT / self.dial_results).read_text())
        return evidence


def settings() -> Settings:
    return Settings.model_validate_json((API_ROOT / "config.json").read_text())
