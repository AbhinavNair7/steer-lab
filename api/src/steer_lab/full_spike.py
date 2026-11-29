"""One complete candidate run, stopping that candidate at its blocking gates."""

import json
from pathlib import Path
from typing import Any

from .clinician_gate import run_clinician_gate
from .evaluate import run_s2
from .model import load
from .rail_gate import run_rail_gates
from .reading_gate import run_reading_gate
from .spike import benchmark


def run_full(
    model_id: str, device: str, tokens: int, output: Path, dtype_name: str | None = None
) -> dict[str, Any]:
    loaded = load(model_id, device, dtype_name)
    results: dict[str, Any] = {"model": model_id, "device": device, "gates": {}}

    def save() -> None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.with_name(output.stem + "-partial.json").write_text(
            json.dumps(results, indent=2) + "\n"
        )

    s1 = benchmark(loaded, tokens)
    results["gates"]["S1"] = s1
    save()
    if not s1["pass"]:
        results.update({"pass": False, "stopped_at": "S1"})
        return results
    s2 = run_s2(model_id, device, output.with_name(output.stem + "-s2.json"), loaded)
    results["gates"]["S2"] = s2
    save()
    if not s2["automatic_pass"]:
        results.update({"pass": False, "stopped_at": "S2 automatic"})
        return results
    rail = run_rail_gates(loaded)
    results["gates"].update({"S3": rail["S3"], "S4": rail["S4"]})
    save()
    results["gates"]["S5"] = run_reading_gate(loaded, s2)
    save()
    results["gates"]["S6"] = run_clinician_gate(loaded)
    results["pass"] = True
    save()
    return results
