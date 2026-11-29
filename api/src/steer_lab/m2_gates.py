"""Continue the recorded, owner-accepted model through S3–S6 without rerunning S2."""

import json
from pathlib import Path
from typing import Any

from .clinician_gate import run_clinician_gate
from .model import load
from .rail_gate import run_rail_gates
from .reading_gate import run_reading_gate
from .settings import settings


def run(output: Path) -> dict[str, Any]:
    config = settings()
    core = config.evidence()
    assert config.model
    result: dict[str, Any] = {
        "model": config.model,
        "revision": core["gates"]["S2"]["revision"],
        "device": config.device,
        "dtype": f"torch.{config.dtype}",
        "source_s2": config.spike_result,
        "owner_exception": core["owner_exception"],
        "status": "running",
        "gates": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # Never erase an earlier failed run.
    with output.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")

    def persist() -> None:
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(output)

    def save(name: str, gate: dict[str, Any]) -> None:
        result["gates"][name] = gate
        persist()

    try:
        loaded = load(
            config.model,
            config.device,
            config.dtype,
            revision=result["revision"],
            local_files_only=True,
        )
        rail = run_rail_gates(loaded, checkpoint=save)
        save("S4", rail["S4"])
        save("S5", run_reading_gate(loaded, core["gates"]["S2"]))
        save("S6", run_clinician_gate(loaded))
        result["status"] = "complete"
    except Exception as exc:
        from .cli import safe_error

        result.update(status="error; incomplete measurement", error=safe_error(exc))
        raise
    finally:
        persist()
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.output)
