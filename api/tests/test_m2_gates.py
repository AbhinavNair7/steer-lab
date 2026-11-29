import json
from pathlib import Path
from typing import Any

import pytest

from steer_lab.m2_gates import run


def test_failed_later_gate_keeps_completed_measurements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("steer_lab.m2_gates.load", lambda *a, **kw: object())

    def rails(loaded: object, checkpoint: Any) -> None:
        checkpoint("S3", {"pass": False, "trials": [{"correct": 2}]})
        raise RuntimeError("synthetic S4 measurement failure")

    monkeypatch.setattr("steer_lab.m2_gates.run_rail_gates", rails)
    path = tmp_path / "gates.json"
    with pytest.raises(RuntimeError, match="S4"):
        run(path)
    evidence = json.loads(path.read_text())
    assert evidence["status"] == "error; incomplete measurement"
    assert evidence["gates"]["S3"]["pass"] is False
    assert "S4" not in evidence["gates"]
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        run(path)
    assert path.read_bytes() == original
