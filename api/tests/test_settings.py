import json
from pathlib import Path

import pytest

from steer_lab.settings import Settings


def test_no_model_is_selected_without_gate_evidence() -> None:
    with pytest.raises(ValueError, match="No model selected"):
        Settings(scene_file="scenes/patient.json").evidence()


def test_selection_cannot_mix_measurement_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("steer_lab.settings.API_ROOT", tmp_path)
    measured = {
        "pass": True,
        "automatic_pass": True,
        "revision": "test-revision",
        "device": "mps",
        "dtype": "torch.bfloat16",
    }
    (tmp_path / "result.json").write_text(
        json.dumps({"model": "test-only", "gates": {"S1": measured, "S2": measured}})
    )
    config = Settings(
        scene_file="scene.json", model="test-only", spike_result="result.json"
    )
    assert config.evidence()["model"] == "test-only"
    config.dtype = "float16"
    with pytest.raises(ValueError, match="device/dtype"):
        config.evidence()


def test_recorded_owner_exception_does_not_turn_s2_into_a_pass() -> None:
    from steer_lab.settings import settings

    config = settings()
    evidence = config.evidence()
    assert evidence["gates"]["S1"]["pass"] is True
    assert evidence["gates"]["S2"]["automatic_pass"] is False
    assert evidence["gates"]["S2"]["coherent_all"] is False
    assert evidence["gates"]["S2"]["layer"] == 14
    assert evidence["gates"]["S2"]["dial_scales"] == {
        "negative": 0.192,
        "positive": 0.288,
    }
    assert evidence["owner_exception"] is not None
    config.owner_exception = None
    with pytest.raises(ValueError, match="both core gates"):
        config.evidence()


def test_exception_cannot_accept_different_evidence(tmp_path: Path) -> None:
    from steer_lab.settings import API_ROOT, settings

    config = settings()
    assert config.spike_result
    changed = json.loads((API_ROOT / config.spike_result).read_text())
    changed["dial_scales"]["positive"] = 0.9
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(changed))
    config.spike_result = str(path)
    with pytest.raises(ValueError, match="recorded S2 evidence"):
        config.evidence()


def test_exception_cannot_waive_s1_or_revision_or_device(tmp_path: Path) -> None:
    from steer_lab.settings import API_ROOT, settings

    for field, value, error in [
        ("pass", False, "core gates"),
        ("revision", "other", "revision"),
        ("device", "cpu", "device/dtype"),
        ("model", "other", "model"),
    ]:
        config = settings()
        assert config.s1_result
        changed = json.loads((API_ROOT / config.s1_result).read_text())
        changed[field] = value
        path = tmp_path / "s1.json"
        path.write_text(json.dumps(changed))
        config.s1_result = str(path)
        with pytest.raises(ValueError, match=error):
            config.evidence()


def test_m2_gates_must_match_and_be_complete(tmp_path: Path) -> None:
    from steer_lab.settings import settings

    config = settings()
    config.gate_result = None
    core = config.evidence()
    gate_file = tmp_path / "gates.json"
    measured = {
        "model": config.model,
        "revision": core["gates"]["S2"]["revision"],
        "device": config.device,
        "dtype": f"torch.{config.dtype}",
        "status": "complete",
        "gates": {name: {"pass": False} for name in ("S3", "S4", "S5", "S6")},
    }
    gate_file.write_text(json.dumps(measured))
    config.gate_result = str(gate_file)
    assert config.evidence()["gates"]["S4"]["pass"] is False
    for field, bad in [
        ("status", "running"),
        ("model", "other"),
        ("revision", "changed"),
        ("device", "cpu"),
        ("dtype", "torch.float16"),
    ]:
        gate_file.write_text(json.dumps({**measured, field: bad}))
        with pytest.raises(ValueError, match="M2 gates"):
            config.evidence()
    gate_file.write_text(json.dumps({**measured, "gates": {"S3": {"pass": True}}}))
    with pytest.raises(ValueError, match="S3–S6"):
        config.evidence()
