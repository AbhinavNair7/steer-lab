from pathlib import Path
from typing import Any

import pytest
import torch

from steer_lab.build_dials import Questions, Sampler, build_one
from steer_lab.scenes import load_scene
from steer_lab.settings import API_ROOT
from steer_lab.tiny import tiny_model


def test_sampler_cache_reuses_same_measurement_without_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded = tiny_model()
    sampler = Sampler(loaded, 1, tmp_path)
    first = sampler.sample("I feel calm", "hello", seed=42, limit=8)

    def fail(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Cached measurement must not regenerate")

    monkeypatch.setattr("steer_lab.build_dials.reply", fail)
    second = sampler.sample("I feel calm", "hello", seed=42, limit=8)
    assert first["ids"] == second["ids"]
    assert first["nll"] == second["nll"]
    torch.testing.assert_close(first["activation"], second["activation"])
    with pytest.raises(AssertionError, match="regenerate"):
        sampler.sample("I feel calm", "hello", seed=43, limit=8)


def test_build_keeps_failed_holdout_without_tuning_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene = load_scene(API_ROOT / "scenes/patient.json")
    dial = scene.dials[0].model_copy(
        update={"instruction_pairs": [("negative", "positive")] * 16}
    )
    calls: list[dict[str, Any]] = []

    def synthetic(
        self: Sampler,
        system: str,
        question: str,
        *,
        seed: int,
        limit: int,
        direction: Any = None,
        strength: float = 0.0,
    ) -> dict[str, Any]:
        calls.append(
            {"question": question, "seed": seed, "limit": limit, "strength": strength}
        )
        x = 1 + (seed % 7) * 0.02
        if system.endswith("Manner: positive"):
            x += 1
        elif system.endswith("Manner: negative"):
            x -= 1
        x += strength
        return {
            "activation": torch.tensor([x, 0.5]),
            "nll": 0.2 if abs(strength) < 0.2 else 1.3,
            "text": "A synthetic reply.",
            "ids": [3, 4, 5],
            "repetition": 0.3 if question == "held-out-0" and strength > 0 else 0.0,
        }

    monkeypatch.setattr(Sampler, "sample", synthetic)
    questions = Questions(
        neutral_questions=[f"neutral-{i}" for i in range(8)],
        calibration_questions=[f"calibration-{i}" for i in range(6)],
        held_out_questions=[f"held-out-{i}" for i in range(10)],
    )
    record: dict[str, Any] = {
        "id": dial.id,
        "build_fingerprint": "synthetic",
        "status": "running",
    }
    build_one(tiny_model(), scene, dial, questions, 1, record, lambda: None, {})
    assert record["status"] == "complete"
    assert record["automatic_pass"] is False
    assert record["coherent_replies"] == 19
    assert record["held_out"][0]["positive"]["coherent"] is False
    assert record["dial_scales"] == pytest.approx({"negative": 0.12, "positive": 0.12})
    held_out_start = next(
        i for i, call in enumerate(calls) if call["question"].startswith("held-out")
    )
    assert all(
        not c["question"].startswith("calibration") for c in calls[held_out_start:]
    )
    assert all(
        c["limit"] == 64
        for c in calls
        if c["question"].startswith(("held-out", "calibration"))
    )
    assert len(record["calibration_baselines"]) == 6
    assert all(len(baseline) == 3 for baseline in record["calibration_baselines"])


def test_corrupted_sample_cache_fails_without_overwriting_evidence(
    tmp_path: Path,
) -> None:
    import json

    sampler = Sampler(tiny_model(), 1, tmp_path)
    sampler.sample("I feel calm", "hello", seed=42, limit=8)
    path = next(tmp_path.glob("*.json"))
    cached = json.loads(path.read_text())
    cached["sample"]["activation"] = [1.0]
    changed = json.dumps(cached)
    path.write_text(changed)
    with pytest.raises(ValueError, match="shape"):
        sampler.sample("I feel calm", "hello", seed=42, limit=8)
    assert path.read_text() == changed
