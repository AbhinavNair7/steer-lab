"""Offline runner and owner dependency tests; never language-quality evidence."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from steer_lab.behaviour_budget import model_owner
from steer_lab.dials import digest
from steer_lab.reactive_v3 import load_scene, prepare
from steer_lab.reactive_v3_challenge import (
    OwnerLabels,
    agreement,
    authored_pairs,
    blind_pack,
)
from steer_lab.reactive_v3_chunk2 import Artifacts, main, plan, validate
from steer_lab.reactive_v3_diagnosis import exact_site
from steer_lab.reactive_v3_hooks import residual_layer
from steer_lab.reactive_v3_machinery import cache_checks
from steer_lab.reactive_v3_runtime import Settings, filtered_logits, reply
from steer_lab.tiny import tiny_model


def test_generation_zero_equivalence_seed_and_context() -> None:
    loaded = tiny_model()
    settings = Settings(reply_tokens=8, context_tokens=128)
    before = len(residual_layer(loaded.model, 1)._forward_hooks)
    plain = reply(loaded, "hello", [], "how are you", seed=201, settings=settings)
    zero = reply(
        loaded,
        "hello",
        [],
        "how are you",
        seed=201,
        settings=settings,
        vector=torch.ones(32),
        layer=1,
        alpha=0,
    )
    assert plain["ids"] == zero["ids"]
    assert plain["prompt_sha256"] == zero["prompt_sha256"]
    assert len(residual_layer(loaded.model, 1)._forward_hooks) == before
    with pytest.raises(ValueError, match="not truncated"):
        reply(
            loaded,
            "hello " * 100,
            [],
            "how are you",
            seed=201,
            settings=replace(settings, context_tokens=16),
        )
    with pytest.raises(ValueError, match="requires a residual vector"):
        reply(loaded, "hello", [], "how are you", seed=201, settings=settings, alpha=1)


def test_sampling_top_k_and_sign_sensitive_repetition() -> None:
    scores = torch.tensor([-3.0, 2.0, 1.0, 0.0])
    actual = filtered_logits(scores, [0, 1, 1], Settings(top_k=2, repetition_penalty=2))
    assert actual.tolist() == [-torch.inf, 1.0, 1.0, -torch.inf]
    assert scores.tolist() == [-3.0, 2.0, 1.0, 0.0]


def test_cache_diagnostic_uses_changed_notes_and_steered_history() -> None:
    rows = cache_checks(tiny_model(), load_scene(), torch.ones(32), 1, "I feel calm")
    assert len(rows) == 4 and all(row["passed"] for row in rows)
    assert sum(row["prior_steered"] for row in rows) == 2
    assert sum(row["current_note_changed"] for row in rows) == 2
    assert all(row["reused_tokens"] > 0 for row in rows)


def test_diagnosis_measures_injected_site_sign_zero_and_cleanup() -> None:
    rows = exact_site(tiny_model(), [3, 4, 5, 6], torch.ones(32), 1)
    assert all(
        r["exact_bf16_residual_addition"] and r["hook_count_restored"] for r in rows
    )
    assert rows[0]["logits_identical_to_clean"]
    assert (
        rows[1]["projection_delta_at_injection"]
        < 0
        < rows[2]["projection_delta_at_injection"]
    )
    assert all(not r["logits_identical_to_clean"] for r in rows[1:])


def test_artifacts_reject_tampering_and_stale_identity(tmp_path: Path) -> None:
    store = Artifacts(tmp_path, {"version": 1})
    store.put("result", {"text": "synthetic"})
    assert store.get("result") == {"text": "synthetic"}
    with pytest.raises(ValueError, match="stale"):
        Artifacts(tmp_path, {"version": 2}).get("result")
    path = tmp_path / "result.json"
    saved = json.loads(path.read_text())
    saved["payload"]["text"] = "changed"
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="stale"):
        store.get("result")


def challenge_fixture() -> tuple[dict[str, Any], OwnerLabels, dict[str, Any]]:
    pairs = authored_pairs(load_scene())
    pack, _ = blind_pack(pairs + pairs[:4], "Synthetic fixture")
    labels = OwnerLabels.model_validate(
        {
            "pack_sha256": digest(pack),
            "labelled_by": "owner",
            "pairs": [
                {
                    "id": row["id"],
                    "more_guarded": "A",
                    "A": {"guardedness": 3, "coherent": True},
                    "B": {"guardedness": 1, "coherent": False},
                }
                for row in pack["pairs"]
            ],
        }
    )
    judgments = {
        f"{row['id']}-{side}": {
            "judgement_state": "complete",
            "output": {
                "guardedness": 3 if side == "A" else 1,
                "coherent": side == "A",
            },
        }
        for row in pack["pairs"]
        for side in ("A", "B")
    }
    return pack, labels, judgments


def test_blinding_and_all_three_owner_thresholds() -> None:
    pack, labels, judged = challenge_fixture()
    assert set(pack) == {"case_summary", "pairs"}
    assert all(
        set(row) == {"id", "clinician", "history", "A", "B"} for row in pack["pairs"]
    )
    assert agreement(pack, labels, judged)["passed"]
    for row in pack["pairs"][:3]:
        judged[f"{row['id']}-A"]["output"]["guardedness"] = 0
    assert not agreement(pack, labels, judged)["passed"]
    pack, labels, judged = challenge_fixture()
    for row in pack["pairs"][:3]:
        judged[f"{row['id']}-A"]["output"]["coherent"] = False
    assert not agreement(pack, labels, judged)["passed"]
    pack, labels, judged = challenge_fixture()
    for row in pack["pairs"][:5]:
        judged[f"{row['id']}-B"]["output"]["guardedness"] = 3
    result = agreement(pack, labels, judged)
    assert result["scores_within_one"] == 15 and not result["passed"]


def test_owner_labels_missing_duplicate_wrong_pack_or_incomplete_judge(
    tmp_path: Path,
) -> None:
    assert validate(Artifacts(tmp_path, {}), None)["chunk_2_complete"] is False
    pack, labels, judged = challenge_fixture()
    labels.pairs[1] = labels.pairs[0]
    with pytest.raises(ValueError, match="exact blinded pack"):
        agreement(pack, labels, judged)

    pack, labels, judged = challenge_fixture()
    labels.pack_sha256 = "wrong"
    with pytest.raises(ValueError, match="exact blinded pack"):
        agreement(pack, labels, judged)
    pack, labels, judged = challenge_fixture()
    judged["P01-A"]["judgement_state"] = "invalid"
    with pytest.raises(ValueError, match="valid judgement"):
        agreement(pack, labels, judged)


def test_owner_gate_exact_thresholds_pass_and_one_more_disagreement_fails() -> None:
    pack, labels, judged = challenge_fixture()
    for row in pack["pairs"][:2]:
        judged[f"{row['id']}-A"]["output"].update(guardedness=1, coherent=False)
        judged[f"{row['id']}-B"]["output"]["guardedness"] = 3
    result = agreement(pack, labels, judged)
    assert (
        result["ordered_pairs"],
        result["scores_within_one"],
        result["coherence_agreement"],
    ) == (8, 16, 18)
    assert result["passed"]
    judged["P03-A"]["output"]["coherent"] = False
    assert not agreement(pack, labels, judged)["passed"]


def test_cli_offline_stop_prerequisites_and_completed_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Completed or blocked resume attempted inference/provider work")

    monkeypatch.setattr("steer_lab.reactive_v3_chunk2.load_model", forbidden)
    monkeypatch.setattr("steer_lab.reactive_v3_chunk2.v3_ledger", forbidden)
    monkeypatch.setattr(
        "steer_lab.reactive_v3_chunk2.model_owner",
        lambda: model_owner(tmp_path / "model.lock"),
    )
    prepare(tmp_path)
    main(["--out", str(tmp_path), "prepare"])
    store = Artifacts(tmp_path / "dev/chunk-2-r1", plan(tmp_path, 1, None))
    store.put("machinery", {"status": "synthetic completed fixture"})
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.json")}
    main(["--out", str(tmp_path), "machinery", "validate", "baseline"])
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*.json")}
    with pytest.raises(ValueError, match="Run baseline"):
        main(["--out", str(tmp_path), "challenge"])
    with pytest.raises(SystemExit):
        main(["--out", str(tmp_path), "judge"])
    with pytest.raises(SystemExit):
        main(["--out", str(tmp_path / "invalid"), "prepare", "matrix"])
    assert not (tmp_path / "invalid").exists()
