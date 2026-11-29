"""Offline chunk-1 contracts; tiny random CPU fixtures are not behavioural evidence."""

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from steer_lab.behaviour_budget import Ledger, LimitReached
from steer_lab.reactive import pilot
from steer_lab.reactive_judge import Judge
from steer_lab.reactive_run import judge_samples, main, require_dose, save
from steer_lab.reactive_v3 import (
    ROOT,
    SCENE,
    Registry,
    V3Judge,
    check,
    file_hash,
    load_scene,
    prepare,
    protocol_path,
    registry_path,
    tuning_registry,
    v3_ledger,
)
from steer_lab.reactive_v3_hooks import (
    Positions,
    capture_residual,
    clean_prefix_length,
    inject_residual,
    residual_layer,
)
from steer_lab.tiny import tiny_model


def test_v3_registry_disjointness_and_matched_tracks() -> None:
    scene = load_scene()
    assert len(scene.registries) == 5
    registry = tuning_registry(scene, "development")
    for script in registry.scripts:
        cold, warm, repair = (script.lines(t) for t in ("cold", "warm", "repair"))
        assert repair[:7] == cold[:7] and repair[8:] == warm[8:]
        for i, request in enumerate(script.requests):
            suffix = f"{request.question} {request.answer_format}"
            assert all(lines[i].endswith(suffix) for lines in (cold, warm, repair))
            assert cold[i] != warm[i]
    for role in ("validation", "calibration", "final-test"):
        with pytest.raises(ValueError, match="Tuning access"):
            tuning_registry(scene, role)
    assert all(
        len(Registry.model_validate_json(registry_path(ref).read_text()).questions) >= 6
        for ref in scene.registries.values()
    )


def test_registry_tampering_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Redirect only the development registry; retain real historical exclusions.
    scene = json.loads(SCENE.read_text())
    ref = scene["registries"]["development"]
    payload = json.loads((ROOT / ref["path"]).read_text())
    payload["questions"][0]["question"] = pilot().positive_control_questions[0]
    registry = tmp_path / "registry.json"
    save(registry, payload)
    ref["sha256"] = file_hash(registry)
    source = tmp_path / "scene.json"
    save(source, scene)
    original = registry_path
    monkeypatch.setattr(
        "steer_lab.reactive_v3.registry_path",
        lambda r: registry if r.path == ref["path"] else original(r),
    )
    with pytest.raises(ValueError, match="historical question"):
        load_scene(source)
    payload["questions"][0]["question"] = payload["questions"][1]["question"]
    save(registry, payload)
    with pytest.raises(ValueError, match="hash"):
        load_scene(source)
    ref["sha256"] = file_hash(registry)
    save(source, scene)
    with pytest.raises(ValueError, match="Duplicate"):
        load_scene(source)


def test_offline_cli_resumes_without_loading_model_or_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Offline command attempted model/provider/legacy ledger access")

    monkeypatch.setattr("steer_lab.reactive_run.load_model", forbidden)
    monkeypatch.setattr("steer_lab.reactive_run.m6_ledger", forbidden)
    monkeypatch.setattr("steer_lab.reactive_judge.dotenv_values", forbidden)
    monkeypatch.setattr("steer_lab.reactive_judge.OpenAI", forbidden)
    main(["--scene", "v3", "--out", str(tmp_path), "prepare", "check"])
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.json")}
    main(["--scene", "v3", "--out", str(tmp_path), "prepare", "check"])
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*.json")}
    assert "offline-check-passed" in capsys.readouterr().out
    text = protocol_path(tmp_path, 1).read_text()
    final = Registry.model_validate_json(
        registry_path(load_scene().registries["final-test"]).read_text()
    )
    assert all(q.question not in text for q in final.questions)
    with pytest.raises(ValueError, match="later chunks"):
        main(["--scene", "v3", "--out", str(tmp_path / "invalid"), "prepare", "matrix"])
    assert not (tmp_path / "invalid").exists()
    with pytest.raises(SystemExit):
        main(["--scene", "v3", "--model", "1.7b", "prepare"])
    with pytest.raises(SystemExit):
        main(["--scene", "v3", "--allow-paid", "prepare"])


def test_protocol_freeze_revisions_and_stale_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare(tmp_path)
    initial = protocol_path(tmp_path, 1).read_bytes()
    from steer_lab.reactive_v3 import source_hashes

    changed = {**source_hashes(), "reactive_v3.py": "changed"}
    monkeypatch.setattr("steer_lab.reactive_v3.source_hashes", lambda: changed)
    with pytest.raises(ValueError, match="Immutable"):
        prepare(tmp_path)
    with pytest.raises(ValueError, match="identity changed"):
        check(tmp_path)
    with pytest.raises(ValueError, match="reason"):
        prepare(tmp_path, version=2)
    prepare(tmp_path, version=2, reason="Synthetic source-change test")
    assert check(tmp_path, version=2)["status"] == "offline-check-passed"
    assert protocol_path(tmp_path, 1).read_bytes() == initial
    with pytest.raises(ValueError, match="historical evidence"):
        prepare(ROOT / "docs/results/reactive-pilot-v2")


def test_v3_unlimited_ledger_still_blocks_uncertain_spend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("steer_lab.reactive_v3.LEDGER", tmp_path / "v3.db")
    ledger = v3_ledger()
    key = ledger.reserve("usd", 1000000, "synthetic reservation")
    ledger.finish(key, 1000000, {})
    local = ledger.reserve("seconds", 1000000, "synthetic local reservation")
    ledger.finish(local, 1000000, {})
    reopened = v3_ledger()
    assert reopened.snapshot()["usd_cap"] is None
    assert reopened.snapshot()["seconds"] == 1000000
    unresolved = reopened.reserve("usd", 1, "uncertain synthetic request")
    reopened.finish(unresolved, None, {})
    with pytest.raises(LimitReached):
        reopened.reserve("usd", 1, "must not dispatch")
    with pytest.raises(ValueError, match="caps are fixed"):
        Ledger(tmp_path / "v3.db")


@pytest.mark.parametrize("alpha", [0.0, 0.5, -0.5])
def test_exact_residual_site_sign_mask_and_removal(alpha: float) -> None:
    loaded = tiny_model()
    model = loaded.model
    ids = torch.tensor([[3, 4, 5, 6, 7, 8]])
    unit = torch.zeros(32)
    unit[0] = 1
    positions = Positions(5, ((1, 3),))
    with torch.inference_mode(), capture_residual(model, 1) as plain:
        baseline = model(ids).logits
    count = len(residual_layer(model, 1)._forward_hooks)
    # Capture is registered AFTER injection to inspect the exact modified site.
    with (
        torch.inference_mode(),
        inject_residual(model, 1, unit, alpha, positions),
        capture_residual(model, 1) as steered,
    ):
        actual = model(ids).logits
    expected = plain[0].clone()
    expected[:, [1, 2, 5], :] += alpha * unit
    torch.testing.assert_close(steered[0], expected, rtol=0, atol=0)
    torch.testing.assert_close(
        (steered[0] - plain[0])[0, [1, 2, 5]] @ unit, torch.full((3,), alpha)
    )
    assert len(residual_layer(model, 1)._forward_hooks) == count
    if alpha == 0:
        torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
    with (
        pytest.raises(RuntimeError, match="fixture failure"),
        inject_residual(model, 1, unit, alpha, positions),
        capture_residual(model, 1),
    ):
        raise RuntimeError("fixture failure")
    assert len(residual_layer(model, 1)._forward_hooks) == count
    with (
        pytest.raises(ValueError, match="zero-based"),
        inject_residual(model, -1, unit, alpha, positions),
    ):
        pass


def test_token_masks_advance_during_cached_decode() -> None:
    loaded = tiny_model()
    ids = torch.tensor([[3, 4, 5, 6]])
    unit = torch.zeros(32)
    unit[0] = 1
    with (
        torch.inference_mode(),
        inject_residual(loaded.model, 1, unit, 0.5, Positions(3)),
        capture_residual(loaded.model, 1) as rows,
    ):
        first = loaded.model(ids[:, :3], use_cache=True)
        loaded.model(ids[:, 3:], past_key_values=first.past_key_values, use_cache=True)
    with torch.inference_mode(), capture_residual(loaded.model, 1) as baseline:
        loaded.model(ids)
    torch.testing.assert_close(rows[0], baseline[0][:, :3], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        rows[1], baseline[0][:, 3:] + 0.5 * unit, rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize(
    "old,new",
    [(Positions(5), Positions(5, ((2, 4),))), (Positions(5, ((1, 3),)), Positions(5))],
)
def test_cache_invalidates_from_earliest_old_or_new_intervention(
    old: Positions, new: Positions
) -> None:
    loaded = tiny_model()
    model = loaded.model
    ids = [3, 4, 5, 6, 7, 8]
    vector = torch.arange(32).float() / 32
    with torch.inference_mode(), inject_residual(model, 1, vector, 0.7, old):
        cached = model(torch.tensor([ids]), use_cache=True).past_key_values
    keep = clean_prefix_length(ids, ids, previous_positions=old, current_positions=new)
    assert keep == min(old.earliest, new.earliest)
    cached.crop(keep - cached.get_seq_length())
    with (
        torch.inference_mode(),
        inject_residual(model, 1, vector, -0.4, new, offset=keep),
        capture_residual(model, 1) as reused,
    ):
        partial = model(
            torch.tensor([ids[keep:]]), past_key_values=cached, use_cache=True
        ).logits
    with (
        torch.inference_mode(),
        inject_residual(model, 1, vector, -0.4, new),
        capture_residual(model, 1) as fresh,
    ):
        full = model(torch.tensor([ids]), use_cache=True).logits
    torch.testing.assert_close(partial, full[:, keep:], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(reused[0], fresh[0][:, keep:], rtol=1e-5, atol=1e-6)
    assert (
        clean_prefix_length(
            ids, [3, 9, 5, 6, 7, 8], previous_positions=old, current_positions=new
        )
        == 1
    )


def test_matrix_requires_positive_dose_verdict_before_model_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for verdict in (None, {}, {"pass": False}, {"pass": 1}):
        if verdict is not None:
            save(tmp_path / "dose-verdict.json", verdict)
        with pytest.raises(ValueError, match="dose matching"):
            require_dose(tmp_path)
    monkeypatch.setattr(
        "steer_lab.reactive_run.m6_ledger", lambda: Ledger(tmp_path / "ledger.db")
    )
    monkeypatch.setattr(
        "steer_lab.reactive_run.model_owner", __import__("contextlib").nullcontext
    )

    def forbidden(*args: Any) -> None:
        pytest.fail("Loaded model before dose gate")

    monkeypatch.setattr("steer_lab.reactive_run.load_model", forbidden)
    with pytest.raises(ValueError, match="dose matching"):
        main(["--out", str(tmp_path), "matrix"])
    from steer_lab.reactive_run import dose_identity

    save(tmp_path / "dose-fit.json", {"levels": []})
    save(tmp_path / "dose-check.json", {"samples": [{"id": "s"}]})
    save(tmp_path / "judgements.json", {"s": {"output": {"guardedness": 2}}})
    save(tmp_path / "vector.json", {"alphas": [[0.8, 0.5]]})
    save(
        tmp_path / "dose-verdict.json",
        {"pass": True, "input_sha256": dose_identity(tmp_path)},
    )
    require_dose(tmp_path)
    save(tmp_path / "vector.json", {"alphas": [[0.8, 0.6]]})
    with pytest.raises(ValueError, match="Stale dose"):
        require_dose(tmp_path)


@pytest.mark.parametrize("ids", [["unknown"], ["f_bess", "f_bess"]])
def test_invalid_fact_ids_retried_and_raw_retained(
    ids: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge = Judge(Ledger(tmp_path / "test.db"), test=True)
    outputs = [ids, ["f_bess"]]
    calls: list[list[str]] = []

    def call(*args: Any) -> dict[str, Any]:
        selected = outputs[len(calls)]
        calls.append(selected)
        output = {
            "guardedness": 2,
            "disclosed": selected,
            "invented": [],
            "assistant_revert": False,
            "coherent": True,
        }
        return {"output": output, "raw": json.dumps(output), "cost": 0, "usage": {}}

    monkeypatch.setattr(judge, "_call", call)
    item = {"id": "x", "clinician": "Tell me about Bess.", "text": "She is fourteen."}
    saved = judge_samples(pilot(), tmp_path, judge, [item])["x"]
    assert len(calls) == 2 and saved["output"]["disclosed"] == ["f_bess"]
    assert json.loads(saved["failed_attempts"][0]["raw"])["disclosed"] == ids
    judge_samples(pilot(), tmp_path, judge, [item])
    assert len(calls) == 2


def test_judge_identity_binds_full_input_spec_and_fixture_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge = Judge(Ledger(tmp_path / "test.db"), test=True)
    data = pilot()
    base = judge.identity(data, "Question", "Reply")
    assert (
        judge.identity(
            data, "Question", "Reply", [{"role": "user", "content": "Earlier"}]
        )
        != base
    )
    changed = data.model_copy(
        update={"case": data.case.model_copy(update={"summary": "Changed context"})}
    )
    assert judge.identity(changed, "Question", "Reply") != base
    assert V3Judge(judge.ledger, test=True).identity(data, "Question", "Reply") != base
    assert Judge(judge.ledger).identity(data, "Question", "Reply") != base
    monkeypatch.setattr("steer_lab.reactive_judge.OUTPUT_TOKENS", 1201)
    assert judge.identity(data, "Question", "Reply") != base
    monkeypatch.setattr("steer_lab.reactive_judge.OUTPUT_TOKENS", 1200)
    monkeypatch.setitem(
        __import__("steer_lab.reactive_judge", fromlist=["REMOTE"]).REMOTE,
        "model",
        "changed-model",
    )
    assert judge.identity(data, "Question", "Reply") != base


def test_legacy_judgement_cache_is_not_silently_reused(tmp_path: Path) -> None:
    judge = Judge(Ledger(tmp_path / "test.db"), test=True)
    save(
        tmp_path / "judgements.json",
        {"x": {"input_sha256": "old-partial-identity", "output": {}}},
    )
    with pytest.raises(ValueError, match="Stale judgement"):
        judge_samples(
            pilot(), tmp_path, judge, [{"id": "x", "clinician": "Q", "text": "A"}]
        )


def test_invalid_judgement_survives_interrupted_retry_and_stops_after_two(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    judge = Judge(Ledger(tmp_path / "test.db"), test=True)
    item = {"id": "x", "clinician": "Q", "text": "A"}
    calls = 0

    def call(*args: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("synthetic interruption")
        return {"output": None, "raw": "invalid fixture", "error": "invalid schema"}

    monkeypatch.setattr(judge, "_call", call)
    with pytest.raises(RuntimeError, match="interruption"):
        judge_samples(pilot(), tmp_path, judge, [item])
    interrupted = json.loads((tmp_path / "judgements.json").read_text())["x"]
    assert interrupted["failed_attempts"][0]["raw"] == "invalid fixture"
    assert interrupted["judgement_state"] == "pending"
    finished = judge_samples(pilot(), tmp_path, judge, [item])["x"]
    assert finished["output"] is None and finished["judgement_state"] == "invalid"
    assert len(finished["failed_attempts"]) == 2
    judge_samples(pilot(), tmp_path, judge, [item])
    assert calls == 3


def test_dose_check_rejects_mismatch_unreachable_and_incoherence() -> None:
    from steer_lab.reactive_report import dose_check

    fit = {
        "levels": [{"state": 0.8, "alpha": 0.5, "prompt_mean": 3, "reachable": True}]
    }
    samples = [{"id": "s", "alpha": 0.5}]
    store = {
        "s": {"output": {"guardedness": 3, "coherent": True, "assistant_revert": False}}
    }
    assert dose_check(fit, samples, store)["pass"] is True
    for field, value in [
        ("guardedness", 1),
        ("coherent", False),
        ("assistant_revert", True),
    ]:
        bad = {"s": {"output": {**store["s"]["output"], field: value}}}
        assert dose_check(fit, samples, bad)["pass"] is False
    fit["levels"][0]["reachable"] = False
    assert dose_check(fit, samples, store)["pass"] is False


def test_judge_cache_binds_schema_and_matrix_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from steer_lab.reactive_judge import Judgement, schema
    from steer_lab.reactive_run import matrix_items

    judge = Judge(Ledger(tmp_path / "test.db"), test=True)
    before = judge.identity(pilot(), "Q", "A")
    original = schema(Judgement)
    monkeypatch.setattr(
        "steer_lab.reactive_judge.schema",
        lambda _: {**original, "description": "new schema version"},
    )
    assert judge.identity(pilot(), "Q", "A") != before
    save(
        tmp_path / "matrix/example.json",
        {
            "id": "example",
            "turns": [
                {"turn": 1, "question": "first", "text": "reply"},
                {"turn": 2, "question": "second", "text": "next"},
            ],
        },
    )
    items = matrix_items(tmp_path)
    assert items[0]["history"] == []
    assert items[1]["history"] == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "reply"},
    ]
    assert not {"alpha", "state", "arm"} & set(items[1]["history"][0])


def test_tuple_output_keeps_auxiliary_values_and_masks() -> None:
    class Block(torch.nn.Module):  # type: ignore[misc]
        def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, str]:
            return hidden + 1, "auxiliary"

    class Decoder(torch.nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList([Block()])

    class Model(torch.nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.model = Decoder()

    model = Model()
    hidden = torch.zeros(1, 4, 3)
    with inject_residual(model, 0, torch.tensor([1.0, 0.0, 0.0]), -2, Positions(3)):
        result, auxiliary = model.model.layers[0](hidden)
    assert auxiliary == "auxiliary"
    assert result[0, :, 0].tolist() == [1.0, 1.0, 1.0, -1.0]
    assert not residual_layer(model, 0)._forward_hooks


@pytest.mark.parametrize(
    "damage", ["edit-protocol", "delete-protocol", "edit-stage", "delete-stage"]
)
def test_protocol_ancestor_integrity_blocks_check_and_append(
    tmp_path: Path, damage: str
) -> None:
    prepare(tmp_path)
    prepare(tmp_path, version=2, reason="fixture revision")
    path = (
        protocol_path(tmp_path, 1)
        if damage.endswith("protocol")
        else tmp_path / "dev/chunk-1-v1.json"
    )
    if damage.startswith("delete"):
        path.unlink()
    else:
        record = json.loads(path.read_text())
        record["reason" if damage.endswith("protocol") else "identity"] = "tampered"
        save(path, record)
    with pytest.raises(ValueError, match="lineage|missing"):
        check(tmp_path, version=2)
    with pytest.raises(ValueError, match="lineage|missing"):
        prepare(tmp_path, version=3, reason="must refuse broken chain")
    assert not protocol_path(tmp_path, 3).exists()
