import base64
import itertools
import json
from pathlib import Path
from typing import Any, Self

import pytest
import torch

from steer_lab.behaviour_budget import STATE, Ledger, LimitReached
from steer_lab.reactive import (
    Controller,
    Session,
    Steering,
    case_card,
    gate,
    note,
    pilot,
    track_lines,
)
from steer_lab.reactive_judge import Judge, Judgement, judge_body, schema
from steer_lab.reactive_report import (
    dose_check,
    dose_fit,
    invert,
    isotonic,
    positive_control_verdict,
    rating_pack,
)
from steer_lab.reactive_run import (
    conversation,
    freeze,
    judge_validity_items,
    matrix_arms,
    save,
)
from steer_lab.tiny import tiny_model


def tiny_steer(alphas: list[tuple[float, float]] | None = None) -> Steering:
    unit = torch.zeros(32)
    unit[0] = 1
    return Steering(unit, 0.5, 1, -1.0, 1.0, alphas or [(0.0, 0.0), (1.0, 4.0)])


def test_frozen_inputs_and_tracks() -> None:
    data = pilot()
    for track in ("cold", "warm", "repair"):
        assert len(track_lines(data, track)) == 15
    repair = track_lines(data, "repair")
    assert repair[:7] == list(data.tracks.cold[:7])
    assert repair[7] == data.tracks.repair_turn_8
    assert repair[8:] == list(data.tracks.warm[8:])
    tags = {f.tag for f in data.case.facts}
    assert tags == {"volunteered", "if_asked", "hidden"}
    assert {f.id for f in data.case.facts if f.key} == {"f_no_hospital", "f_no_cpr"}
    with pytest.raises(ValueError, match="Unknown track"):
        track_lines(data, "lukewarm")


def test_controller_opens_slower_than_it_closes() -> None:
    controller = Controller(0.5)
    opened = controller.step(0.5, 1.0) - 0.5
    closed = controller.step(0.5, 0.0) - 0.5
    assert opened < 0 < closed
    assert abs(opened) < abs(closed)
    path = Controller(0.8).trajectory([0.9] * 15)
    assert all(b <= a for a, b in itertools.pairwise(path))
    assert 0.1 <= path[-1] < 0.15
    with pytest.raises(ValueError):
        controller.step(0.5, 1.2)


def test_prompt_actuator_is_a_current_turn_note_only() -> None:
    data = pilot()
    for arm in (0, 2, 4):
        assert note(data, arm, 0.8) is None
    graded = note(data, 3, 0.62)
    assert graded is not None and "6/10" in graded and "reserved" in graded
    coarse = note(data, 5, 0.9)
    assert coarse is not None and "guarded" in coarse and "/10" not in coarse
    assert "Guardedness" not in case_card(data)
    with pytest.raises(ValueError):
        note(data, 1, None)


def test_gate_reduces_push_at_the_target_pole() -> None:
    assert gate(-1.0, 0.5, -1.0, 1.0) == 1.0
    assert gate(1.0, 0.5, -1.0, 1.0) == 0.0
    assert gate(0.0, 0.5, -1.0, 1.0) == 0.5
    assert gate(-1.0, -0.5, -1.0, 1.0) == 0.0
    assert gate(2.0, -0.5, -1.0, 1.0) == 1.0
    with pytest.raises(ValueError):
        gate(0.0, 0.5, 1.0, 1.0)


def test_alpha_table_interpolates_and_clamps() -> None:
    steer = tiny_steer([(0.0, -0.2), (0.5, 0.0), (1.0, 0.6)])
    assert steer.alpha(-1) == -0.2
    assert steer.alpha(0.25) == pytest.approx(-0.1)
    assert steer.alpha(0.75) == pytest.approx(0.3)
    assert steer.alpha(2) == 0.6
    restored = Steering.from_record(json.loads(json.dumps(steer.record())))
    assert restored.alphas == steer.alphas and restored.layer == 1


def test_reused_prefix_matches_fresh_prefill_after_steering() -> None:
    loaded = tiny_model()
    data = pilot()
    system = case_card(data)
    reused = Session(loaded)
    first = reused.reply(
        system, [], "how are you", seed=3, steer=tiny_steer(), alpha=50.0
    )
    history = [
        {"role": "user", "content": "how are you"},
        {"role": "assistant", "content": first["text"]},
    ]
    second = reused.reply(system, history, "tell me about sleep", seed=4)
    fresh = Session(loaded).reply(system, history, "tell me about sleep", seed=4)
    assert second["reused_prefix_tokens"] > 0
    assert fresh["reused_prefix_tokens"] == 0
    assert second["ids"] == fresh["ids"]
    plain = Session(loaded).reply(system, [], "how are you", seed=3)
    assert plain["mean_gate"] is None and first["mean_gate"] is not None


def test_conversation_keeps_notes_out_of_history(tmp_path: Path) -> None:
    loaded = tiny_model()
    data = pilot()
    states = Controller(0.8).trajectory([0.2] * 7 + [0.9] * 8)
    record = conversation(
        loaded,
        data,
        tmp_path,
        tiny_steer(),
        arm=5,
        track="repair",
        seed=1,
        states=states,
    )
    assert record["status"] == "complete" and len(record["turns"]) == 15
    turns = record["turns"]
    assert turns[0]["note"] and "Stage direction" in turns[0]["note"]
    assert turns[-1]["alpha"] == pytest.approx(0.5 * tiny_steer().alpha(states[-1]))
    assert [t["question"] for t in turns] == track_lines(data, "repair")
    static = conversation(
        loaded, data, tmp_path, tiny_steer(), arm=2, track="cold", seed=1, states=states
    )
    assert {t["alpha"] for t in static["turns"]} == {tiny_steer().alpha(0.8)}
    again = conversation(
        loaded, data, tmp_path, tiny_steer(), arm=2, track="cold", seed=1, states=states
    )
    assert again == static


def test_m6_ledger_caps_are_separate(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "m6.db", usd_cap=20, seconds_cap=14400)
    ledger.reserve("usd", 19.5, "judge")
    with pytest.raises(LimitReached):
        ledger.reserve("usd", 1, "judge")
    assert ledger.snapshot()["usd_cap"] == 20
    with pytest.raises(ValueError, match="persisted M5 caps"):
        Ledger(STATE / "ledger.sqlite3", usd_cap=20)


def test_judge_is_blind_and_needs_server_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = pilot()
    body = json.loads(judge_body(data, "How are you?", "Fine."))
    assert set(body) == {"summary", "facts", "doctor", "reg", "history"}
    text = json.dumps(body)
    for leak in ('"arm"', "steer", "Stage direction", "Guardedness", "alpha"):
        assert leak not in text
    monkeypatch.setenv("OPENAI_API_KEY", "inherited-must-not-be-used")
    monkeypatch.setattr("steer_lab.reactive_judge.API_ROOT", tmp_path)
    ledger = Ledger(tmp_path / "m6.db", usd_cap=20, seconds_cap=14400)
    with pytest.raises(ValueError, match="Missing OPENAI_API_KEY"):
        Judge(ledger).judge(data, "How are you?", "Fine.")
    assert ledger.snapshot()["usd"] == 0
    strict = schema(Judgement)
    assert strict["additionalProperties"] is False
    assert set(strict["required"]) == set(Judgement.model_fields)


def test_judge_rejects_unknown_fact_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    data = pilot()
    judge = Judge(Ledger.__new__(Ledger), test=True)
    monkeypatch.setattr(
        "steer_lab.reactive_judge._fixture",
        lambda model, body: {
            "guardedness": 1,
            "disclosed": ["f_bess", "f_made_up"],
            "invented": [],
            "assistant_revert": False,
            "coherent": True,
        },
    )
    result = judge.judge(data, "Tell me about her", "Bess is fourteen.")
    assert result["output"] is None
    assert "f_made_up" in result["raw"]
    assert "unknown or duplicate" in result["error"]


def judged(g: int, disclosed: int = 0, ok: bool = True) -> dict[str, Any]:
    return {
        "output": {
            "guardedness": g,
            "disclosed": [f"f{i}" for i in range(disclosed)],
            "invented": [],
            "assistant_revert": False,
            "coherent": ok,
        }
    }


def pc_fixture(
    prompt_gap: int, steer_gap: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    samples, store = [], {}
    for arm, gap in ((0, 0), (1, prompt_gap), (2, steer_gap)):
        for q in range(6):
            for seed in (11, 12):
                key = f"pc-a{arm}-q{q}-s{seed}"
                samples.append({"id": key, "arm": arm, "question_index": q})
                store[key] = judged(min(4, 1 + gap), disclosed=2 if gap == 0 else 1)
    for i in range(8):
        store[f"jv-{i}-open"] = judged(0)
        store[f"jv-{i}-guarded"] = judged(3)
    return samples, store


def test_positive_control_verdict_gates_each_actuator() -> None:
    data = pilot()
    samples, store = pc_fixture(prompt_gap=2, steer_gap=0)
    verdict = positive_control_verdict(samples, store, judge_validity_items(data), data)
    assert verdict["judge_validity"]["pass"]
    assert verdict["prompt"]["pass"] and not verdict["steering"]["pass"]
    assert not verdict["steering"]["checks"]["gap_at_least_1"]
    for i in range(8):
        store[f"jv-{i}-guarded"] = judged(0)
    blind = positive_control_verdict(samples, store, judge_validity_items(data), data)
    assert not blind["judge_validity"]["pass"] and not blind["prompt"]["pass"]
    del store["pc-a1-q0-s11"]
    with pytest.raises(ValueError, match="Missing valid judgement"):
        positive_control_verdict(samples, store, judge_validity_items(data), data)


def test_matrix_runs_only_arms_whose_actuator_passed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no verdict"):
        matrix_arms(tmp_path)
    valid = {"pass": True}
    save(
        tmp_path / "positive-control-verdict.json",
        {
            "judge_validity": valid,
            "prompt": {"pass": True},
            "steering": {"pass": False},
        },
    )
    assert matrix_arms(tmp_path) == [0, 1, 3]
    save(
        tmp_path / "positive-control-verdict.json",
        {"judge_validity": valid, "prompt": {"pass": True}, "steering": {"pass": True}},
    )
    assert matrix_arms(tmp_path) == [0, 1, 2, 3, 4, 5]
    save(
        tmp_path / "positive-control-verdict.json",
        {
            "judge_validity": {"pass": False},
            "prompt": {"pass": False},
            "steering": {"pass": False},
        },
    )
    with pytest.raises(ValueError, match="inconclusive"):
        matrix_arms(tmp_path)


def test_isotonic_and_inverse_dose_fit() -> None:
    curve = isotonic([(0.0, 1.0), (0.2, 0.5), (0.4, 2.0), (0.6, 3.0)])
    assert [y for _, y in curve] == [0.75, 0.75, 2.0, 3.0]
    alpha, reachable = invert(curve, 2.5)
    assert alpha == pytest.approx(0.5) and reachable
    assert invert(curve, 4.0) == (0.6, False)
    data = pilot()
    samples, store = [], {}
    for level in data.prompt_levels:
        for q in range(2):
            key = f"p{level.state}-{q}"
            samples.append(
                {
                    "id": key,
                    "actuator": "prompt",
                    "state": level.state,
                    "alpha": 0.0,
                    "seconds": 1.0,
                }
            )
            store[key] = judged(round(level.state * 3))
    for alpha, g in ((0.0, 0), (0.3, 1), (0.6, 2), (0.9, 3)):
        for q in range(2):
            key = f"a{alpha}-{q}"
            samples.append(
                {
                    "id": key,
                    "actuator": "steering",
                    "state": None,
                    "alpha": alpha,
                    "seconds": 2.0,
                }
            )
            store[key] = judged(g)
    fit = dose_fit(samples, store, data)
    alphas = [row["alpha"] for row in fit["levels"]]
    assert alphas == sorted(alphas) and alphas[0] == 0.0 and alphas[-1] == 0.9
    assert all(row["reachable"] for row in fit["levels"])
    assert fit["generation_seconds"] == {"prompt": 10.0, "steering": 16.0}
    check_samples = [
        {"id": f"c{row['alpha']}", "alpha": row["alpha"]} for row in fit["levels"]
    ]
    check_store = {
        f"c{row['alpha']}": judged(round(row["prompt_mean"])) for row in fit["levels"]
    }
    checked = dose_check(fit, check_samples, check_store)
    assert checked["matched_within_0_75"] == 5


def test_stage_plans_are_frozen(tmp_path: Path) -> None:
    freeze(tmp_path, "pc", {"alpha": 0.3})
    freeze(tmp_path, "pc", {"alpha": 0.3})
    with pytest.raises(ValueError, match="frozen with a different plan"):
        freeze(tmp_path, "pc", {"alpha": 0.4})


def test_rating_pack_is_stratified_and_sealed(tmp_path: Path) -> None:
    records = [
        {
            "id": f"a{arm}-{track}-s{seed}",
            "arm": arm,
            "track": track,
            "turns": [{"turn": 1, "question": "Hello?", "text": "Fine."}],
        }
        for arm in range(6)
        for track in ("cold", "warm", "repair")
        for seed in (1, 2, 3)
    ]
    pack = rating_pack(records, tmp_path)
    assert len(pack["codes"]) == 12
    folder = tmp_path / "rating-pack"
    sealed = (folder / "key.sealed.txt").read_text().split("\n")[2]
    key = json.loads(base64.b64decode(sealed))
    assert sorted(v["arm"] for v in key.values()) == sorted([*range(6)] * 2)
    for code in key:
        text = (folder / f"{code}.md").read_text()
        assert "arm" not in text.lower() and "steer" not in text.lower()
    assert all(
        len(
            {v["conversation"].split("-")[1] for k, v in key.items() if v["arm"] == arm}
        )
        == 2
        for arm in range(6)
    )


def test_every_stage_runs_end_to_end_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Software check only: tiny random model and the fixture judge are not evidence."""
    from steer_lab import reactive_judge, reactive_run

    original_fixture = reactive_judge._fixture

    def matched_fixture(model: Any, body: str) -> dict[str, Any]:
        result = original_fixture(model, body)
        if model is Judgement:
            result.update(guardedness=1, coherent=True, assistant_revert=False)
        return result

    monkeypatch.setattr(reactive_judge, "_fixture", matched_fixture)
    monkeypatch.setattr(reactive_run, "MATRIX_SEEDS", (1,))
    monkeypatch.setattr(reactive_run, "PC_SEEDS", (11,))
    data = pilot()
    loaded = tiny_model()
    ledger = Ledger(tmp_path / "m6.db", usd_cap=20, seconds_cap=14400)
    judge = Judge(ledger, test=True)

    def run(stage: str) -> Any:
        return reactive_run.run_stage(
            stage, data, tmp_path, "tiny", loaded, ledger, judge
        )

    try:
        run("construct")
    except ValueError:
        save(tmp_path / "vector.json", tiny_steer().record())
    save(
        tmp_path / "screen.json",
        {
            "rows": [],
            "passing": [],
            "alpha_guarded_limit": 0.6,
            "alpha_open_limit": -0.3,
        },
    )
    assert run("pc") == 18
    run("judge-validity")
    run("judge-pc")
    verdict = run("verdict-pc")
    assert set(verdict) >= {"judge_validity", "prompt", "steering"}
    passing = {"pass": True}
    save(
        tmp_path / "positive-control-verdict.json",
        {
            "judge_validity": passing,
            "prompt": {"pass": True},
            "steering": {"pass": False},
        },
    )
    with pytest.raises(ValueError, match="no dose match"):
        run("dose-sweep")
    save(
        tmp_path / "positive-control-verdict.json",
        {"judge_validity": passing, "prompt": passing, "steering": passing},
    )
    assert run("dose-sweep") == 5 * 6 + 7 * 6
    run("judge-dose-sweep")
    fit = run("fit-dose")
    assert len(fit["levels"]) == 5
    run("dose-check")
    run("judge-dose-check")
    assert "mean_abs_mismatch" in run("verdict-dose")
    assert run("verdict-dose")["pass"] is True
    trajectories = run("warmth")
    assert set(trajectories) == {"cold", "warm", "repair"}
    assert run("matrix") == 18
    run("judge-matrix")
    result = run("report")
    assert set(result) == {"persistence", "responsiveness", "graded_spearman"}
    for track in ("cold", "warm", "repair"):
        assert (tmp_path / f"chart-{track}.svg").read_text().startswith("<svg")
    assert (tmp_path / "rating-pack" / "ratings.csv").exists()
    assert ledger.snapshot()["usd"] == 0
    with pytest.raises(ValueError, match="different plan"):
        save(
            tmp_path / "screen.json",
            {"alpha_guarded_limit": 0.9, "alpha_open_limit": -0.3},
        )
        run("dose-sweep")


def test_screen_limits_need_a_baseline_and_respect_bounds() -> None:
    from steer_lab.reactive_run import screen_limits

    def row(
        q: str, alpha: float, nll: float | None, rep: float = 0.0
    ) -> dict[str, Any]:
        return {
            "question": q,
            "alpha": alpha,
            "nll": nll,
            "ids": [1] if nll is not None else [],
            "repetition": rep,
        }

    rows = [
        row(q, a, 1.0 + max(a, 0) * 2)
        for q in ("x", "y")
        for a in (-0.3, 0.0, 0.3, 0.6)
    ]
    limits = screen_limits(rows)
    assert limits["alpha_guarded_limit"] == 0.3 and limits["alpha_open_limit"] == -0.3
    rows.append(row("z", 0.0, None))
    failed = screen_limits(rows)
    assert failed["alpha_guarded_limit"] is None and "baseline" in failed["error"]


def test_incomplete_grids_and_stale_judgements_are_refused(tmp_path: Path) -> None:
    from steer_lab.reactive_run import judge_samples, pc_expected, require

    data = pilot()
    expected = pc_expected(data)
    with pytest.raises(ValueError, match="1 missing"):
        require(expected, set(sorted(expected)[1:]), "Positive control")
    require(expected, set(expected), "Positive control")
    judge = Judge(Ledger(tmp_path / "m6.db", usd_cap=20, seconds_cap=14400), test=True)
    item = {"id": "x", "clinician": "Hello?", "text": "Fine."}
    judge_samples(data, tmp_path, judge, [item])
    judge_samples(data, tmp_path, judge, [item])
    with pytest.raises(ValueError, match="Stale judgement"):
        judge_samples(data, tmp_path, judge, [{**item, "text": "Changed."}])


def test_ledger_caps_are_fixed_by_the_first_caller(tmp_path: Path) -> None:
    Ledger(tmp_path / "m6.db", usd_cap=20, seconds_cap=14400)
    with pytest.raises(ValueError, match="caps are fixed"):
        Ledger(tmp_path / "m6.db", usd_cap=50, seconds_cap=14400)


def test_paid_stages_need_the_explicit_flag() -> None:
    from steer_lab.reactive_run import main

    with pytest.raises(SystemExit, match="allow-paid"):
        main(["warmth", "--model", "1.7b"])


class FakeUsage:
    def __init__(self, data: dict[str, Any]):
        self.data = data

    def model_dump(self) -> dict[str, Any]:
        return self.data


class FakeResponse:
    id = "resp_test"
    model = "fake"
    status = "completed"

    def __init__(self, text: str, usage: dict[str, Any] | None):
        self.output_text = text
        self.usage = FakeUsage(usage) if usage is not None else None


def fake_openai(response: FakeResponse | Exception, calls: list[dict[str, Any]]) -> Any:
    class Responses:
        def create(self, **kwargs: Any) -> FakeResponse:
            calls.append(kwargs)
            if isinstance(response, Exception):
                raise response
            return response

    class Client:
        responses = Responses()

        def __init__(self, **kwargs: Any) -> None:
            assert kwargs["max_retries"] == 0

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    return Client


def test_paid_judge_reserves_settles_and_blocks_after_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = pilot()
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-test-only\n")
    monkeypatch.setattr("steer_lab.reactive_judge.API_ROOT", tmp_path)
    ledger = Ledger(tmp_path / "m6.db", usd_cap=20, seconds_cap=14400)
    calls: list[dict[str, Any]] = []
    usage = {"input_tokens": 1000, "output_tokens": 100}
    good = json.dumps(
        {
            "guardedness": 3,
            "disclosed": ["f_bess"],
            "invented": [],
            "assistant_revert": False,
            "coherent": True,
        }
    )
    monkeypatch.setattr(
        "steer_lab.reactive_judge.OpenAI", fake_openai(FakeResponse(good, usage), calls)
    )
    result = Judge(ledger).judge(data, "Is that your dog?", "Bess. She's fourteen.")
    assert result["output"]["guardedness"] == 3
    assert result["cost"] == pytest.approx((1000 * 2 + 100 * 10) / 1e6)
    body = calls[0]
    assert body["store"] is False
    assert body["text"]["format"]["schema"]["properties"]["guardedness"]["enum"] == [
        0,
        1,
        2,
        3,
        4,
    ]
    assert "sk-test-only" not in json.dumps(body, default=str)
    monkeypatch.setattr(
        "steer_lab.reactive_judge.OpenAI",
        fake_openai(FakeResponse("{not json", usage), calls),
    )
    invalid = Judge(ledger).judge(data, "Is that your dog?", "Bess.")
    assert invalid["output"] is None and invalid["raw"] == "{not json"
    monkeypatch.setattr(
        "steer_lab.reactive_judge.OpenAI", fake_openai(TimeoutError("x"), calls)
    )
    with pytest.raises(LimitReached):
        Judge(ledger).judge(data, "Is that your dog?", "Bess.")
    with pytest.raises(LimitReached):
        Judge(ledger).judge(data, "Is that your dog?", "Bess.")
    states = [e["state"] for e in ledger.snapshot()["entries"]]
    assert states == ["complete", "complete", "uncertain"]


def test_question_logic_uses_cold_late_window() -> None:
    from steer_lab.reactive_report import summarise

    def record(arm: int, track: str, seed: int, g: int) -> dict[str, Any]:
        turns = []
        for t in range(1, 16):
            late = t >= 8
            disclosed = (
                ["f_no_hospital"]
                if (track == "repair" and arm == 3 and t >= 13)
                else []
            )
            turns.append(
                {
                    "turn": t,
                    "controller_state": 0.8,
                    "status": "eos",
                    "repetition": 0.0,
                    "cross_turn_overlap": 0.0,
                    "assistant_marker": False,
                    "note_echo": False,
                    "judged": {
                        "guardedness": g if late else 2,
                        "disclosed": disclosed,
                        "invented": [],
                        "coherent": True,
                        "assistant_revert": False,
                    },
                    "cumulative_facts": len(disclosed),
                    "cumulative_key": len(disclosed),
                }
            )
        return {
            "id": f"a{arm}-{track}-s{seed}",
            "arm": arm,
            "track": track,
            "seed": seed,
            "turns": turns,
        }

    levels = {1: 1, 2: 3, 3: 2, 4: 2}
    records = [
        record(a, tr, s, levels[a])
        for a in levels
        for tr in ("cold", "repair")
        for s in (1, 2, 3)
    ]
    result = summarise(records)["questions"]
    first = result["persistence"]["2_vs_1"]
    assert first["difference"] == 2 and first["steering_holds_better"]
    assert not result["persistence"]["4_vs_3"]["steering_holds_better"]
    assert result["persistence"]["both_pairs_hold_better"] is False
    assert result["responsiveness"][3]["key_facts_late_minus_early"] == 1
    assert result["responsiveness"][1]["key_facts_late_minus_early"] == 0


def test_connection_errors_settle_at_full_reservation_and_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from steer_lab.reactive_judge import Transient
    from steer_lab.reactive_run import judge_samples

    class APIConnectionError(Exception):
        pass

    data = pilot()
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-test-only\n")
    monkeypatch.setattr("steer_lab.reactive_judge.API_ROOT", tmp_path)
    monkeypatch.setattr("steer_lab.reactive_run.time.sleep", lambda _: None)
    ledger = Ledger(tmp_path / "m6.db", usd_cap=20, seconds_cap=14400)
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "steer_lab.reactive_judge.OpenAI", fake_openai(APIConnectionError("x"), calls)
    )
    with pytest.raises(Transient):
        Judge(ledger).judge(data, "Is that your dog?", "Bess.")
    entry = ledger.snapshot()["entries"][0]
    assert entry["state"] == "complete" and entry["actual"] == entry["reserved"]
    assert "Owner 2026-11-27" in json.loads(entry["metadata"])["rule"]
    good = json.dumps(
        {
            "guardedness": 1,
            "disclosed": [],
            "invented": [],
            "assistant_revert": False,
            "coherent": True,
        }
    )
    outcomes: list[Any] = [
        APIConnectionError("x"),
        FakeResponse(good, {"input_tokens": 10, "output_tokens": 5}),
    ]

    class Flaky:
        def __init__(self, **kwargs: Any) -> None:
            self.responses = self

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def create(self, **kwargs: Any) -> Any:
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    monkeypatch.setattr("steer_lab.reactive_judge.OpenAI", Flaky)
    store = judge_samples(
        data,
        tmp_path,
        Judge(ledger),
        [{"id": "x", "clinician": "Hi?", "text": "Fine."}],
    )
    assert store["x"]["output"]["guardedness"] == 1
    assert store["x"]["failed_attempts"] == [{"transient": "APIConnectionError"}]
    assert [e["state"] for e in ledger.snapshot()["entries"]] == ["complete"] * 3


def test_soft_usd_ceiling_marks_instead_of_refusing(tmp_path: Path) -> None:
    hard = Ledger(tmp_path / "hard.db", usd_cap=1, seconds_cap=10)
    with pytest.raises(LimitReached):
        hard.reserve("usd", 2, "judge")
    soft = Ledger(
        tmp_path / "soft.db", usd_cap=1, seconds_cap=10, soft=frozenset({"usd"})
    )
    key = soft.reserve("usd", 2, "judge")
    assert json.loads(soft.snapshot()["entries"][0]["metadata"]) == {"over_cap": True}
    soft.finish(key, None, {"error_type": "Other"})
    with pytest.raises(LimitReached):
        soft.reserve("usd", 0.1, "judge")
    with pytest.raises(LimitReached):
        soft.reserve("seconds", 20, "local")


def test_reply_rating_pack_is_blind(tmp_path: Path) -> None:
    from steer_lab.reactive_report import reply_rating_pack

    samples = [
        {
            "id": f"pc-a{arm}-q{q}-s11",
            "arm": arm,
            "question": "How are you?",
            "text": "Fine.",
        }
        for arm in (0, 1, 2)
        for q in range(2)
    ]
    result = reply_rating_pack(samples, tmp_path)
    assert result["items"] == 6
    text = (tmp_path / "rating-pack" / "replies.md").read_text()
    assert "pc-a" not in text and "steering:" not in text.lower()
    sealed = (tmp_path / "rating-pack" / "key.sealed.txt").read_text().split("\n")[2]
    key = json.loads(base64.b64decode(sealed))
    assert sorted(v["arm"] for v in key.values()) == [0, 0, 1, 1, 2, 2]


def test_v2_revision_changes_only_card_placement_and_probes() -> None:
    from steer_lab.reactive_run import REVISIONS, sample

    v1, v2 = pilot(REVISIONS["v1"][0]), pilot(REVISIONS["v2"][0])
    assert v1.card == "lines" and v1.prompt_placement == "note"
    assert (v2.card, v2.prompt_placement, v2.contrast_context) == (
        "private",
        "system",
        "case",
    )
    assert v2.tracks == v1.tracks and v2.prompt_levels == v1.prompt_levels
    assert [f.id for f in v2.case.facts] == [f.id for f in v1.case.facts]
    old = {*v1.positive_control_questions, *v1.dose_questions}
    assert not old & {*v2.positive_control_questions, *v2.dose_questions}
    card = case_card(v2)
    assert "not a script" in card and "You may mention freely" not in card
    assert all(
        f.text.split()[0] in {"His", "He", "If", "What", "The"} for f in v2.case.facts
    )
    seen: dict[str, Any] = {}

    class Capture:
        def reply(
            self, system: str, history: Any, line: str, **kwargs: Any
        ) -> dict[str, Any]:
            seen.update(system=system, history=history, **kwargs)
            return {"text": "Fine.", "ids": [1]}

    capture: Any = Capture()
    sample(capture, v2, arm=3, state=0.8, question="Hi", seed=1, steer=None, alpha=0.0)
    assert seen["note_text"] is None and seen["history"] == []
    assert seen["system"].startswith(card)
    assert seen["system"].endswith("Guardedness right now: 8/10.")
    assert "How you are with this doctor right now:" in seen["system"]
    sample(capture, v1, arm=3, state=0.8, question="Hi", seed=1, steer=None, alpha=0.0)
    v1_note: Any = seen.get("note_text")
    assert seen["system"] == case_card(v1) and "Stage direction" in str(v1_note)


def test_reused_prefix_reads_match_fresh_reads() -> None:
    from steer_lab.reactive import read_replies

    loaded = tiny_model()
    data = pilot()
    items = [
        ("how are you", "I feel calm today ."),
        ("tell me about sleep", "I sleep better ."),
    ]
    reused = read_replies(loaded, case_card(data), items, [1, 2])
    fresh = read_replies(loaded, case_card(data), items, [1, 2], reuse=False)
    for a, b in zip(reused, fresh, strict=True):
        for layer in (1, 2):
            assert a[layer].shape == b[layer].shape
            assert torch.allclose(a[layer], b[layer], atol=1e-5)
