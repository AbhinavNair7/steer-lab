import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Self

import pytest

from steer_lab.behaviour import Character, interview
from steer_lab.behaviour_budget import Ledger, LimitReached
from steer_lab.behaviour_remote import Interviewer, public_input
from steer_lab.behaviour_spec import cases, character_prompt, profiles
from steer_lab.tiny import tiny_model


def test_atomic_budget_and_uncertain_resume(tmp_path: Path) -> None:
    path = tmp_path / "ledger.db"

    def reserve() -> str:
        try:
            return Ledger(path).reserve("usd", 60, "test")
        except LimitReached:
            return "blocked"

    ledger = Ledger(path)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: reserve(), range(2)))
    assert results.count("blocked") == 1
    key = next(r for r in results if r != "blocked")
    ledger.finish(key, None, {"timeout": True})
    with pytest.raises(LimitReached):
        Ledger(path).reserve("usd", 1, "resume")
    assert Ledger(path).snapshot()["usd"] == 60


def test_case_public_isolation() -> None:
    case = cases()[0]
    body = public_input(case.objective, [{"role": "user", "content": "Hello"}])
    assert case.goal not in body
    assert "Sunday" not in body
    assert "detail" not in body
    assert "Sunday" in character_prompt(case, profiles()[0], "neutral")
    assert "eligible" not in json.loads(body)


def test_missing_key_no_spend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "inherited-must-not-be-used")
    monkeypatch.setattr("steer_lab.behaviour_remote.API_ROOT", tmp_path)
    ledger = Ledger(tmp_path / "ledger.db")
    with pytest.raises(ValueError, match="Missing OPENAI_API_KEY"):
        Interviewer(ledger).ask("Synthetic objective", [], threading.Event())
    assert ledger.snapshot()["usd"] == 0


def test_history_fork_stop_and_no_overwrite(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.db")
    char = Character(tiny_model(), ledger)
    case = cases()[0]
    run = interview(
        char,
        Interviewer(ledger, test=True),
        case,
        profiles()[0],
        "neutral",
        7,
        threading.Event(),
        tmp_path / "a.json",
    )
    assert len(run["turns"]) == 4
    prefix = run["turns"][:1]
    fork = interview(
        char,
        Interviewer(ledger, test=True),
        case,
        profiles()[1],
        "prompt",
        7,
        threading.Event(),
        tmp_path / "b.json",
        prefix=prefix,
        parent="a",
    )
    assert fork["turns"][0] == run["turns"][0]
    assert fork["turns"][1]["reply"]["prompt"].count(prefix[0]["reply"]["text"]) >= 1
    assert fork["prefix_turns"] == 1
    stop = threading.Event()
    stop.set()
    stopped = interview(
        char,
        Interviewer(ledger, test=True),
        case,
        profiles()[0],
        "neutral",
        7,
        stop,
        tmp_path / "c.json",
    )
    assert stopped["status"] == "stopped" and not stopped["turns"]
    with pytest.raises(ValueError, match="already exists"):
        interview(
            char,
            Interviewer(ledger, test=True),
            case,
            profiles()[0],
            "neutral",
            7,
            stop,
            tmp_path / "c.json",
        )
    with pytest.raises(ValueError, match="Context cap"):
        char.prompt(case, profiles()[0], "neutral", [], "word " * 1200)


def test_remote_request_privacy_and_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    captured = {}

    class Client:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)
            self.responses = self

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def create(self, **kwargs: Any) -> Any:
            captured.update(kwargs)
            usage = SimpleNamespace(
                input_tokens=100,
                output_tokens=30,
                model_dump=lambda: {"input_tokens": 100, "output_tokens": 30},
            )
            return SimpleNamespace(
                usage=usage,
                id="response-test",
                model="gpt-6.2-sol",
                status="completed",
                output_text="What matters to you?",
            )

    from steer_lab.behaviour_remote import PRICES

    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-test-value")
    (tmp_path / ".env").write_text("OPENAI_API_KEY=synthetic-file-value\n")
    monkeypatch.setattr("steer_lab.behaviour_remote.API_ROOT", tmp_path)
    monkeypatch.setitem(PRICES, "cache_write_12h_per_million", 13.0)
    monkeypatch.setattr("steer_lab.behaviour_remote.OpenAI", Client)
    ledger = Ledger(tmp_path / "ledger.db")
    answer = Interviewer(ledger).ask(cases()[0].objective, [], threading.Event())
    token_bound = len((captured["input"] + captured["instructions"]).encode()) + 512
    assert ledger.snapshot()["entries"][0]["reserved"] == pytest.approx(
        (token_bound * 13.0 + 256 * PRICES["output_per_million"]) / 1e6
    )
    assert captured["api_key"] == "synthetic-file-value"
    assert captured["store"] is False and captured["max_retries"] == 0
    assert captured["base_url"] == "https://api.openai.com/v1"
    assert "Sunday" not in captured["input"] and "detail" not in captured["input"]
    assert "synthetic-test-value" not in json.dumps(ledger.snapshot())
    assert answer["cost"] > 0 and ledger.snapshot()["usd"] == answer["cost"]


def test_timeout_blocks_paid_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Client:
        def __init__(self, **kwargs: Any) -> None:
            self.responses = self

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def create(self, **kwargs: Any) -> Any:
            raise TimeoutError("sensitive-provider-error")

    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-test-value")
    monkeypatch.setattr(
        "steer_lab.behaviour_remote.dotenv_values",
        lambda *a, **k: {"OPENAI_API_KEY": "synthetic-file-value"},
    )
    monkeypatch.setattr("steer_lab.behaviour_remote.OpenAI", Client)
    ledger = Ledger(tmp_path / "ledger.db")
    with pytest.raises(LimitReached, match="billing reservation retained"):
        Interviewer(ledger).ask("fictional objective", [], threading.Event())
    assert "sensitive-provider-error" not in json.dumps(ledger.snapshot())
    with pytest.raises(LimitReached):
        Interviewer(ledger).ask("fictional objective", [], threading.Event())


def test_lab_socket_boundary_and_stop() -> None:
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    from steer_lab.ws import create_app

    with TestClient(create_app(tiny_model())) as client:
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(
                "/lab", headers={"origin": "https://evil.example"}
            ),
        ):
            pass
        with client.websocket_connect("/lab") as ws:
            assert ws.receive_json()["type"] == "catalog"
            ws.send_json(
                {
                    "type": "run",
                    "request_id": "a",
                    "case_id": "edith",
                    "profile_id": "arbitrary",
                    "method": "internal",
                }
            )
            assert ws.receive_json()["type"] == "error"
            ws.send_json(
                {
                    "type": "run",
                    "request_id": "a",
                    "case_id": "edith",
                    "profile_id": "detail-high",
                    "method": "internal",
                }
            )
            ws.send_json({"type": "stop", "request_id": "stale"})
            ws.send_json({"type": "stop", "request_id": "a"})
            events = []
            while True:
                event = ws.receive_json()
                events.append(event)
                if event.get("kind") == "done":
                    assert event["record"]["status"] == "stopped"
                    break
            assert any(e["type"] == "error" for e in events)


def test_experiment_contract_generated() -> None:
    from steer_lab.behaviour import ROOT
    from steer_lab.behaviour_protocol import artifacts

    for name, content in artifacts().items():
        actual = (ROOT / "web/src/lib" / name).read_text()
        if name.endswith(".json"):
            assert json.loads(actual) == json.loads(content)
        else:
            assert actual == content


def test_stop_before_remote_and_local_reservations(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.db")
    stop = threading.Event()
    stop.set()
    with pytest.raises(InterruptedError):
        Interviewer(ledger).ask("objective", [], stop)
    assert not ledger.snapshot()["entries"]
    ledger.reserve("seconds", 120, "crashed work")
    Ledger(tmp_path / "ledger.db").reserve("seconds", 120, "next work")
    assert ledger.snapshot()["seconds"] == 240


def test_cache_and_reasoning_costs_are_counted() -> None:
    from steer_lab.behaviour_remote import price_usage

    assert price_usage(
        {
            "input_tokens": 1000,
            "output_tokens": 500,
            "input_tokens_details": {
                "cached_tokens": 100,
                "cache_write_tokens": 300,
                "cache_write_tokens_details": {
                    "ttl_30m_tokens": 200,
                    "ttl_12h_tokens": 100,
                },
            },
        }
    ) == pytest.approx(0.00721)
    with pytest.raises(ValueError):
        price_usage(
            {
                "input_tokens": 100,
                "output_tokens": 10,
                "input_tokens_details": {"cache_write_tokens": 20},
            }
        )


def test_character_excludes_unknown_and_ineligible_facts() -> None:
    from steer_lab.behaviour_spec import Fact

    case = cases()[0].model_copy(
        update={
            "facts": (
                Fact(id="private", text="PRIVATE_NOT_ELIGIBLE", eligible=False),
                Fact(id="unknown", text="NOT_KNOWN", known=False),
                Fact(id="public", text="I live alone."),
            )
        }
    )
    prompt = character_prompt(case, profiles()[0], "neutral")
    assert "PRIVATE_NOT_ELIGIBLE" not in prompt and "NOT_KNOWN" not in prompt
    assert "I live alone." in prompt


def test_completed_sample_resume_identity(tmp_path: Path) -> None:
    from steer_lab.behaviour_study import sample

    ledger = Ledger(tmp_path / "ledger.db")
    char = Character(tiny_model(), ledger)
    path = tmp_path / "sample.json"
    first = sample(char, cases()[0], profiles()[0], "neutral", 81, path)
    before = ledger.snapshot()
    assert json.dumps(
        sample(char, cases()[0], profiles()[0], "neutral", 81, path), sort_keys=True
    ) == json.dumps(first, sort_keys=True)
    assert ledger.snapshot() == before
    with pytest.raises(ValueError, match="identity differs"):
        sample(char, cases()[0], profiles()[0], "neutral", 82, path)


def test_cancel_after_remote_preserves_question_and_never_generates(
    tmp_path: Path,
) -> None:
    class StopInterviewer(Interviewer):
        def ask(
            self, objective: str, dialogue: list[dict[str, str]], stop: threading.Event
        ) -> dict[str, Any]:
            stop.set()
            return {"question": "What matters?", "cost": 0.001, "model": "test"}

    ledger = Ledger(tmp_path / "ledger.db")
    char = Character(tiny_model(), ledger)
    result = interview(
        char,
        StopInterviewer(ledger),
        cases()[0],
        profiles()[0],
        "neutral",
        81,
        threading.Event(),
        tmp_path / "run.json",
    )
    assert result["status"] == "stopped" and result["cost"] == 0.001
    assert result["pending_question"]["question"] == "What matters?"
    assert not result["turns"] and not ledger.snapshot()["entries"]


def test_stopped_fragment_cannot_be_a_completed_checkpoint(tmp_path: Path) -> None:
    from steer_lab.behaviour import validate_checkpoint

    ledger = Ledger(tmp_path / "ledger.db")
    char = Character(tiny_model(), ledger)
    stop = threading.Event()

    def cancel_on_token(event: dict[str, Any]) -> None:
        if event["kind"] == "token":
            stop.set()

    run = interview(
        char,
        Interviewer(ledger, test=True),
        cases()[0],
        profiles()[0],
        "neutral",
        81,
        stop,
        tmp_path / "stopped.json",
        emit=cancel_on_token,
    )
    assert (
        run["status"] == "stopped" and run["turns"][-1]["reply"]["status"] == "stopped"
    )
    with pytest.raises(ValueError, match="unfinished"):
        validate_checkpoint(run["turns"])
    with pytest.raises(ValueError, match="unfinished"):
        interview(
            char,
            Interviewer(ledger, test=True),
            cases()[0],
            profiles()[0],
            "neutral",
            81,
            threading.Event(),
            tmp_path / "fork.json",
            prefix=run["turns"],
        )
    assert not (tmp_path / "fork.json").exists()


def test_pilot_completed_resume_does_no_work(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from steer_lab import behaviour_pilot

    monkeypatch.setattr("sys.argv", ["pilot", "--run"])

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Completed resume must not load a model")

    monkeypatch.setattr(behaviour_pilot, "load_character", forbidden)
    behaviour_pilot.main()
    assert "no inference, API calls or overwrites" in capsys.readouterr().out


def test_frozen_vector_policy_rejects_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    from steer_lab import behaviour_ws
    from steer_lab.behaviour import STUDY
    from steer_lab.model import LoadedModel

    manifest = json.loads((STUDY / "first-three-manifest.json").read_text())
    model = LoadedModel(None, None, "mps", manifest["model"], manifest["revision"])
    vectors = behaviour_ws.vectors_for(model)
    assert set(vectors) == {
        "detail",
        "cooperation",
        "anxiety",
        "hopefulness",
        "motivation",
    }
    for path in [
        STUDY / "policy.json",
        *STUDY.glob("*-manifest.json"),
        *STUDY.glob("vector-*.json"),
    ]:
        shutil.copyfile(path, tmp_path / path.name)
    monkeypatch.setattr(behaviour_ws, "STUDY", tmp_path)
    path = tmp_path / "vector-anxiety.json"
    data = json.loads(path.read_text())
    data["levels"]["high"] = float("nan")
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        behaviour_ws.vectors_for(model)


def test_fresh_ledger_inherits_snapshot_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from steer_lab import behaviour_budget

    root = tmp_path / "api"
    root.mkdir()
    state = root / ".cache/behaviour-lab"
    evidence = tmp_path / "docs/results/behaviour-lab-v1"
    evidence.mkdir(parents=True)
    previous = Ledger(tmp_path / "old.db")
    key = previous.reserve("usd", 2, "old call")
    previous.finish(key, 0.75, {"usage": "fixture"})
    (evidence / "budget-snapshot.json").write_text(json.dumps(previous.snapshot()))
    monkeypatch.setattr(behaviour_budget, "API_ROOT", root)
    monkeypatch.setattr(behaviour_budget, "STATE", state)
    first = Ledger(state / "ledger.sqlite3")
    assert first.snapshot()["usd"] == 0.75
    assert Ledger(state / "ledger.sqlite3").snapshot()["usd"] == 0.75
    assert len(first.snapshot()["entries"]) == 1


def test_worktrees_share_model_and_budget_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from subprocess import CompletedProcess

    from steer_lab import behaviour_budget

    (tmp_path / "api").mkdir()
    monkeypatch.setattr(
        "steer_lab.behaviour_budget.subprocess.run",
        lambda *a, **k: CompletedProcess([], 0, str(tmp_path / ".git") + "\n", ""),
    )
    assert behaviour_budget.shared_state() == tmp_path / "api/.cache/behaviour-lab"
