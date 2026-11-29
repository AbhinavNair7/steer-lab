"""Crash recovery and transport regressions; temporary ledgers, no paid calls."""

import asyncio
import json
import threading
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from steer_lab import behaviour_remote, behaviour_ws, cli, ws
from steer_lab.behaviour_budget import Ledger, LimitReached, model_owner
from steer_lab.tiny import tiny_dials, tiny_model


@pytest.mark.parametrize(
    "state,amount", [("reserved", 120), ("reserved", 7200), ("complete", 7200)]
)
def test_m3_startup_ignores_m5_allowance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str, amount: float
) -> None:
    ledger = Ledger(tmp_path / "ledger.sqlite3")
    key = ledger.reserve("seconds", amount, "previous M5 work")
    if state == "complete":
        ledger.finish(key, amount, {})
    before = ledger.snapshot()
    engine = tiny_model()
    loader = Mock(return_value=engine)
    monkeypatch.delenv("STEER_TEST_MODEL", raising=False)
    monkeypatch.setattr(ws, "STATE", tmp_path)
    monkeypatch.setattr(ws, "model_owner", nullcontext)
    monkeypatch.setattr(ws, "load", loader)
    monkeypatch.setattr(ws, "load_dials", lambda *a: tiny_dials())
    with TestClient(ws.create_app()) as client:
        assert client.get("/health").json()["ready"]
        with client.websocket_connect("/ws") as socket:
            socket.send_json({"type": "start"})
            assert socket.receive_json()["type"] == "ready"
    loader.assert_called_once()
    assert ledger.snapshot() == before


def test_stale_local_charge_respects_cap(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.db")
    ledger.reserve("seconds", 7190, "crashed work")
    ledger.reserve("seconds", 10, "remaining allowance")
    with pytest.raises(LimitReached):
        ledger.reserve("seconds", 0.01, "over cap")
    assert ledger.snapshot()["seconds"] == 7200


def test_local_watchdog_reserves_grace_and_keeps_cooperative_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    timer = Mock()
    monkeypatch.setattr("steer_lab.behaviour_budget.threading.Timer", timer)
    monotonic = Mock(side_effect=[100.0, 225.0])
    monkeypatch.setattr("steer_lab.behaviour_budget.time.monotonic", monotonic)
    ledger = Ledger(tmp_path / "ledger.db")
    with ledger.local("test", maximum=120) as deadline:
        assert deadline == 220
        assert ledger.snapshot()["seconds"] == 130
        assert timer.call_args.args[0] == 130
    timer.return_value.start.assert_called_once()
    timer.return_value.cancel.assert_called_once()
    assert ledger.snapshot()["seconds"] == 125


def test_overrun_is_recorded_and_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    ledger = Ledger(tmp_path / "ledger.db")
    key = ledger.reserve("usd", 0.1, "underestimated")
    ledger.finish(key, 0.2, {})
    assert ledger.snapshot()["usd"] == 0.2
    assert "Usage exceeded reservation" in caplog.text


@pytest.mark.parametrize("state", ["reserved", "uncertain"])
def test_usd_unresolved_blocks_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    (tmp_path / ".env").write_text("OPENAI_API_KEY=synthetic-file-value\n")
    monkeypatch.setattr(behaviour_remote, "API_ROOT", tmp_path)
    provider = Mock(side_effect=AssertionError("Must not dispatch"))
    monkeypatch.setattr(behaviour_remote, "OpenAI", provider)
    ledger = Ledger(tmp_path / "ledger.db")
    key = ledger.reserve("usd", 1, "interrupted request")
    if state == "uncertain":
        ledger.finish(key, None, {})
    with pytest.raises(LimitReached):
        behaviour_remote.Interviewer(ledger).ask("test", [], threading.Event())
    provider.assert_not_called()


def test_owner_reconcile_cli_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ledger = Ledger(tmp_path / "ledger.db")
    key = ledger.reserve("usd", 2, "timed out")
    ledger.finish(key, None, {"response_id": "synthetic"})
    for amount, note in [(float("nan"), "checked"), (-1, "checked"), (1, "")]:
        with pytest.raises(ValueError):
            ledger.reconcile_usd(key, amount, note)
    monkeypatch.setattr(
        "sys.argv",
        [
            "steer-lab",
            "reconcile-usd",
            "--ledger",
            str(ledger.path),
            "--entry",
            key,
            "--actual-usd",
            "0.75",
            "--note",
            "Provider billing verified",
        ],
    )
    with model_owner(tmp_path / "model.lock"), pytest.raises(SystemExit):
        cli.main()
    assert ledger.snapshot()["usd"] == 2
    cli.main()
    assert "no provider request made" in capsys.readouterr().out
    row = ledger.snapshot()["entries"][0]
    assert row["state"] == "complete" and row["actual"] == 0.75
    assert json.loads(row["metadata"])["response_id"] == "synthetic"
    assert (
        json.loads(row["metadata"])["owner_reconciliation"]["previous_state"]
        == "uncertain"
    )
    ledger.reserve("usd", 1, "next request")
    with pytest.raises(ValueError):
        ledger.reconcile_usd(key, 0, "Cannot rewrite settled usage")
    seconds = ledger.reserve("seconds", 1, "local")
    with pytest.raises(ValueError):
        ledger.reconcile_usd(seconds, 0, "Wrong kind")


def test_malformed_record_does_not_break_catalog(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    for name, content in {
        "broken": "{",
        "invalid": '{"turns": []}',
        "wrong-type": "null",
    }.items():
        (tmp_path / f"{name}.json").write_text(content)
    from steer_lab.behaviour import STUDY

    valid = json.loads((STUDY / "interview-edith-anxiety-internal.json").read_text())
    (tmp_path / "valid.json").write_text(json.dumps(valid))
    invalid = {**valid, "cost": float("nan")}
    (tmp_path / "nonfinite.json").write_text(json.dumps(invalid))
    socket = Mock(headers={})
    socket.accept = AsyncMock()
    socket.send_json = AsyncMock()
    socket.receive_text = AsyncMock(
        side_effect=['{"type":"list"}', WebSocketDisconnect()]
    )
    asyncio.run(
        behaviour_ws.lab_socket(
            socket,
            tiny_model(),
            asyncio.Lock(),
            Ledger(tmp_path / "ledger.db"),
            tmp_path,
        )
    )
    catalogs = [call.args[0] for call in socket.send_json.call_args_list]
    assert len(catalogs) == 2
    assert all(c["type"] == "catalog" and len(c["runs"]) == 1 for c in catalogs)
    assert catalogs[0]["runs"][0]["id"] == valid["id"]
    assert "Skipping malformed lab record" in caplog.text
    assert (tmp_path / "broken.json").read_text() == "{"


def test_writer_teardown_runtime_error_is_suppressed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    socket = Mock(headers={})
    socket.accept = AsyncMock()
    socket.send_json = AsyncMock()
    socket.receive_text = AsyncMock(side_effect=WebSocketDisconnect())

    async def exercise() -> None:
        original = asyncio.create_task

        def closed_writer(coro: Any) -> asyncio.Task[Any]:
            coro.close()

            async def fail() -> None:
                raise RuntimeError("Cannot send after close")

            return original(fail())

        monkeypatch.setattr("steer_lab.behaviour_ws.asyncio.create_task", closed_writer)

        async def disconnect() -> str:
            await asyncio.sleep(0)
            raise WebSocketDisconnect()

        socket.receive_text = disconnect
        await behaviour_ws.lab_socket(
            socket,
            tiny_model(),
            asyncio.Lock(),
            Ledger(tmp_path / "ledger.db"),
            tmp_path,
        )

    asyncio.run(exercise())


def test_all_usage_rates_come_from_frozen_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rates = {
        "input_per_million": 3.0,
        "cached_input_per_million": 7.0,
        "cache_write_30m_per_million": 11.0,
        "cache_write_12h_per_million": 13.0,
        "output_per_million": 17.0,
    }
    monkeypatch.setattr(behaviour_remote, "PRICES", rates)
    assert behaviour_remote.price_usage(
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
    ) == pytest.approx(0.0145)
