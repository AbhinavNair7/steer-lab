import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from steer_lab.tiny import tiny_model
from steer_lab.ws import create_app


def test_generation_failure_releases_session(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise LookupError("unexpected model failure")

    monkeypatch.setattr("steer_lab.session.tokens", fail)
    with TestClient(create_app(tiny_model())) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "start"})
            assert ws.receive_json()["type"] == "ready"
            ws.send_json({"type": "say", "text": "hello"})
            event = ws.receive_json()
            while event["type"] != "error":
                event = ws.receive_json()
            assert event["type"] == "error"
            assert "unexpected model failure" not in event["message"]
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "start"})
            assert ws.receive_json()["type"] == "ready"


def test_real_tiny_engine_streams_and_rejects_unavailable_controls() -> None:
    with (
        TestClient(create_app(tiny_model())) as client,
        client.websocket_connect("/ws") as ws,
    ):
        ws.send_json({"type": "start"})
        assert ws.receive_json()["type"] == "ready"
        ws.send_json({"type": "set_dials", "values": {"anxiety": 1}})
        assert ws.receive_json()["type"] == "error"
        ws.send_json({"type": "say", "text": "hello how are you", "limit": 12})
        events = []
        while (event := ws.receive_json())["type"] != "done":
            events.append(event)
        assert any(e["type"] == "token" for e in events)
        stats = next(e for e in events if e["type"] == "stats")
        assert stats["model"] == "tiny-random-test-only"
        assert stats["tokens_per_second"] > 0
        assert stats["generated_tokens"] <= 12
        ws.send_json({"type": "say", "text": "and now", "limit": 2})
        while (event := ws.receive_json())["type"] != "done":
            assert event["type"] != "error"


def test_cross_site_websocket_rejected() -> None:
    with (
        TestClient(create_app(tiny_model())) as client,
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect("/ws", headers={"origin": "https://example.com"}),
    ):
        pass


def test_unconfigured_model_refuses_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    from steer_lab.settings import Settings

    monkeypatch.setattr(
        "steer_lab.ws.settings", lambda: Settings(scene_file="scenes/patient.json")
    )
    monkeypatch.setenv("STEER_MODEL", "must-not-bypass-evidence")
    with pytest.raises(ValueError, match="No model selected"), TestClient(create_app()):
        pass


def test_rewind_and_second_case_through_websocket() -> None:
    from steer_lab.protocol import SERVER

    with (
        TestClient(create_app(tiny_model())) as client,
        client.websocket_connect("/ws") as ws,
    ):

        def done() -> dict[str, object]:
            while True:
                event = ws.receive_json()
                SERVER.validate_python(event)
                assert event["type"] != "error"
                if event["type"] == "done":
                    return dict(event)

        ws.send_json({"type": "start", "case_id": "poor-sleep"})
        ready = ws.receive_json()
        assert ready["case_id"] == "poor-sleep"
        assert any(line["id"] == "sheet:caffeine" for line in ready["lines"])
        ws.send_json({"type": "say", "text": "hello", "seed": 1, "limit": 8})
        first = done()
        ws.send_json({"type": "rewind", "token": first["reply_start"]})
        replay = done()
        assert replay["text"] == first["text"]
        ws.send_json({"type": "rewind", "token": 0})
        assert ws.receive_json()["type"] == "error"
        ws.send_json({"type": "start", "case_id": "pressure-review"})
        assert ws.receive_json()["case_id"] == "pressure-review"
        ws.send_json({"type": "rewind", "token": first["reply_start"]})
        assert ws.receive_json()["type"] == "error"


def test_stop_then_new_turn_and_one_session_lock() -> None:
    with TestClient(create_app(tiny_model())) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "start"})
            assert ws.receive_json()["type"] == "ready"
            with client.websocket_connect("/ws") as other:
                assert other.receive_json()["type"] == "error"
            ws.send_json({"type": "say", "text": "hello", "limit": 64})
            ws.send_json({"type": "stop"})
            metrics = None
            while (event := ws.receive_json())["type"] != "done":
                assert event["type"] != "error"
                if event["type"] == "reply_metrics":
                    metrics = event
            assert event["stopped"] and metrics is not None
            ws.send_json({"type": "say", "text": "hello again", "limit": 2})
            while (event := ws.receive_json())["type"] != "done":
                assert event["type"] != "error"
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "start"})
            assert ws.receive_json()["type"] == "ready"


def test_dials_report_disabled_status_and_reject_atomic_unknown_update() -> None:
    import torch

    from steer_lab.dials import CalibratedDial
    from steer_lab.vectors import Direction

    model = tiny_model()
    dial = CalibratedDial(
        id="test-dial",
        negative="quiet",
        positive="bold",
        direction=Direction(torch.ones(32) / 32**0.5, 0.5, 0, 1, 1),
        negative_scale=0.1,
        positive_scale=0.2,
        enabled=True,
        status="synthetic test direction",
    )
    disabled = CalibratedDial(
        id="failed",
        negative="a",
        positive="b",
        direction=dial.direction,
        negative_scale=0,
        positive_scale=0,
        enabled=False,
        status="failed calibration",
    )
    with (
        TestClient(
            create_app(model, dials={dial.id: dial, disabled.id: disabled})
        ) as client,
        client.websocket_connect("/ws") as ws,
    ):
        ws.send_json({"type": "start"})
        ready = ws.receive_json()
        assert len(ready["dials"]) == 2
        assert ready["dials"][1]["enabled"] is False
        ws.send_json({"type": "set_dials", "values": {"test-dial": 1, "failed": 1}})
        assert ws.receive_json()["type"] == "error"
        ws.send_json({"type": "set_dials", "values": {"test-dial": 0.5}})
        controls = ws.receive_json()
        assert controls["type"] == "controls" and controls["dials"][0]["value"] == 0.5
        ws.send_json({"type": "say", "text": "hello", "limit": 4})
        metrics = None
        while (event := ws.receive_json())["type"] != "done":
            assert event["type"] != "error"
            if event["type"] == "reply_metrics":
                metrics = event
        assert metrics is not None


def test_websocket_rewinds_a_prior_reply_and_reports_discarded_turns() -> None:
    from steer_lab.protocol import SERVER

    with (
        TestClient(create_app(tiny_model())) as client,
        client.websocket_connect("/ws") as ws,
    ):

        def done() -> dict[str, object]:
            while True:
                event = ws.receive_json()
                SERVER.validate_python(event)
                assert event["type"] != "error"
                if event["type"] == "done":
                    return dict(event)

        ws.send_json({"type": "start"})
        assert ws.receive_json()["type"] == "ready"
        ws.send_json({"type": "say", "text": "hello", "seed": 1, "limit": 5})
        first = done()
        ws.send_json({"type": "say", "text": "how are you", "seed": 2, "limit": 5})
        second = done()
        ws.send_json(
            {
                "type": "rewind",
                "token": first["reply_start"],
                "reply_id": first["reply_id"],
            }
        )
        replay = done()
        assert replay["text"] == first["text"]
        assert replay["discarded_reply_ids"] == [second["reply_id"]]
        ws.send_json(
            {
                "type": "rewind",
                "token": second["reply_start"],
                "reply_id": second["reply_id"],
            }
        )
        assert ws.receive_json()["type"] == "error"
