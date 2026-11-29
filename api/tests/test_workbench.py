import threading

import pytest
import torch
from fastapi.testclient import TestClient

from steer_lab.model import layer_stack
from steer_lab.protocol import SERVER, Say
from steer_lab.scenes import load_scene
from steer_lab.session import Session, SessionError
from steer_lab.settings import API_ROOT
from steer_lab.tiny import tiny_dials, tiny_model
from steer_lab.ws import create_app


def test_text_pair_has_identical_prompt_seed_and_clean_hooks() -> None:
    model = tiny_model()
    scene = load_scene(API_ROOT / "scenes/patient.json")
    session = Session(model, scene, tiny_dials(), {})
    command = Say(type="say", text="hello how are you", seed=42, limit=6)
    prompts = []
    for value in (0, 1):
        ready = session.start(None, None, "text")
        assert ready.mode == "text" and ready.lines == []
        assert session.values == {"anxiety": 0}
        assert not session.history and not session.replies
        session.set_dials({"anxiety": value})
        session.generate(command, threading.Event(), lambda _: None)
        reply = session.last_reply
        assert reply is not None and reply.command == command
        prompts.append(reply.context.ids)
        assert all(line.speaker == "user" for line in reply.context.lines)
        assert all(not layer._forward_hooks for layer in layer_stack(model.model))
    torch.testing.assert_close(prompts[0], prompts[1])
    # Inspect the actual template input, not a decoded tiny vocabulary.
    original = model.tokenizer.apply_chat_template
    messages_seen = []

    def capture(messages: list[dict[str, str]], **kwargs: object) -> object:
        messages_seen.append(messages)
        return original(messages, **kwargs)

    model.tokenizer.apply_chat_template = capture
    session.start(None, None, "text")
    session.generate(command, threading.Event(), lambda _: None)
    messages = messages_seen[0]
    assert len(messages) == 2 and messages[1]["content"] == command.text
    assert "patient" not in messages[0]["content"].lower()
    assert scene.role not in messages[0]["content"]


def test_text_mode_is_bounded_and_case_mode_stays_available() -> None:
    session = Session(
        tiny_model(), load_scene(API_ROOT / "scenes/patient.json"), tiny_dials(), {}
    )
    with pytest.raises(SessionError, match="does not accept"):
        session.start(None, "some-case", "text")
    session.start(None, None, "text")
    for value in (-1, 0.5):
        with pytest.raises(SessionError, match="only anxiety"):
            session.set_dials({"anxiety": value})
    for text, match in [("   ", "Enter some text"), ("x " * 980, "shorten the input")]:
        with pytest.raises(SessionError, match=match):
            session.generate(
                Say(type="say", text=text), threading.Event(), lambda _: None
            )
    assert session.history == []
    assert session.start(None, None).lines
    session.set_dials({"anxiety": 0.5})
    unavailable = Session(tiny_model(), session.scene, {}, {})
    unavailable.start(None, None, "text")
    with pytest.raises(SessionError, match="unavailable"):
        unavailable.set_dials({"anxiety": 1})


def test_wire_run_identity_stop_cleanup_and_next_start() -> None:
    with (
        TestClient(create_app(tiny_model(), dials=tiny_dials())) as client,
        client.websocket_connect("/ws") as ws,
    ):
        for run in ("first", "second"):
            ws.send_json({"type": "start", "mode": "text", "run_id": run})
            ready = ws.receive_json()
            assert ready["run_id"] == run and ready["mode"] == "text"
            ws.send_json({"type": "set_dials", "values": {"anxiety": 1}, "run_id": run})
            assert ws.receive_json()["type"] == "controls"
            ws.send_json({"type": "say", "text": "hello", "run_id": run})
            ws.send_json({"type": "stop", "run_id": run})
            while (event := ws.receive_json())["type"] != "done":
                SERVER.validate_python(event)
                assert event["type"] != "error" and event["run_id"] == run
            assert event["stopped"] and event["run_id"] == run
        ws.send_json({"type": "say", "text": "hello", "run_id": "first"})
        assert ws.receive_json()["type"] == "error"


def test_named_case_run_correlates_all_control_and_validation_events() -> None:
    with (
        TestClient(create_app(tiny_model(), gates={"S4": {"pass": True}})) as client,
        client.websocket_connect("/ws") as ws,
    ):
        ws.send_json({"type": "start", "run_id": "case-run"})
        ready = ws.receive_json()
        ws.send_json(
            {
                "type": "set_emphasis",
                "line": ready["lines"][0]["id"],
                "weight": 2,
                "run_id": "case-run",
            }
        )
        controls = ws.receive_json()
        assert controls["type"] == "controls" and controls["run_id"] == "case-run"
        ws.send_json({"type": "fan", "dial": "anxiety", "run_id": "case-run"})
        unavailable = ws.receive_json()
        assert unavailable["type"] == "error" and unavailable["run_id"] == "case-run"
        ws.send_text("x" * 16001)
        oversized = ws.receive_json()
        assert oversized["type"] == "error" and oversized["run_id"] == "case-run"
