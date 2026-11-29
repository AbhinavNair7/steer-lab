from typing import Any

import pytest

from steer_lab.cli import safe_error, summary
from steer_lab.spike import speed_passes


def test_errors_do_not_expose_token_or_signed_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "synthetic-private-value")
    result = safe_error(
        RuntimeError(
            "synthetic-private-value https://example.com/model?signature=private"
        )
    )
    assert "synthetic-private-value" not in result
    assert "signature=private" not in result
    assert "[redacted]" in result


def test_cli_summary_does_not_spoil_blind_pairs() -> None:
    source: dict[str, Any] = {
        "gate": "S2",
        "ranked_pairs": 8,
        "held_out": [{"positive": {"text": "answer"}}],
    }
    assert summary(source) == {"gate": "S2", "ranked_pairs": 8}
    assert "held_out" in source


def test_nonfinite_speed_never_passes() -> None:
    assert not speed_passes([float("inf")], True, 1)
    assert not speed_passes([float("nan")], True, 1)


def test_service_command_binds_only_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    from steer_lab.cli import main

    called: dict[str, object] = {}

    def launch(app: str, **kwargs: object) -> None:
        called.update(app=app, **kwargs)

    monkeypatch.setattr("uvicorn.run", launch)
    monkeypatch.setattr("sys.argv", ["steer-lab", "serve", "--port", "8123"])
    main()
    assert called == {"app": "steer_lab.ws:app", "host": "127.0.0.1", "port": 8123}
    monkeypatch.setattr("sys.argv", ["steer-lab", "serve", "--port", "0"])
    with pytest.raises(SystemExit):
        main()


def test_selected_chat_does_not_read_a_secret_env_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from steer_lab.cli import main

    called = []

    def no_env(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Selected cached chat does not need credentials")

    monkeypatch.setattr("dotenv.load_dotenv", no_env)
    monkeypatch.setattr("steer_lab.chat.chat", lambda case: called.append(case))
    monkeypatch.setattr("sys.argv", ["steer-lab", "chat", "--case", "poor-sleep"])
    main()
    assert called == ["poor-sleep"]


def test_terminal_chat_shows_measured_surprise_repetition_and_rail(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from steer_lab.chat import chat
    from steer_lab.tiny import tiny_model

    loaded = tiny_model()
    monkeypatch.setattr("steer_lab.chat.load", lambda *args, **kwargs: loaded)
    monkeypatch.setattr("steer_lab.chat.load_dials", lambda *args: {})
    answers = iter(["hello how are you", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    chat(None)
    output = capsys.readouterr().out
    assert "Surprise:" in output and "nats/token" in output
    assert "repetition:" in output
    assert "Attention shares, last eight tokens" in output
