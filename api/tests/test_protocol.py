import pytest
from pydantic import ValidationError

from steer_lab.protocol import CLIENT


@pytest.mark.parametrize(
    "message",
    [
        {"type": "say", "text": ""},
        {"type": "say", "text": "x", "limit": 1000},
        {"type": "set_dials", "values": {"anxiety": 1.1}},
        {"type": "set_emphasis", "line": "x", "weight": 0},
        {"type": "start", "path": "/etc/passwd"},
        {"type": "rewind", "token": -1},
        {"type": "make_dial", "negative": "x", "positive": "y"},
    ],
)
def test_invalid_commands_rejected(message: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        CLIENT.validate_python(message)


def test_dials_reject_nonfinite_values() -> None:
    with pytest.raises(ValidationError):
        CLIENT.validate_python(
            {"type": "set_dials", "values": {"anxiety": float("nan")}}
        )
