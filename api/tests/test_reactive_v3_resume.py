"""Canonical JSON resume accepts equivalent containers, never changed content."""

from pathlib import Path

import pytest

from steer_lab.reactive_v3 import write_once
from steer_lab.reactive_v3_resume import canonical


def test_identical_prompt_tuple_can_resume_but_changed_text_cannot(
    tmp_path: Path,
) -> None:
    path = tmp_path / "manifest.json"
    original = {"prompts": {"refusal": ("system", "note")}, "layers": [14, 19, 16]}
    write_once(path, original)
    before = path.read_bytes()
    write_once(path, canonical(original))
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="Immutable artifact differs"):
        write_once(
            path, canonical({**original, "prompts": {"refusal": ("system", "changed")}})
        )
    assert path.read_bytes() == before


def test_nonfinite_plan_is_rejected() -> None:
    with pytest.raises(ValueError):
        canonical({"dose": float("nan")})
