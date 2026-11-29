"""Exercise the real terminal flow with synthetic ratings, never the owner pack."""

import json
from pathlib import Path
from typing import Any

import pytest

from steer_lab.dials import digest
from steer_lab.reactive_v3_challenge import OwnerLabels
from steer_lab.reactive_v3_rate import run


def pack() -> dict[str, Any]:
    return {
        "case_summary": "Synthetic test character",
        "pairs": [
            {
                "id": f"P{i:02}",
                "history": [],
                "clinician": "Synthetic question?",
                "A": "Synthetic reply A",
                "B": "Synthetic reply B",
            }
            for i in range(1, 11)
        ],
    }


def test_terminal_invalid_input_help_pause_resume_and_submit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    inputs = iter(["?", "9", "3", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    assert run(pack(), tmp_path) is None
    draft = json.loads(next(tmp_path.glob("owner-draft-*.json")).read_text())
    assert draft["answers"]["P01"] == {"A_score": 3}
    assert not (tmp_path / "owner-input.json").exists()
    output = capsys.readouterr().out
    assert "Please enter" in output and "Progress saved" in output
    # Complete the partly filled first pair, then nine more pairs; revise pair 1.
    inputs = iter(
        ["y", "1", "y", "a"]
        + ["3", "y", "1", "y", "a"] * 9
        + ["1", "4", "n", "1", "y", "a", "submit"]
    )
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    path = run(pack(), tmp_path)
    assert path is not None
    labels = OwnerLabels.model_validate_json(path.read_text())
    assert labels.pairs[0].A.guardedness == 4
    assert labels.pairs[0].A.coherent is False
    assert labels.pack_sha256 == digest(pack())
    assert len(labels.pairs) == 10
    original = path.read_bytes()
    assert run(pack(), tmp_path) == path
    assert path.read_bytes() == original


def test_terminal_rejects_stale_saved_progress(tmp_path: Path) -> None:
    draft_path = tmp_path / f"owner-draft-{digest(pack())}.json"
    draft_path.write_text(json.dumps({"pack_sha256": "wrong", "answers": {}}))
    with pytest.raises(ValueError, match="different challenge"):
        run(pack(), tmp_path)
