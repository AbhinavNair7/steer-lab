from pathlib import Path

import pytest
from safetensors.torch import load_file, save_file
from transformers import Qwen3ForCausalLM

from steer_lab.model import validate_checkpoint
from steer_lab.tiny import tiny_model


def test_checkpoint_validation_rejects_randomly_filled_missing_weights(
    tmp_path: Path,
) -> None:
    model = tiny_model().model
    model.save_pretrained(tmp_path)
    _, intact = Qwen3ForCausalLM.from_pretrained(tmp_path, output_loading_info=True)
    validate_checkpoint(intact)
    path = tmp_path / "model.safetensors"
    weights = load_file(path)
    del weights["model.layers.0.self_attn.q_proj.weight"]
    save_file(weights, path)
    _, incomplete = Qwen3ForCausalLM.from_pretrained(tmp_path, output_loading_info=True)
    with pytest.raises(RuntimeError, match="q_proj"):
        validate_checkpoint(incomplete)


def test_pinned_offline_load_never_resolves_a_remote_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from steer_lab.model import load

    tiny = tiny_model()
    tiny.model.save_pretrained(tmp_path)
    tiny.tokenizer.save_pretrained(tmp_path)

    def remote_forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("Offline loading tried a remote revision lookup")

    monkeypatch.setattr("steer_lab.model.HfApi", remote_forbidden)
    loaded = load(str(tmp_path), "cpu", revision="local-fixture", local_files_only=True)
    assert loaded.revision == "local-fixture"
    assert len(loaded.tokenizer) == len(tiny.tokenizer)
    with pytest.raises(ValueError, match="pinned"):
        load(str(tmp_path), "cpu", local_files_only=True)
