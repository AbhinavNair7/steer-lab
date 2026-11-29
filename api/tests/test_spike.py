import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from steer_lab.model import layer_stack
from steer_lab.spike import speed_passes


def test_speed_rule_requires_every_trial_and_attention_and_hooks() -> None:
    assert speed_passes([10, 11, 12], True, 1)
    assert not speed_passes([9.99, 20, 30], True, 1)
    assert not speed_passes([], True, 1)
    assert not speed_passes([20], False, 1)
    assert not speed_passes([20], True, 0)


def test_actual_tiny_decoder_exposes_attention_and_hook() -> None:
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            attn_implementation="eager",
        )
    ).eval()
    outputs: list[torch.Tensor] = []
    handle = layer_stack(model)[0].register_forward_hook(
        lambda m, a, out: outputs.append(out)
    )
    with torch.inference_mode():
        result = model(torch.tensor([[1, 2, 3]]), output_attentions=True)
    handle.remove()
    assert outputs[0].shape == (1, 3, 16)
    assert len(result.attentions) == 2
    assert torch.allclose(result.attentions[0].sum(-1), torch.ones(1, 2, 3))


def test_unknown_architecture_fails_explicitly() -> None:
    with pytest.raises(ValueError, match="layer stack"):
        layer_stack(torch.nn.Linear(2, 2))
