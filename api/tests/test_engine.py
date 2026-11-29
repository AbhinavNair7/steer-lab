import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from steer_lab.attention import emphasis, line_shares
from steer_lab.generate import rewind, tokens
from steer_lab.steer import steering


@pytest.fixture
def model() -> Qwen3ForCausalLM:
    torch.manual_seed(4)
    return Qwen3ForCausalLM(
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


def test_hook_exact_addition_and_zero() -> None:
    layer = torch.nn.Identity()
    x = torch.randn(1, 3, 8)
    direction = torch.randn(8)
    with steering(layer, direction, 0):
        assert torch.equal(layer(x), x)
    with steering(layer, direction, 0.3, start_position=1):
        actual = layer(x)
    assert torch.equal(actual[:, 0], x[:, 0])
    torch.testing.assert_close(actual[:, 1:], x[:, 1:] + 0.3 * direction)
    assert torch.equal(layer(x), x)


def test_rewind_matches_fresh_prefix(model: Qwen3ForCausalLM) -> None:
    ids = torch.tensor([[2, 3, 4, 5, 6]])
    with torch.inference_mode():
        cache = model(ids, use_cache=True).past_key_values
        rewind(cache, 2)
        actual = model(ids[:, 2:3], past_key_values=cache).logits[:, -1]
        expected = model(ids[:, :3]).logits[:, -1]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_emphasis_moves_attention_without_breaking_causality(
    model: Qwen3ForCausalLM,
) -> None:
    ids = torch.tensor([[2, 3, 4]])
    with torch.inference_mode():
        baseline = model(ids, output_attentions=True).attentions[0]
        with emphasis(list(model.model.layers), [0], 4):
            weighted = model(ids, output_attentions=True).attentions[0]
    assert bool((weighted[:, :, -1, 0] > baseline[:, :, -1, 0]).all())
    assert float(weighted[:, :, 0, 1:].sum()) == 0


def test_seeded_sampling_is_repeatable(model: Qwen3ForCausalLM) -> None:
    ids = torch.tensor([[2, 3, 4]])
    first = [t.id for t in tokens(model, ids, seed=42, limit=6)]
    second = [t.id for t in tokens(model, ids, seed=42, limit=6)]
    assert first == second


def test_rail_removes_special_tokens_and_accounts_for_all_mass() -> None:
    values = line_shares(
        torch.tensor([0.6, 0.1, 0.2, 0.1]), {"a": [0, 1], "b": [2]}, {0}
    )
    assert values == pytest.approx({"a": 0.25, "b": 0.5, "unassigned": 0.25})
    assert sum(values.values()) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="overlap"):
        line_shares(torch.ones(3), {"a": [0], "b": [0]}, set())
    with pytest.raises(ValueError, match="overlap"):
        line_shares(torch.ones(3), {"a": [0, 0]}, set())
    assert line_shares(torch.ones(3), {"a": [2]}, {-1})["a"] == pytest.approx(1 / 3)
