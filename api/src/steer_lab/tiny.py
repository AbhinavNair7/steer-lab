"""Explicitly synthetic, random-weight model for offline protocol/browser verification."""

from typing import TYPE_CHECKING

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from .model import LoadedModel

if TYPE_CHECKING:
    from .dials import CalibratedDial


def tiny_model() -> LoadedModel:
    torch.manual_seed(7)
    words = [
        "<unk>",
        "<pad>",
        "<eos>",
        "I",
        "feel",
        "worried",
        "calm",
        "about",
        "my",
        "tablets",
        "today",
        ".",
        "and",
        "the",
        "visit",
        "please",
        "tell",
        "me",
        "blood",
        "pressure",
        "hello",
        "how",
        "are",
        "you",
        "sleep",
        "better",
    ]
    tokenizer = Tokenizer(
        WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>")
    )
    tokenizer.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
    )
    fast.chat_template = "{% for m in messages %}{{ m['role'] + ': ' + m['content'] + '\\n' }}{% endfor %}assistant: "
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=len(words),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            attn_implementation="eager",
            eos_token_id=2,
        )
    ).eval()
    return LoadedModel(model, fast, "cpu", "tiny-random-test-only", None)


def tiny_dials() -> dict[str, "CalibratedDial"]:
    """Synthetic test intervention; never a measured or production capability."""
    from .dials import CalibratedDial
    from .vectors import Direction

    unit = torch.zeros(32)
    unit[0] = 1
    return {
        "anxiety": CalibratedDial(
            id="anxiety",
            negative="off",
            positive="test only",
            direction=Direction(unit, 0.5, 0, 1, 1),
            negative_scale=0.192,
            positive_scale=0.288,
            enabled=True,
            status="Synthetic test direction; no behavioural evidence",
        )
    }
