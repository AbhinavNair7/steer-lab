"""Load standard Transformers models without executing repository code."""

from dataclasses import dataclass
from typing import Any

import torch
from huggingface_hub import HfApi
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def layer_stack(model: Any) -> torch.nn.ModuleList:
    for path in (
        "model.layers",
        "model.language_model.layers",
        "language_model.model.layers",
    ):
        node = model
        for part in path.split("."):
            node = getattr(node, part, None)
        if isinstance(node, torch.nn.ModuleList) and len(node):
            return node
    raise ValueError("No supported decoder layer stack; hooks cannot be attached")


def validate_checkpoint(info: dict[str, Any]) -> None:
    problems = {
        key: value
        for key, value in info.items()
        if key
        in {
            "missing_keys",
            "unexpected_keys",
            "mismatched_keys",
            "error_msgs",
            "conversion_errors",
        }
        and value
    }
    if problems:
        raise RuntimeError(f"Checkpoint did not load exactly: {problems}")


@dataclass
class LoadedModel:
    model: Any
    tokenizer: Any
    device: str
    model_id: str
    revision: str | None

    @property
    def eos_ids(self) -> set[int]:
        ids = getattr(self.model.generation_config, "eos_token_id", None)
        if ids is None:
            ids = self.tokenizer.eos_token_id
        return (
            set(ids if isinstance(ids, list) else [ids]) if ids is not None else set()
        )

    def prompt(self, system: str, message: str) -> torch.Tensor:
        text = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": message},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return self.tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        ).input_ids.to(self.device)


def load(
    model_id: str,
    device: str = "mps",
    dtype_name: str | None = None,
    *,
    revision: str | None = None,
    local_files_only: bool = False,
    attention: str = "eager",
) -> LoadedModel:
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; refusing an unreported CPU fallback")
    if local_files_only and revision is None:
        raise ValueError("Offline loading requires a pinned model revision")
    revision = revision or HfApi().model_info(model_id).sha
    config = AutoConfig.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=False,
        local_files_only=local_files_only,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=False,
        local_files_only=local_files_only,
    )
    dtype_name = dtype_name or ("float32" if device == "cpu" else "bfloat16")
    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[dtype_name]
    if config.model_type == "gemma4":
        from transformers import Gemma4ForConditionalGeneration

        factory = Gemma4ForConditionalGeneration
    elif config.model_type == "gemma3":
        from transformers import Gemma3ForConditionalGeneration

        factory = Gemma3ForConditionalGeneration
    else:
        factory = AutoModelForCausalLM
    model, loading_info = factory.from_pretrained(
        model_id,
        revision=revision,
        dtype=dtype,
        # Eager is required for attention capture; sdpa is allowed when capture is off.
        attn_implementation=attention,
        trust_remote_code=False,
        device_map=device,
        use_safetensors=True,
        output_loading_info=True,
        local_files_only=local_files_only,
    )
    validate_checkpoint(loading_info)
    model.eval()
    layer_stack(model)
    return LoadedModel(model, tokenizer, device, model_id, revision)
