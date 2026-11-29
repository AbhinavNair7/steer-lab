"""Diagnostic: split S1 decode cost into model vs attention instrumentation."""

import json
import sys
import time

import torch

from steer_lab.attention import aggregate_attention
from steer_lab.model import load
from steer_lab.spike import SYSTEM, synchronize

loaded = load(sys.argv[1], "mps", "bfloat16")
inputs = loaded.prompt(SYSTEM, "Tell me what brought you here and what you are worried about.")
COUNT = 64


def run(capture: bool, band: slice | None) -> float:
    cache = None
    ids = inputs
    with torch.inference_mode():
        start = None
        for index in range(COUNT):
            out = loaded.model(
                ids, past_key_values=cache, use_cache=True,
                output_attentions=capture, logits_to_keep=1,
            )
            cache = out.past_key_values
            if capture:
                arrays = out.attentions if band is None else out.attentions[band]
                aggregate_attention(arrays, inputs.shape[1] + index).cpu()
            ids = out.logits[:, -1, :].argmax(-1, keepdim=True)
            synchronize("mps")
            if index == 0:
                start = time.perf_counter()
            del out
    assert start is not None
    return (COUNT - 1) / (time.perf_counter() - start)


results: dict[str, list[float]] = {}
n = len(loaded.model.config.get_text_config().layer_types) if hasattr(
    loaded.model.config.get_text_config(), "layer_types"
) else loaded.model.config.get_text_config().num_hidden_layers
band = slice(n // 3, 2 * n // 3)
for label, attn, capture, sel in (
    ("eager_capture_all_layers", "eager", True, None),
    ("eager_capture_middle_third", "eager", True, band),
    ("eager_no_capture", "eager", False, None),
    ("sdpa_no_capture", "sdpa", False, None),
):
    loaded.model.set_attn_implementation(attn)
    run(capture, sel)  # warm
    results[label] = [round(run(capture, sel), 2) for _ in range(3)]
    print(label, results[label], flush=True)
print(json.dumps({"model": loaded.model_id, "revision": loaded.revision, **results}))
