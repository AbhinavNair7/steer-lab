"""A repeatable, attention-enabled S1 benchmark; no generated measurements."""

import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any

import torch

from .attention import aggregate_attention
from .model import LoadedModel, layer_stack, load

SYSTEM: str = json.loads(
    (Path(__file__).resolve().parents[2] / "scenes/spike.json").read_text()
)["system"]


def synchronize(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()


def speed_passes(rates: list[float], finite_attention: bool, hooks: int) -> bool:
    return (
        bool(rates)
        and all(math.isfinite(rate) and rate >= 10 for rate in rates)
        and finite_attention
        and hooks > 0
    )


def benchmark(loaded: LoadedModel, count: int = 64) -> dict[str, Any]:
    if count < 2:
        raise ValueError("Benchmark needs at least two output tokens")
    inputs = loaded.prompt(
        SYSTEM, "Tell me what brought you here and what you are worried about."
    )
    calls = 0
    attention_ok = True
    peak_device = 0

    def observe(module: Any, args: Any, output: Any) -> None:
        nonlocal calls
        hidden = output[0] if isinstance(output, tuple) else output
        if not isinstance(hidden, torch.Tensor):
            raise TypeError("Layer output is not a tensor")
        calls += 1

    handle = layer_stack(loaded.model)[
        len(layer_stack(loaded.model)) // 2
    ].register_forward_hook(observe)
    trials: list[dict[str, Any]] = []
    try:
        with torch.inference_mode():
            cold_start = time.perf_counter()
            warm = loaded.model(
                inputs, use_cache=True, output_attentions=True, logits_to_keep=1
            )
            synchronize(loaded.device)
            cold_prefill = time.perf_counter() - cold_start
            warm_cache = warm.past_key_values
            warm_ids = warm.logits[:, -1, :].argmax(-1, keepdim=True)
            del warm
            for index in range(1, count):
                warm = loaded.model(
                    warm_ids,
                    past_key_values=warm_cache,
                    use_cache=True,
                    output_attentions=True,
                    logits_to_keep=1,
                )
                warm_cache = warm.past_key_values
                aggregate_attention(warm.attentions, inputs.shape[1] + index).cpu()
                warm_ids = warm.logits[:, -1, :].argmax(-1, keepdim=True)
                del warm
            del warm_cache, warm_ids
            synchronize(loaded.device)
            for trial in range(3):
                ids = inputs
                cache = None
                tokens: list[int] = []
                start = time.perf_counter()
                first = start
                for index in range(count):
                    output = loaded.model(
                        ids,
                        past_key_values=cache,
                        use_cache=True,
                        output_attentions=True,
                        logits_to_keep=1,
                    )
                    cache = output.past_key_values
                    attentions = output.attentions
                    if not attentions:
                        raise RuntimeError(
                            "Eager implementation returned no attention weights"
                        )
                    weights = aggregate_attention(attentions, inputs.shape[1] + index)
                    rail = weights.detach().cpu()
                    attention_ok = (
                        attention_ok
                        and bool(torch.isfinite(rail).all())
                        and bool(torch.isfinite(output.logits).all())
                    )
                    ids = output.logits[:, -1, :].argmax(-1, keepdim=True)
                    tokens.append(int(ids.item()))
                    synchronize(loaded.device)
                    if index == 0:
                        first = time.perf_counter()
                    if loaded.device == "mps":
                        peak_device = max(
                            peak_device, torch.mps.driver_allocated_memory()
                        )
                    del output
                end = time.perf_counter()
                trials.append(
                    {
                        "trial": trial + 1,
                        "tokens": count,
                        "prefill_seconds": first - start,
                        "decode_tokens_per_second": (count - 1) / (end - first),
                        "end_to_end_tokens_per_second": count / (end - start),
                        "text": loaded.tokenizer.decode(
                            tokens, skip_special_tokens=True
                        ),
                    }
                )
                del cache
    finally:
        handle.remove()
    rates = [t["decode_tokens_per_second"] for t in trials]
    return {
        "gate": "S1",
        "pass": speed_passes(rates, attention_ok, calls),
        "model": loaded.model_id,
        "revision": loaded.revision,
        "device": loaded.device,
        "dtype": str(loaded.model.dtype),
        "attention": "eager; all layers/heads averaged and copied to CPU each token",
        "prompt_tokens": inputs.shape[1],
        "cold_prefill_seconds": cold_prefill,
        "warmup_tokens": count,
        "hook_calls": calls,
        "finite_attention": attention_ok,
        "trials": trials,
        "minimum_decode_tokens_per_second": min(rates),
        "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
        "peak_observed_mps_driver_bytes": peak_device,
        "measurement_note": "Fixed-length throughput ignores EOS; not a quality gate. macOS RSS is bytes.",
    }


def run_s1(
    model_id: str, device: str, tokens: int, dtype_name: str | None = None
) -> dict[str, Any]:
    start = time.perf_counter()
    loaded = load(model_id, device, dtype_name)
    load_time = time.perf_counter() - start
    result = benchmark(loaded, tokens)
    result["load_seconds_including_download"] = load_time
    return result
