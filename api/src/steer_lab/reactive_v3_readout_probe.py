"""Numerical/performance probe for full-prefill counterfactual batching.

No KV cache or changed sequence length: reuse only the identical decoder output
before the intervention, then run every remaining layer over the full sequence.
This module is an implementation experiment, not an additional recipe search.
"""

import argparse
import math
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch

from .behaviour_budget import model_owner
from .dials import digest
from .model import LoadedModel, layer_stack
from .reactive_run import load_model
from .reactive_v3 import file_hash, v3_ledger, write_once
from .reactive_v3_chunk2 import usage
from .reactive_v3_chunk3 import log, read_payload, required
from .reactive_v3_chunk3b import DIRECTORY, SOURCE
from .reactive_v3_dose import d1_store, finalists
from .reactive_v3_qualify import prompts
from .reactive_v3_readout import mean_log_probability
from .reactive_v3_runtime import prompt_ids


def release_unused(loaded: LoadedModel) -> None:
    if loaded.device == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()


def prepare_states(
    loaded: LoadedModel,
    system: str,
    note: str | None,
    question: str,
    tokens: list[int],
    layers: tuple[int, ...],
) -> dict[str, Any]:
    """One fresh full forward; retain the neutral outputs at intervention sites."""
    if not tokens or not layers or len(set(layers)) != len(layers):
        raise ValueError("Nonempty targets and distinct layers required")
    prefix = prompt_ids(loaded, system, [], question, note)
    if len(prefix) + len(tokens) > 8192:
        raise ValueError("Context limit exceeded; no truncation")
    states: dict[int, dict[str, Any]] = {}

    def capture(layer: int) -> Any:
        def hook(module: Any, args: Any, kwargs: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            if kwargs.get("past_key_values") is not None:
                raise ValueError("Readout state must not contain a KV cache")
            states[layer] = {"hidden": hidden.detach().clone(), "kwargs": dict(kwargs)}

        return hook

    with ExitStack() as stack, torch.inference_mode():
        blocks = layer_stack(loaded.model)
        for layer in layers:
            handle = blocks[layer].register_forward_hook(
                capture(layer), with_kwargs=True
            )
            stack.callback(handle.remove)
        output = loaded.model(
            torch.tensor([prefix + tokens[:-1]], device=loaded.device),
            use_cache=False,
            logits_to_keep=len(tokens),
        )
        zero = -torch.nn.functional.cross_entropy(
            output.logits[0].float(), torch.tensor(tokens, device=loaded.device)
        )
    return {
        "states": states,
        "start": len(prefix) - 1,
        "tokens": tokens,
        "zero": float(zero),
    }


def tail_probabilities(
    loaded: LoadedModel,
    prepared: dict[str, Any],
    layer: int,
    vectors: list[torch.Tensor],
    alphas: list[float],
) -> list[float]:
    if (
        not vectors
        or len(vectors) != len(alphas)
        or any(not math.isfinite(a) for a in alphas)
    ):
        raise ValueError("Invalid intervention batch")
    state = prepared["states"][layer]
    with torch.inference_mode():
        hidden = state["hidden"].repeat(len(vectors), 1, 1)
        for row, (vector, alpha) in enumerate(zip(vectors, alphas, strict=True)):
            if (
                vector.ndim != 1
                or vector.numel() != hidden.shape[-1]
                or not bool(torch.isfinite(vector).all())
            ):
                raise ValueError("Invalid intervention vector")
            # Keep the original bf16 arithmetic order, including scalar multiplication.
            if alpha:
                hidden[row : row + 1, prepared["start"] :, :] += alpha * vector.to(
                    hidden.device, hidden.dtype
                )
        for block in list(layer_stack(loaded.model))[layer + 1 :]:
            output = block(hidden, **state["kwargs"])
            hidden = output[0] if isinstance(output, tuple) else output
        hidden = loaded.model.model.norm(hidden)
        logits = loaded.model.lm_head(hidden[:, -len(prepared["tokens"]) :, :])
        target = torch.tensor(prepared["tokens"], device=loaded.device)
        results = [
            -float(torch.nn.functional.cross_entropy(logits[row].float(), target))
            for row in range(len(vectors))
        ]
        if not all(math.isfinite(v) for v in results):
            raise ValueError("Non-finite batched likelihood")
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, choices=(1, 4, 8), required=True)
    args = parser.parse_args()
    with model_owner():
        if not required(d1_store(), "judge-confirm")["passed"]:
            raise ValueError("D1 must pass before guardedness implementation probes")
        ledger = v3_ledger()
        directory = DIRECTORY / f"readout-probe-b{args.batch_size}"
        manifest = {
            "kind": "implementation equivalence/performance only",
            "source_sha256": file_hash(Path(__file__)),
            "parent_sha256": file_hash(DIRECTORY / "d2/manifest.json"),
            "batch_size": args.batch_size,
            "tolerance_nats_per_token": 1e-6,
            "queries": "first and longest original neutral confirmation replies; all three finalist layers, cyclic k=0,+1,-1,+2",
            "reuse": "neutral decoder residual outputs only; remaining layers use full sequences and original attention/position tensors; no KV cache",
            "scope": "No dose grid results or new behavioural claims",
            "memory": "Synchronize and release unused MPS allocator buffers between measurements",
        }
        write_once(directory / "manifest.json", manifest)
        if (directory / "result.json").exists():
            print((directory / "result.json").read_text())
            return
        source = [
            r
            for r in read_payload(SOURCE / "confirm.json")["items"]
            if r["recipe"]["method"] == "neutral"
        ]
        samples = [source[0], max(source, key=lambda r: len(r["ids"]))]
        candidates = finalists()
        units = torch.load(SOURCE / "vectors.pt", weights_only=True, map_location="cpu")
        norms = read_payload(SOURCE / "extract.json")["methods"]
        loaded = load_model("4b", ledger)
        system, note = prompts("note", "neutral")
        records: list[dict[str, Any]] = []
        for sample in samples:
            with ledger.local("v3 c3b readout probe neutral prefill", 300):
                start = time.monotonic()
                prepared = prepare_states(
                    loaded,
                    system,
                    note,
                    sample["clinician"],
                    sample["ids"],
                    tuple(c["layer"] for c in candidates),
                )
                preparation_seconds = time.monotonic() - start
                release_unused(loaded)
            for candidate in candidates:
                layer, method = candidate["layer"], candidate["method"]
                vector = units[method][layer]
                ks = [(0.0, 1.0, -1.0, 2.0)[i % 4] for i in range(args.batch_size)]
                alphas = [k * norms[method]["raw_norms"][layer] for k in ks]
                with ledger.local("v3 c3b readout probe sequential reference", 600):
                    start = time.monotonic()
                    expected = []
                    for a in alphas:
                        expected.append(
                            mean_log_probability(
                                loaded,
                                system,
                                note,
                                sample["clinician"],
                                sample["ids"],
                                vector,
                                layer,
                                a,
                            )
                        )
                        release_unused(loaded)
                    sequential_seconds = time.monotonic() - start
                with ledger.local("v3 c3b readout probe batched tail", 600):
                    start = time.monotonic()
                    actual = tail_probabilities(
                        loaded, prepared, layer, [vector] * len(alphas), alphas
                    )
                    release_unused(loaded)
                    batched_seconds = time.monotonic() - start
                error = max(abs(a - b) for a, b in zip(actual, expected, strict=True))
                row = {
                    "sample_sha256": digest(sample),
                    "tokens": len(sample["ids"]),
                    "layer": layer,
                    "method": method,
                    "ks": ks,
                    "expected": expected,
                    "actual": actual,
                    "maximum_error": error,
                    "passed": error <= 1e-6,
                    "preparation_seconds": preparation_seconds,
                    "sequential_seconds": sequential_seconds,
                    "batched_tail_seconds": batched_seconds,
                }
                write_once(directory / f"{len(records)}.json", row)
                records.append(row)
                log(
                    "readout-probe",
                    **{k: v for k, v in row.items() if k not in ("expected", "actual")},
                )
                if not row["passed"]:
                    # A failed equivalence check is retained and cannot enable the optimization.
                    break
            if records and not records[-1]["passed"]:
                break
        result = {
            "passed": len(records) == 6 and all(r["passed"] for r in records),
            "records": records,
            "effort": usage(ledger),
        }
        write_once(directory / "result.json", result)
        log("readout-probe-complete", passed=result["passed"])


if __name__ == "__main__":
    main()
