"""Stop extraction after the last observed layer; retain exact original arithmetic."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch

from . import reactive_v3_confounds as confounds
from . import reactive_v3_dose as dose
from .behaviour_budget import model_owner
from .dials import digest
from .model import LoadedModel, layer_stack
from .reactive_v3 import file_hash, v3_ledger, write_once
from .reactive_v3_chunk2 import Artifacts
from .reactive_v3_chunk3 import log, required
from .reactive_v3_chunk3b import DIRECTORY
from .reactive_v3_readout import response_means_at_layers
from .reactive_v3_readout_probe import release_unused
from .reactive_v3_runtime import prompt_ids


class Captured(Exception):
    """Private forward terminator after every requested residual is observed."""


def prefix_means(
    loaded: LoadedModel,
    system: str,
    note: str | None,
    question: str,
    tokens: list[int],
    layers: tuple[int, ...],
    *,
    answer_last_only: bool = False,
) -> dict[int, torch.Tensor]:
    if not tokens or not layers or len(set(layers)) != len(layers):
        raise ValueError("Nonempty response and distinct layers required")
    prefix = prompt_ids(loaded, system, [], question, note)
    ids = prefix + tokens
    if len(ids) > 8192:
        raise ValueError("Extraction exceeds context; no truncation")
    start = len(ids) - 1 if answer_last_only else len(prefix)
    means: dict[int, torch.Tensor] = {}
    blocks = layer_stack(loaded.model)
    if min(layers) < 0 or max(layers) >= len(blocks):
        raise ValueError("Invalid layer")

    def capture(layer: int) -> Any:
        def hook(module: Any, args: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            means[layer] = hidden[0, start:].detach().float().mean(0)
            if layer == max(layers):
                raise Captured

        return hook

    with ExitStack() as stack, torch.inference_mode():
        for layer in layers:
            handle = blocks[layer].register_forward_hook(capture(layer))
            stack.callback(handle.remove)
        try:
            loaded.model(
                torch.tensor([ids], device=loaded.device),
                use_cache=False,
                logits_to_keep=1,
            )
        except Captured:
            pass
    if set(means) != set(layers):
        raise ValueError("Incomplete prefix capture")
    return {layer: means[layer].cpu() for layer in layers}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("controls", "confound-extract"))
    args = parser.parse_args()
    with model_owner():
        module: Any = dose if args.stage == "controls" else confounds
        parent = module.plan()
        parent_path = (
            DIRECTORY / ("d2" if args.stage == "controls" else "d3") / "manifest.json"
        )
        write_once(parent_path, parent)
        store = Artifacts(parent_path.parent, parent)
        manifest = {
            "source_files": {
                n: file_hash(Path(__file__).with_name(n))
                for n in (
                    "reactive_v3_extract_prefix.py",
                    "reactive_v3_readout.py",
                    "reactive_v3_readout_probe.py",
                )
            },
            "d2_parent_sha256": file_hash(DIRECTORY / "d2/manifest.json"),
            "scope": "Extraction scheduling only; execute the unchanged full input through the last required residual layer, perform identical float32 means, omit only later unobserved layers/output head. No KV reuse, changed prompts, positions, arithmetic or vector weights.",
            "gate": "Require torch.equal at every selected layer against the original full forward on first uncached input; retain source identity and max error. Reconstructed original vectors must still pass original D2 check.",
            "memory": "Release unused MPS buffers after each full or shortened extraction forward",
        }
        path = DIRECTORY / "extraction-prefix-v1/manifest.json"
        write_once(path, manifest)
        extension = Artifacts(path.parent, manifest)
        ledger = v3_ledger()
        original = module.response_means_at_layers

        def checked(loaded: LoadedModel, *a: Any, **kw: Any) -> dict[int, torch.Tensor]:
            check = extension.get("equivalence")
            if check is None:
                expected = response_means_at_layers(loaded, *a, **kw)
                release_unused(loaded)
                actual = prefix_means(loaded, *a, **kw)
                release_unused(loaded)
                check = extension.put(
                    "equivalence",
                    {
                        "input_sha256": digest({"args": a, "kwargs": kw}),
                        "passed": all(
                            torch.equal(expected[k], actual[k]) for k in expected
                        ),
                        "maximum_error": max(
                            float((expected[k] - actual[k]).abs().max())
                            for k in expected
                        ),
                    },
                )
                if not check["passed"]:
                    raise ValueError("Prefix extraction differs from original")
                return actual
            if not check["passed"]:
                raise ValueError("Prior prefix extraction equivalence failed")
            try:
                return prefix_means(loaded, *a, **kw)
            finally:
                release_unused(loaded)

        stage = "controls" if args.stage == "controls" else "extract"
        if store.get(stage) is None:
            module.response_means_at_layers = checked
            try:
                handler = dose.controls if stage == "controls" else confounds.extract
                store.put(stage, handler(store, ledger))
            finally:
                module.response_means_at_layers = original
        log(
            "prefix-extraction-completed",
            stage=stage,
            equivalence=required(extension, "equivalence"),
        )


if __name__ == "__main__":
    main()
