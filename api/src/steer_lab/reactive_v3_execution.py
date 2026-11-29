"""Append-only execution adapter: unchanged grids, bounded allocator, checked batching."""

import argparse
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

from . import reactive_v3_confounds as confounds
from . import reactive_v3_dose as dose
from .behaviour_budget import Ledger, model_owner
from .dials import digest
from .model import LoadedModel
from .reactive_run import load_model
from .reactive_v3 import file_hash, v3_ledger, write_once
from .reactive_v3_chunk2 import Artifacts, usage
from .reactive_v3_chunk3 import log, required
from .reactive_v3_chunk3b import DIRECTORY
from .reactive_v3_qualify import prompts
from .reactive_v3_readout import mean_log_probability
from .reactive_v3_readout_probe import (
    prepare_states,
    release_unused,
    tail_probabilities,
)


@contextmanager
def bounded_allocator(module: Any) -> Iterator[None]:
    """Release only unused buffers after each unchanged full extraction forward."""
    original: Callable[..., Any] = module.response_means_at_layers

    def wrapped(loaded: LoadedModel, *args: Any, **kwargs: Any) -> Any:
        try:
            return original(loaded, *args, **kwargs)
        finally:
            release_unused(loaded)

    module.response_means_at_layers = wrapped
    try:
        yield
    finally:
        module.response_means_at_layers = original


def grid(methods: dict[str, Any], items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "methods_sha256": digest(methods),
        "targets_sha256": digest(items),
        "doses": {
            m: [
                *dose.KS,
                v["recipe"]["strength"] * v["median_token_norm"] / v["raw_norm"],
            ]
            for m, v in methods.items()
        },
    }


def specifications(
    method: str, settings: dict[str, Any], doses: list[float]
) -> list[dict[str, Any]]:
    return [
        {
            "key": f"{method}-{direction}-k{k:.9g}",
            "method": method,
            "direction": direction,
            "k": k,
            "alpha": k * settings["raw_norm"],
            "nominal_ratio": k * settings["raw_norm"] / settings["median_token_norm"],
            "vector": values,
        }
        for k in doses
        for direction, values in settings["directions"].items()
    ]


def cell_name(spec: dict[str, Any], target: dict[str, Any]) -> str:
    return (
        f"likelihoods/zero/{target['id']}"
        if spec["k"] == 0
        else f"likelihoods/{spec['key']}/{target['id']}"
    )


def batched_curves(
    store: Artifacts, ledger: Ledger, extension: Artifacts
) -> dict[str, Any]:
    probe_path = DIRECTORY / "readout-probe-b4/result.json"
    import json

    probe = json.loads(probe_path.read_text())
    if not probe["passed"] or len(probe["records"]) != 6:
        raise ValueError("Passing real-model batch-four equivalence required")
    methods = required(store, "controls")["methods"]
    items = dose.targets(store)
    frozen = grid(methods, items)
    write_once(store.directory / "curves-grid.json", frozen)
    specs = {m: specifications(m, v, frozen["doses"][m]) for m, v in methods.items()}
    loaded = load_model("4b", ledger)
    system, note = prompts("note", "neutral")
    layers = tuple(v["recipe"]["layer"] for v in methods.values())
    seen: dict[str, dict[str, Any]] = {}
    for target in items:
        input_hash = digest({"question": target["clinician"], "tokens": target["ids"]})
        if input_hash in seen:
            original = seen[input_hash]
            for rows in specs.values():
                for spec in rows:
                    source = required(store, cell_name(spec, original))
                    destination = cell_name(spec, target)
                    payload = {
                        "target_sha256": digest(target),
                        "mean_log_probability": source["mean_log_probability"],
                    }
                    previous = store.get(destination)
                    if previous is not None and previous != payload:
                        raise ValueError("Duplicate target probability changed")
                    if previous is None:
                        store.put(destination, payload)
            if extension.get(f"duplicates/{target['id']}") is None:
                extension.put(
                    f"duplicates/{target['id']}",
                    {
                        "source_id": original["id"],
                        "input_sha256": input_hash,
                        "target_sha256": digest(target),
                    },
                )
            continue
        seen[input_hash] = target
        missing = {
            m: [
                s
                for s in rows
                if s["k"] != 0 and store.get(cell_name(s, target)) is None
            ]
            for m, rows in specs.items()
        }
        zero_cell = f"likelihoods/zero/{target['id']}"
        if not any(missing.values()) and store.get(zero_cell) is not None:
            continue
        with ledger.local(f"v3 c3b readout fresh prefill {target['id']}", 300):
            prepared = prepare_states(
                loaded, system, note, target["clinician"], target["ids"], layers
            )
            release_unused(loaded)
        zero = store.get(zero_cell)
        if zero is None:
            store.put(
                zero_cell,
                {
                    "target_sha256": digest(target),
                    "mean_log_probability": prepared["zero"],
                },
            )
        elif abs(zero["mean_log_probability"] - prepared["zero"]) > 1e-6:
            raise ValueError("Resumed zero probability changed")
        for method, pending in missing.items():
            layer = methods[method]["recipe"]["layer"]
            for start in range(0, len(pending), 4):
                group = pending[start : start + 4]
                padded = group + [group[-1]] * (4 - len(group))
                with ledger.local(
                    f"v3 c3b readout batch {target['id']} {method} {start}", 300
                ):
                    values = tail_probabilities(
                        loaded,
                        prepared,
                        layer,
                        [torch.tensor(s["vector"]) for s in padded],
                        [s["alpha"] for s in padded],
                    )
                    release_unused(loaded)
                # Validate every target shape and site before accepting its first batch.
                check_key = f"canaries/{target['id']}-{method}"
                if extension.get(check_key) is None:
                    first = group[0]
                    with ledger.local(
                        f"v3 c3b scalar canary {target['id']} {method}", 300
                    ):
                        expected = mean_log_probability(
                            loaded,
                            system,
                            note,
                            target["clinician"],
                            target["ids"],
                            torch.tensor(first["vector"]),
                            layer,
                            first["alpha"],
                        )
                        release_unused(loaded)
                    error = abs(values[0] - expected)
                    check = extension.put(
                        check_key,
                        {
                            "target_sha256": digest(target),
                            "setting": first["key"],
                            "expected": expected,
                            "actual": values[0],
                            "error": error,
                            "passed": error <= 1e-6,
                        },
                    )
                else:
                    check = required(extension, check_key)
                if not check["passed"]:
                    raise ValueError(
                        "Real-target batch equivalence failed; retain failure, do not use these results"
                    )
                for spec, value in zip(group, values[: len(group)], strict=True):
                    store.put(
                        cell_name(spec, target),
                        {
                            "target_sha256": digest(target),
                            "mean_log_probability": value,
                        },
                    )
            log(
                "d2-target-method",
                target=target["id"],
                method=method,
                completed=len(pending),
            )
        del prepared
        release_unused(loaded)
    measurements = {}
    for rows in specs.values():
        for spec in rows:
            probabilities = {}
            for target in items:
                cell = required(store, cell_name(spec, target))
                if cell["target_sha256"] != digest(target):
                    raise ValueError("Readout target changed")
                probabilities[target["id"]] = cell["mean_log_probability"]
            key = spec["key"]
            payload = {k: v for k, v in spec.items() if k not in ("key", "vector")}
            payload["probabilities"] = probabilities
            previous = store.get(f"curves/{key}")
            if previous is not None and previous != payload:
                raise ValueError("Existing curve changed")
            measurements[key] = previous or store.put(f"curves/{key}", payload)
    return {"measurements": measurements, "effort": usage(ledger)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("controls", "curves", "confound-extract"))
    args = parser.parse_args()
    with model_owner():
        parent = dose.plan()
        write_once(DIRECTORY / "d2/manifest.json", parent)
        store = Artifacts(DIRECTORY / "d2", parent)
        manifest = {
            "parent_sha256": file_hash(DIRECTORY / "d2/manifest.json"),
            "source_files": {
                n: file_hash(Path(__file__).with_name(n))
                for n in ("reactive_v3_execution.py", "reactive_v3_readout_probe.py")
            },
            "memory": "Release only unused MPS allocator buffers after each extraction forward and readout batch. No dtype/model/math changes.",
            "readout": "Require passing frozen batch-four probe; fresh full prefill once per exact target, retain neutral residual outputs, full-sequence decoder tails at all unchanged interventions. No KV reuse, sequence truncation, changed attention, padding tokens, dose/target changes or filtering.",
            "batch": 4,
            "resume_padding": "Repeat the last intervention to fill four rows; discard duplicate outputs; never pad tokens.",
            "canary": "First intervention per exact target and finalist site must match original fresh full-model scalar likelihood within 1e-6 nats/token; retain failures and abort before accepting its batch.",
            "scope": "Execution efficiency only; original D2/D3 protocols, evidence identities and gates unchanged.",
            "duplicates": "Reuse likelihoods only for exactly identical neutral prompt/question/token sequences, retaining each original target identity and its weight; record source identities.",
        }
        path = DIRECTORY / "execution-v1/manifest.json"
        write_once(path, manifest)
        extension = Artifacts(path.parent, manifest)
        ledger = v3_ledger()
        if args.stage == "confound-extract":
            d3_plan = confounds.plan()
            write_once(DIRECTORY / "d3/manifest.json", d3_plan)
            store = Artifacts(DIRECTORY / "d3", d3_plan)
            stage = "extract"
            handler = confounds.extract
            module: ModuleType = confounds
        else:
            stage = args.stage
            handler = dose.controls
            module = dose
        if store.get(stage) is None:
            if stage == "curves":
                result = batched_curves(store, ledger, extension)
            else:
                with bounded_allocator(module):
                    result = handler(store, ledger)
            store.put(stage, result)
        log("execution-completed", stage=args.stage)


if __name__ == "__main__":
    main()
