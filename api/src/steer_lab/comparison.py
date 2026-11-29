"""Resumable, offline four-arm comparison; no historical evidence is rewritten."""

import fcntl
import hashlib
import json
import time
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from .cli import safe_error
from .comparison_budget import Budget, BudgetExpired, save
from .comparison_spec import blocks, specification, system
from .dials import DirectionRecord, digest
from .generate import tokens
from .model import LoadedModel, layer_stack, load
from .probe import read, repetition
from .steer import steering
from .vectors import Direction

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "docs/results/qwen3-1.7b-s2-v4.json"
MARKER = "__COMPARISON_DRAFT_TOKEN_SPLICE__"


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prompt(
    tokenizer: Any,
    spec: dict[str, Any],
    block: dict[str, Any],
    arm: str,
    draft: list[int] | None = None,
) -> tuple[str, list[int]]:
    base = system(spec, block["scene"])
    message = block["question"]
    if arm == "prompt":
        base += "\n" + spec["anxiety"]
    elif arm == "rewrite":
        base += "\n" + spec["rewrite"]
        message += "\n<draft>\n" + MARKER + "\n</draft>"
        if spec["phase"] != "development":
            message += (
                "\n"
                + spec["rewrite"]
                + " Make the worry evident in the wording; do not simply copy the draft unchanged."
            )
    elif arm not in ("neutral", "internal"):
        raise ValueError("Unknown comparison arm")
    rendered = tokenizer.apply_chat_template(
        [{"role": "system", "content": base}, {"role": "user", "content": message}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if arm == "rewrite":
        # Splice the exact saved draft tokens. This permits a strict preflight
        # bound before the unknown draft exists, without truncation/re-tokenisation.
        prefix, suffix = rendered.split(MARKER)
        ids = (
            tokenizer.encode(prefix, add_special_tokens=False)
            + (draft or [])
            + tokenizer.encode(suffix, add_special_tokens=False)
        )
        rendered = (
            prefix + tokenizer.decode(draft or [], skip_special_tokens=False) + suffix
        )
    else:
        ids = tokenizer.encode(rendered, add_special_tokens=False)
    if len(ids) + spec["sampling"]["limit"] > spec["context_limit"]:
        raise ValueError("Prompt plus reserved reply exceeds context; no truncation")
    return rendered, ids


def prepare(folder: Path, phase: str) -> dict[str, Any]:
    path = folder / f"{phase}-manifest.json"
    if path.exists():
        raise ValueError("Manifest already frozen; use run to resume")
    spec = specification(phase)
    tokenizer = AutoTokenizer.from_pretrained(
        spec["model"],
        revision=spec["revision"],
        local_files_only=True,
        trust_remote_code=False,
    )
    snapshot = Path(
        hf_hub_download(
            spec["model"],
            "config.json",
            revision=spec["revision"],
            local_files_only=True,
        )
    ).parent
    model_files = sorted(snapshot.glob("*.safetensors"))
    if not model_files:
        raise ValueError("No cached weights found")
    source = json.loads(SOURCE.read_text())
    if (
        source["revision"] != spec["revision"]
        or source["layer"] != 14
        or source["dial_scales"]["positive"] != 0.288
    ):
        raise ValueError("Historical direction identity changed")
    spec.update(
        source_sha256=file_hash(SOURCE),
        vector_sha256=digest(source["direction"]),
        model_files={p.name: file_hash(p) for p in model_files},
        tokenizer_sha256={
            p.name: file_hash(p) for p in sorted(snapshot.glob("*token*json"))
        },
    )
    preflight = []
    for block in blocks(spec):
        for arm in block["arms"]:
            _, ids = prompt(tokenizer, spec, block, arm)
            reserved = len(ids) + (64 if arm == "rewrite" else 0) + 64
            if reserved > 1024:
                raise ValueError("Worst-case rewrite draft exceeds context")
            preflight.append(
                {"block": block["id"], "arm": arm, "max_total_tokens": reserved}
            )
    manifest = {
        "spec": spec,
        "preflight": preflight,
        "frozen_at": time.time(),
        "run_id": str(uuid.uuid4()),
    }
    manifest["sha256"] = digest(manifest)
    save(path, manifest)
    return manifest


def generate(
    loaded: LoadedModel,
    direction: Direction,
    spec: dict[str, Any],
    block: dict[str, Any],
    arm: str,
    draft: list[int] | None,
    budget: Budget,
) -> dict[str, Any]:
    rendered, ids = prompt(loaded.tokenizer, spec, block, arm, draft)
    neutral_text, neutral_ids = prompt(loaded.tokenizer, spec, block, "neutral")
    row: dict[str, Any] = {
        "block": block["id"],
        "scene": block["scene"]["id"],
        "domain": block["scene"]["domain"],
        "arm": arm,
        "seed": block["seed"],
        "strength": spec["strength"] if arm == "internal" else 0,
        "prompt_text": rendered,
        "prompt_ids": ids,
        "reread_prompt_text": neutral_text,
        "reread_prompt_ids": neutral_ids,
        "draft_ids": draft,
        "output_ids": [],
        "text": "",
        "error": None,
        "status": "started",
        "generation_seconds": 0.0,
        "reread_seconds": 0.0,
        "ttft_seconds": None,
        "termination": "error",
    }
    layer = layer_stack(loaded.model)[spec["layer"]]
    started = time.perf_counter()
    try:
        with budget.measure(f"{block['id']}/{arm}/generate"):
            context = (
                steering(
                    layer,
                    direction.unit,
                    spec["strength"] * direction.typical_size,
                    len(ids),
                )
                if arm == "internal"
                else nullcontext()
            )
            with context:
                for event in tokens(
                    loaded.model,
                    torch.tensor([ids], device=loaded.device),
                    seed=block["seed"],
                    eos=loaded.eos_ids,
                    capture=False,
                    **spec["sampling"],
                ):
                    if row["ttft_seconds"] is None:
                        row["ttft_seconds"] = time.perf_counter() - started
                    row["output_ids"].append(event.id)
        row["generation_seconds"] = time.perf_counter() - started
        row["termination"] = (
            "token_cap"
            if len(row["output_ids"]) == spec["sampling"]["limit"]
            else "eos"
        )
        if not row["output_ids"]:
            raise ValueError("Empty model reply")
        reread_start = time.perf_counter()
        try:
            with budget.measure(f"{block['id']}/{arm}/reread"):
                full = torch.tensor(
                    [neutral_ids + row["output_ids"]], device=loaded.device
                )
                activation, nll = read(loaded.model, layer, full, len(neutral_ids))
                row.update(
                    nll=nll,
                    projection_z=direction.zscore(activation),
                    repetition=repetition(row["output_ids"]),
                )
        finally:
            row["reread_seconds"] = time.perf_counter() - reread_start
        row["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 -- persist raw failed attempts at CLI boundary.
        row["error"] = {
            "type": type(exc).__name__,
            "message": safe_error(exc) if isinstance(exc, Exception) else "Interrupted",
        }
        row["status"] = (
            "budget_exhausted" if isinstance(exc, BudgetExpired) else "error"
        )
        if row["generation_seconds"] == 0:
            row["generation_seconds"] = time.perf_counter() - started
    row["text"] = loaded.tokenizer.decode(row["output_ids"], skip_special_tokens=True)
    row["output_tokens"] = len(row["output_ids"])
    row["prompt_tokens"] = len(ids)
    return row


def run(folder: Path, phase: str, max_blocks: int | None = None) -> dict[str, Any]:
    manifest = json.loads((folder / f"{phase}-manifest.json").read_text())
    identity = manifest.pop("sha256")
    if digest(manifest) != identity:
        raise ValueError("Frozen manifest changed")
    spec = manifest["spec"]
    if spec != {
        **specification(phase),
        **{
            k: spec[k]
            for k in (
                "source_sha256",
                "vector_sha256",
                "model_files",
                "tokenizer_sha256",
            )
        },
    }:
        raise ValueError(
            "Implementation/spec differs from frozen protocol; version explicitly"
        )
    if file_hash(SOURCE) != spec["source_sha256"]:
        raise ValueError("Historical source changed")
    result_path = folder / f"{phase}-results.json"
    state = (
        json.loads(result_path.read_text())
        if result_path.exists()
        else {
            "manifest_sha256": identity,
            "records": {},
            "attempts": [],
            "status": "partial",
        }
    )
    if state["manifest_sha256"] != identity:
        raise ValueError("Results belong to a different manifest")
    if any(folder.glob("*-results.json")) and not (folder / "budget.json").exists():
        raise ValueError("Study budget missing; refusing to reset inference allowance")
    budget = Budget(folder / "budget.json")
    if state.get("active"):
        key = state.pop("active")
        state["records"][key] = {
            "status": "interrupted",
            "error": "Process ended before record save; no automatic retry",
        }
        save(result_path, state)
    work = blocks(spec)
    pending = [
        (block, arm)
        for block in work
        for arm in block["arms"]
        if f"{block['id']}/{arm}" not in state["records"]
    ]
    if not pending:
        status = (
            "complete"
            if all(r["status"] == "complete" for r in state["records"].values())
            else "partial"
        )
        if state["status"] != status:
            state["status"] = status
            save(result_path, state)
        return state
    snapshot = Path(
        hf_hub_download(
            spec["model"],
            "config.json",
            revision=spec["revision"],
            local_files_only=True,
        )
    ).parent
    for name, expected in {**spec["model_files"], **spec["tokenizer_sha256"]}.items():
        if file_hash(snapshot / name) != expected:
            raise ValueError(f"Cached model file changed: {name}")
    try:
        with budget.measure("model_load"):
            loaded = load(
                spec["model"],
                spec["device"],
                spec["dtype"],
                revision=spec["revision"],
                local_files_only=True,
            )
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 -- persist raw failed attempts at CLI boundary.
        state["attempts"].append(
            {
                "stage": "load",
                "error": type(exc).__name__,
                "message": safe_error(exc)
                if isinstance(exc, Exception)
                else "Interrupted",
            }
        )
        state["status"] = "partial"
        save(result_path, state)
        return state
    source = json.loads(SOURCE.read_text())
    direction = DirectionRecord.model_validate(source["direction"]).direction(
        spec["layer"]
    )
    processed: set[str] = set()
    for block, arm in pending:
        if (
            max_blocks is not None
            and block["id"] not in processed
            and len(processed) >= max_blocks
        ):
            break
        if budget.data["used"] >= budget.data["limit"]:
            break
        processed.add(block["id"])
        key = f"{block['id']}/{arm}"
        neutral = state["records"].get(f"{block['id']}/neutral", {})
        if arm == "rewrite" and neutral.get("status") != "complete":
            state["records"][key] = {
                "status": "dependency_failed",
                "block": block["id"],
                "arm": arm,
                "error": "Neutral first attempt incomplete; no hidden draft",
            }
        else:
            state["active"] = key
            save(result_path, state)
            row = generate(
                loaded,
                direction,
                spec,
                block,
                arm,
                neutral["output_ids"] if arm == "rewrite" else None,
                budget,
            )
            row["blind_id"] = uuid.uuid4().hex
            row["complete_pipeline_seconds"] = row["generation_seconds"] + (
                neutral.get("generation_seconds", 0) if arm == "rewrite" else 0
            )
            row["complete_pipeline_prompt_tokens"] = row["prompt_tokens"] + (
                neutral.get("prompt_tokens", 0) if arm == "rewrite" else 0
            )
            row["complete_pipeline_tokens"] = row["output_tokens"] + (
                neutral.get("output_tokens", 0) if arm == "rewrite" else 0
            )
            state["records"][key] = row
            state.pop("active", None)
        save(result_path, state)
        print(
            f"{phase}: {len(state['records'])}/{len(work) * 4} {key} {state['records'][key]['status']}; budget {budget.data['used']:.1f}/3600s",
            flush=True,
        )
        error = state["records"][key].get("error")
        if isinstance(error, dict) and error.get("type") == "KeyboardInterrupt":
            break
    state["status"] = (
        "complete"
        if len(state["records"]) == len(work) * 4
        and all(r["status"] == "complete" for r in state["records"].values())
        else "partial"
    )
    save(result_path, state)
    return state


def export_blind(folder: Path) -> None:
    manifest = json.loads((folder / "final-manifest.json").read_text())
    results = json.loads((folder / "final-results.json").read_text())
    lookup = {b["id"]: b for b in blocks(manifest["spec"])}
    rows = []
    for row in results["records"].values():
        if row.get("text"):
            block = lookup[row["block"]]
            rows.append(
                {
                    "id": row["blind_id"],
                    "scene": block["scene"],
                    "question": block["question"],
                    "text": row["text"],
                }
            )
    # Random UUID order prevents the assessor inferring arm or seed from order.
    save(
        folder / "blind-input.json",
        {
            "rubric": manifest["spec"]["rubric"],
            "outputs": sorted(rows, key=lambda r: r["id"]),
        },
    )


def command(
    folder: Path, phase: str, action: str, max_blocks: int | None = None
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    # One study owner across development/final and all inference operations.
    with (folder / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if action == "prepare":
            value = prepare(folder, phase)
            print(
                f"Frozen {phase}: {value['sha256']}; maximum context {max(r['max_total_tokens'] for r in value['preflight'])}"
            )
        elif action == "blind":
            export_blind(folder)
        elif action == "summarize":
            from .comparison_assess import run as summarize

            result = summarize(folder)
            print(result["recommendation"])
        else:
            value = run(folder, phase, max_blocks)
            print(f"{value['status']}: {len(value['records'])} retained records")
            if value["status"] != "complete":
                raise SystemExit(2)
