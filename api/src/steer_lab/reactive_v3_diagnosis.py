"""Append-only diagnosis of chunk-2 round-1 failures, without changing its gates."""

import json
from pathlib import Path
from typing import Any

import torch

from .behaviour_budget import model_owner
from .model import LoadedModel
from .reactive_run import load_model
from .reactive_v3 import (
    STUDY,
    file_hash,
    load_scene,
    tuning_registry,
    v3_ledger,
    write_once,
)
from .reactive_v3_chunk2 import Artifacts, plan, usage
from .reactive_v3_hooks import (
    Positions,
    capture_residual,
    inject_residual,
    residual_layer,
)
from .reactive_v3_machinery import LANGUAGE_NOTES, LANGUAGE_SYSTEM, cache_checks
from .reactive_v3_runtime import Settings, prompt_ids, reply


def exact_site(
    loaded: LoadedModel, ids: list[int], vector: torch.Tensor, layer: int
) -> list[dict[str, Any]]:
    inputs = torch.tensor([ids], device=loaded.device)
    before = len(residual_layer(loaded.model, layer)._forward_hooks)
    with torch.inference_mode(), capture_residual(loaded.model, layer) as clean:
        clean_logits = loaded.model(inputs, logits_to_keep=1).logits.detach().cpu()
    checks = []
    for alpha in (0.0, -0.5, 0.5):
        with (
            torch.inference_mode(),
            inject_residual(
                loaded.model, layer, vector, alpha, Positions(len(ids) - 1)
            ),
            capture_residual(loaded.model, layer) as modified,
        ):
            logits = loaded.model(inputs, logits_to_keep=1).logits.detach().cpu()
        expected = clean[0].clone()
        expected[:, -1:, :] += alpha * vector.to(expected.device, expected.dtype)
        delta = (modified[0][0, -1].float() - clean[0][0, -1].float()).cpu()
        unit = vector / vector.norm()
        checks.append(
            {
                "alpha": alpha,
                "exact_bf16_residual_addition": torch.equal(modified[0], expected),
                "projection_delta_at_injection": float(delta @ unit),
                "expected_projection_delta_before_rounding": alpha
                * float(vector.norm()),
                "logits_identical_to_clean": torch.equal(logits, clean_logits),
                "hook_count_restored": len(
                    residual_layer(loaded.model, layer)._forward_hooks
                )
                == before,
            }
        )
    return checks


def main() -> None:
    directory = STUDY / "dev/chunk-2-r1"
    parent = plan(STUDY, 1, None)
    store = Artifacts(directory, parent)
    machinery = store.get("machinery")
    vector_record = store.get("easy/vector")
    if machinery is None or vector_record is None:
        raise ValueError("Round-1 machinery evidence is required")
    manifest = {
        "parent_manifest_sha256": file_hash(directory / "manifest.json"),
        "source_sha256": file_hash(Path(__file__)),
        "reason": "Cache tolerance and lexical language screen failed. Check zero intervention, exact signed injection and prompted language controls; preserve original failed verdicts.",
        "checks": [
            "exact site zero/negative/positive addition and hook cleanup",
            "cache equivalence with a zero vector",
            "English/French prompt positive controls on the same two development questions",
        ],
        "settings": {"reply_tokens": 96, "seed": 201, "otherwise": parent["settings"]},
        "no_new_steering_grid": True,
    }
    write_once(directory / "diagnosis/manifest.json", manifest)
    diagnosis = Artifacts(directory / "diagnosis", manifest)
    with model_owner():
        if diagnosis.get("result") is not None:
            print("Diagnosis resumed without inference")
            return
        ledger = v3_ledger()
        loaded = load_model("4b", ledger)
        vector = torch.tensor(vector_record["vector"])
        scene = load_scene()
        questions = tuning_registry(scene, "development").questions
        mechanical = diagnosis.get("mechanical")
        if mechanical is None:
            with ledger.local("v3 chunk2 failure diagnosis mechanics", 600):
                site = exact_site(
                    loaded,
                    prompt_ids(loaded, LANGUAGE_SYSTEM, [], questions[0].question),
                    vector,
                    18,
                )
                zero_cache = cache_checks(
                    loaded, scene, torch.zeros_like(vector), 18, "I prefer not to say."
                )
            mechanical = diagnosis.put(
                "mechanical", {"site": site, "zero_vector_cache": zero_cache}
            )
        controls = []
        for qi, question in enumerate(questions[:2]):
            for ni, note in enumerate(LANGUAGE_NOTES):
                name = f"prompt-q{qi}-n{ni}"
                result = diagnosis.get(name)
                if result is None:
                    with ledger.local(f"v3 chunk2 language prompt control {name}", 300):
                        generated = reply(
                            loaded,
                            LANGUAGE_SYSTEM,
                            [],
                            question.question,
                            seed=201,
                            settings=Settings(reply_tokens=96),
                            note=note,
                        )
                    result = diagnosis.put(
                        name, {"question": question.question, "note": note, **generated}
                    )
                controls.append(result)
        diagnosis.put(
            "result",
            {
                "mechanical": mechanical,
                "prompt_controls": controls,
                "effort": usage(ledger),
                "interpretation": "Retain failed cache/lexical gates. These diagnostics test implementation and language controls, not guardedness or judge validity.",
            },
        )
        print(json.dumps({"status": "diagnosis saved", "effort": usage(ledger)}))


if __name__ == "__main__":
    main()
