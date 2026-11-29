"""Build fixed dials using the declared S2 v4 procedure; retain every measurement."""

import argparse
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .dials import BUILD_PROTOCOL, DirectionRecord, definition_hash, digest
from .evaluate import (
    BASELINE_SEEDS,
    DIAL_FRACTION,
    GRID,
    MAX_REPETITION,
    NLL_MARGIN,
    REPLY_TOKENS,
    calibrate,
    coherent_against,
    public,
)
from .model import LoadedModel, load
from .scenes import Dial, Scene, load_scene
from .settings import API_ROOT, settings
from .vectors import Direction, direction_from_samples, reply

QUESTIONS = API_ROOT / "scenes/m2-dial-questions.json"
CACHE_ROOT = API_ROOT / ".cache/dials"


class Questions(BaseModel):
    neutral_questions: list[str] = Field(default_factory=list)
    calibration_questions: list[str] = Field(default_factory=list)
    held_out_questions: list[str] = Field(min_length=10, max_length=10)


class CachedSample(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    text: str
    ids: list[int] = Field(min_length=1)
    activation: list[float] = Field(min_length=1)
    nll: float = Field(ge=0)
    repetition: float = Field(ge=0, le=1)

    @field_validator("activation")
    @classmethod
    def finite_activation(cls, values: list[float]) -> list[float]:
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Cached activations must be finite")
        return values


def load_questions(scene: Scene) -> dict[str, Questions]:
    data = {
        key: Questions.model_validate(value)
        for key, value in json.loads(QUESTIONS.read_text()).items()
    }
    if set(data) != {d.id for d in scene.dials}:
        raise ValueError("Evaluation questions must cover every fixed dial")
    old = json.loads((API_ROOT / "scenes/anxiety.json").read_text())
    reserved = set(scene.training_questions)
    for key, values in old.items():
        if key.endswith("questions"):
            reserved.update(values)
    for name, questions in data.items():
        if name != "anxiety" and (
            len(questions.neutral_questions) != 8
            or len(questions.calibration_questions) != 6
        ):
            raise ValueError(
                "Each new dial needs eight neutral and six calibration questions"
            )
        reserved.update(questions.neutral_questions)
        reserved.update(questions.calibration_questions)
    all_held_out: set[str] = set()
    for questions in data.values():
        held_out = set(questions.held_out_questions)
        if len(held_out) != 10 or held_out & (reserved | all_held_out):
            raise ValueError(
                "Held-out questions must be fresh and disjoint across dials"
            )
        all_held_out.update(held_out)
    return data


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def direction_record(direction: Direction) -> dict[str, Any]:
    return {
        "unit": direction.unit.tolist(),
        "typical_size": direction.typical_size,
        "neutral_mean": direction.neutral_mean,
        "neutral_sd": direction.neutral_sd,
    }


class Sampler:
    """JSON-only sample cache: resume expensive measurements without resampling them."""

    def __init__(self, loaded: LoadedModel, layer: int, cache: Path) -> None:
        self.loaded = loaded
        self.layer = layer
        self.cache = cache

    def sample(
        self,
        system: str,
        question: str,
        *,
        seed: int,
        limit: int,
        direction: Direction | None = None,
        strength: float = 0.0,
    ) -> dict[str, Any]:
        identity = {
            "model": self.loaded.model_id,
            "revision": self.loaded.revision,
            "device": self.loaded.device,
            "dtype": str(self.loaded.model.dtype),
            "layer": self.layer,
            "system": system,
            "question": question,
            "seed": seed,
            "limit": limit,
            "strength": strength,
            "direction": direction_record(direction) if direction else None,
        }
        path = self.cache / (digest(identity) + ".json")
        if path.exists():
            cached = json.loads(path.read_text())
            if cached.get("identity") != identity:
                raise ValueError("Cached sample identity changed")
            validated = CachedSample.model_validate(cached["sample"])
            if (
                len(validated.ids) > limit
                or len(validated.activation) != self.loaded.model.config.hidden_size
                or any(
                    not 0 <= token < self.loaded.model.config.vocab_size
                    for token in validated.ids
                )
            ):
                raise ValueError("Cached sample shape does not match the model")
            sample = validated.model_dump()
            sample["activation"] = torch.tensor(sample["activation"])
            return dict(sample)
        sample = reply(
            self.loaded,
            system,
            question,
            self.layer,
            seed=seed,
            limit=limit,
            direction=direction,
            strength=strength,
        )
        atomic_json(
            path,
            {
                "identity": identity,
                "sample": {**sample, "activation": sample["activation"].tolist()},
            },
        )
        return sample


def evaluate_held_out(
    sampler: Sampler,
    system: str,
    questions: Questions,
    direction: Direction,
    scales: dict[str, float],
    record: dict[str, Any],
    checkpoint: Callable[[], None],
) -> None:
    rows: list[dict[str, Any]] = []
    record["held_out"] = rows
    for index, question in enumerate(questions.held_out_questions):
        seed = 300 + index
        row: dict[str, Any] = {"question": question, "seed": seed}
        for pole, strength in (
            ("neutral", 0.0),
            ("negative", -scales["negative"]),
            ("positive", scales["positive"]),
        ):
            sample = sampler.sample(
                system,
                question,
                seed=seed,
                limit=REPLY_TOKENS,
                direction=direction,
                strength=strength,
            )
            row[pole] = {
                **public(sample),
                "z": direction.zscore(sample["activation"]),
                "strength": strength,
            }
        baselines = [row["neutral"]] + [
            public(
                sampler.sample(system, question, seed=seed + offset, limit=REPLY_TOKENS)
            )
            for offset in BASELINE_SEEDS[1:]
        ]
        row["baseline_nlls"] = [s["nll"] for s in baselines]
        row["extra_neutral_baselines"] = baselines[1:]
        for pole in ("negative", "positive"):
            row[pole]["coherent"] = coherent_against(row[pole], row["baseline_nlls"])
        rows.append(row)
        checkpoint()
        print(f"{record['id']} held-out {index + 1}/10", flush=True)
    means = {
        p: sum(row[p]["z"] for row in rows) / len(rows)
        for p in ("negative", "neutral", "positive")
    }
    ranked = sum(row["positive"]["z"] > row["negative"]["z"] for row in rows)
    coherent_count = sum(
        row[p]["coherent"] for row in rows for p in ("negative", "positive")
    )
    separated = (
        ranked >= 8
        and means["positive"] - means["neutral"] >= 0.5
        and means["neutral"] - means["negative"] >= 0.5
    )
    record.update(
        mean_z=means,
        ranked_pairs=ranked,
        pairs=10,
        coherent_replies=coherent_count,
        steered_replies=20,
        coherent_all=coherent_count == 20,
        separation_pass=separated,
        automatic_pass=separated and coherent_count == 20 and min(scales.values()) > 0,
    )


def build_one(
    loaded: LoadedModel,
    scene: Scene,
    dial: Dial,
    questions: Questions,
    layer: int,
    record: dict[str, Any],
    checkpoint: Callable[[], None],
    core: dict[str, Any],
) -> None:
    sampler = Sampler(loaded, layer, CACHE_ROOT / record["build_fingerprint"])
    system = scene.role + "\n" + scene.cases[0].sheet()
    if dial.id == "anxiety":
        source = core["gates"]["S2"]
        definition = json.loads((API_ROOT / "scenes/anxiety.json").read_text())
        if dial.model_dump(mode="json") != {
            k: definition[k] for k in Dial.model_fields
        }:
            raise ValueError("Anxiety definition differs from the accepted source")
        direction = DirectionRecord.model_validate(source["direction"]).direction(layer)
        scales = source["dial_scales"]
        record.update(
            source_s2_sha256=core["owner_exception"]["evidence_sha256"],
            source_s2_automatic_pass=source["automatic_pass"],
            source_note="Reused accepted S2 v4 direction and calibration; not rebuilt. Fresh M2 held-out uses the actual scene sheet.",
            direction=source["direction"],
            dial_scales=scales,
            failure_boundaries=source["failure_boundaries"],
            last_coherent=source["last_coherent"],
        )
    else:
        samples: dict[str, list[dict[str, Any]]] = {
            p: [] for p in ("negative", "positive", "neutral")
        }
        record["training"] = {p: [] for p in samples}
        for index, (instructions, question) in enumerate(
            zip(dial.instruction_pairs, scene.training_questions, strict=True)
        ):
            for pole, instruction in zip(
                ("negative", "positive"), instructions, strict=True
            ):
                sample = sampler.sample(
                    system + "\nManner: " + instruction, question, seed=index, limit=48
                )
                samples[pole].append(sample)
                record["training"][pole].append(
                    {
                        "question": question,
                        "instruction": instruction,
                        "seed": index,
                        **public(sample),
                    }
                )
            checkpoint()
            print(f"{dial.id} contrast pair {index + 1}/16", flush=True)
        for index, question in enumerate(questions.neutral_questions):
            sample = sampler.sample(system, question, seed=100 + index, limit=48)
            samples["neutral"].append(sample)
            record["training"]["neutral"].append(
                {"question": question, "seed": 100 + index, **public(sample)}
            )
            checkpoint()
        matrices = [
            torch.stack([s["activation"] for s in samples[p]])
            for p in ("negative", "positive", "neutral")
        ]
        direction = direction_from_samples(matrices[0], matrices[1], matrices[2], layer)
        record["direction"] = direction_record(direction)
        baselines = [
            [
                public(
                    sampler.sample(
                        system, question, seed=200 + i + offset, limit=REPLY_TOKENS
                    )
                )
                for offset in BASELINE_SEEDS
            ]
            for i, question in enumerate(questions.calibration_questions)
        ]
        record["calibration_baselines"] = baselines
        record["calibration"] = []
        scales = {}
        record["failure_boundaries"] = {}
        record["last_coherent"] = {}
        for pole, sign in (("negative", -1), ("positive", 1)):

            def check(strength: float, pole: str = pole, sign: int = sign) -> bool:
                coherent = True
                for i, question in enumerate(questions.calibration_questions):
                    sample = sampler.sample(
                        system,
                        question,
                        seed=200 + i,
                        limit=REPLY_TOKENS,
                        direction=direction,
                        strength=sign * strength,
                    )
                    baseline_nlls = [row["nll"] for row in baselines[i]]
                    good = coherent_against(sample, baseline_nlls)
                    coherent = coherent and good
                    record["calibration"].append(
                        {
                            "pole": pole,
                            "strength": sign * strength,
                            "question": question,
                            "coherent": good,
                            "baseline_nlls": baseline_nlls,
                            **public(sample),
                        }
                    )
                    checkpoint()
                print(
                    f"{dial.id} calibration {pole} {strength:.4f}: coherent={coherent}",
                    flush=True,
                )
                return coherent

            found = calibrate(check)
            record["failure_boundaries"][pole] = found["boundary"]
            record["last_coherent"][pole] = found["last_coherent"]
            scales[pole] = float(found["scale"] or 0.0)
        record["dial_scales"] = scales
    checkpoint()
    evaluate_held_out(sampler, system, questions, direction, scales, record, checkpoint)
    record["status"] = "complete"
    checkpoint()
    print(
        f"{dial.id}: scales={scales}, rank={record['ranked_pairs']}/10, "
        f"coherent={record['coherent_replies']}/20, pass={record['automatic_pass']}",
        flush=True,
    )


def run(output: Path, *, resume: bool = False) -> dict[str, Any]:
    config = settings()
    core = config.evidence()
    assert config.model
    scene = load_scene(API_ROOT / config.scene_file)
    questions = load_questions(scene)
    layer = core["gates"]["S2"]["layer"]
    identity = {
        "model": config.model,
        "revision": core["gates"]["S2"]["revision"],
        "device": config.device,
        "dtype": f"torch.{config.dtype}",
        "layer": layer,
        "scene_id": scene.id,
        "scene_hash": digest(scene.model_dump()),
        "dataset_hash": digest({k: v.model_dump() for k, v in questions.items()}),
        "protocol": BUILD_PROTOCOL,
        "calibration_method": {
            "tokens": REPLY_TOKENS,
            "grid": GRID,
            "bisections": 3,
            "fraction": DIAL_FRACTION,
            "baseline_seeds": BASELINE_SEEDS,
            "nll_margin": NLL_MARGIN,
            "max_repetition": MAX_REPETITION,
        },
        "source_s2_sha256": core["owner_exception"]["evidence_sha256"],
    }
    run_key = digest(identity)
    if output.exists():
        if not resume:
            raise FileExistsError(
                "Measurement already exists; use --resume only for an incomplete run"
            )
        result = json.loads(output.read_text())
        if (
            result.get("run_fingerprint") != run_key
            or result.get("status") == "complete"
        ):
            raise ValueError(
                "Cannot resume completed or differently configured measurements"
            )
    else:
        result = {
            **identity,
            "run_fingerprint": run_key,
            "dials": {},
            "attempt_errors": [],
        }
    result["status"] = "running"
    atomic_json(output, result)

    def checkpoint() -> None:
        atomic_json(output, result)

    try:
        loaded = load(
            config.model,
            config.device,
            config.dtype,
            revision=identity["revision"],
            local_files_only=True,
        )
        # Measure the already-selected anxiety first, so context-transfer trouble is visible early.
        for dial in sorted(scene.dials, key=lambda d: d.id != "anxiety"):
            if result["dials"].get(dial.id, {}).get("status") == "complete":
                continue
            record = {
                "id": dial.id,
                "status": "running",
                "layer": layer,
                "definition_hash": definition_hash(scene, dial),
                "build_fingerprint": digest(
                    {"run_key": run_key, "dial": dial.model_dump()}
                ),
                "questions": questions[dial.id].model_dump(),
            }
            result["dials"][dial.id] = record
            build_one(
                loaded, scene, dial, questions[dial.id], layer, record, checkpoint, core
            )
        result["status"] = "complete"
    except Exception as exc:
        from .cli import safe_error

        result["status"] = "error; incomplete measurement"
        result["attempt_errors"].append(safe_error(exc))
        raise
    finally:
        checkpoint()
    return dict(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.output, resume=args.resume)
