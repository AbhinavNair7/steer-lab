"""Bounded M5 character replies and complete-turn conversation records."""

import json
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from .behaviour_budget import Ledger, LimitReached
from .behaviour_remote import Interviewer
from .behaviour_spec import Case, Profile, character_prompt
from .dials import digest
from .generate import tokens
from .model import LoadedModel, layer_stack, load
from .probe import read, repetition
from .settings import settings
from .steer import steering

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "docs/results/behaviour-lab-v1"


def save(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def load_character(ledger: Ledger) -> LoadedModel:
    config = settings()
    evidence = config.evidence()
    assert config.model is not None
    with ledger.local("model load"):
        return load(
            config.model,
            config.device,
            config.dtype,
            revision=evidence["gates"]["S2"]["revision"],
            local_files_only=True,
        )


class Character:
    def __init__(
        self, model: LoadedModel, ledger: Ledger, vectors: dict[str, Any] | None = None
    ):
        self.model = model
        self.ledger = ledger
        self.vectors = vectors or {}
        self.layer = 1 if model.model_id == "tiny-random-test-only" else 14

    def prompt(
        self,
        case: Case,
        profile: Profile,
        method: str,
        history: list[dict[str, str]],
        question: str,
    ) -> tuple[str, list[int]]:
        messages = [
            {"role": "system", "content": character_prompt(case, profile, method)},
            *history,
            {"role": "user", "content": question},
        ]
        rendered = self.model.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        ids = self.model.tokenizer.encode(rendered, add_special_tokens=False)
        if len(ids) + 64 > 1024:
            raise ValueError(
                "Context cap: prompt plus 64 reserved reply tokens exceeds 1,024; no truncation"
            )
        return rendered, ids

    def injection(
        self, profile: Profile, method: str
    ) -> tuple[torch.Tensor | None, dict[str, float]]:
        if method != "internal" or not profile.targets:
            return None, {}
        sums = []
        coefficients = {}
        for axis, level in profile.targets.items():
            record = self.vectors.get(axis)
            if record is None or level not in record["levels"]:
                raise ValueError("Internal control unavailable at this level")
            amount = record["levels"][level]
            coefficients[axis] = amount
            sums.append(torch.tensor(record["unit"]) * record["typical_size"] * amount)
        return torch.stack(sums).sum(0), coefficients

    def reply(
        self,
        case: Case,
        profile: Profile,
        method: str,
        history: list[dict[str, str]],
        question: str,
        seed: int,
        stop: threading.Event,
        emit: Callable[[dict[str, Any]], None] = lambda _: None,
        *,
        measure: bool = False,
    ) -> dict[str, Any]:
        if stop.is_set():
            raise InterruptedError("Stopped before local generation")
        rendered, ids = self.prompt(case, profile, method, history, question)
        injection, coefficients = self.injection(profile, method)
        output: list[int] = []
        record: dict[str, Any] = {
            "prompt": rendered,
            "prompt_ids": ids,
            "prompt_sha256": digest(ids),
            "seed": seed,
            "method": method,
            "profile": profile.model_dump(),
            "coefficients": coefficients,
            "injection_norm": float(injection.norm()) if injection is not None else 0.0,
            "layer": self.layer,
            "ids": output,
            "text": "",
            "status": "generating",
            "case_sha256": digest(case.model_dump()),
            "vector_sha256": {a: digest(self.vectors[a]) for a in coefficients},
        }
        with self.ledger.local("reply and optional clean reread") as deadline:
            inputs = torch.tensor([ids], device=self.model.device)
            with steering(
                layer_stack(self.model.model)[self.layer], injection, 1.0, len(ids)
            ):
                for event in tokens(
                    self.model.model,
                    inputs,
                    seed=seed,
                    limit=64,
                    eos=self.model.eos_ids,
                    capture=False,
                ):
                    output.append(event.id)
                    record["text"] = self.model.tokenizer.decode(
                        output, skip_special_tokens=True
                    )
                    emit({"kind": "token", "text": record["text"]})
                    if stop.is_set() or time.monotonic() >= deadline:
                        record["status"] = (
                            "stopped" if stop.is_set() else "budget-exhausted"
                        )
                        break
            if record["status"] == "generating":
                record["status"] = "capped" if len(output) == 64 else "complete"
            if measure and output and record["status"] in ("complete", "capped"):
                _, neutral_ids = self.prompt(
                    case, Profile(id="neutral"), "neutral", history, question
                )
                activation, nll = read(
                    self.model.model,
                    layer_stack(self.model.model)[self.layer],
                    torch.tensor([neutral_ids + output], device=self.model.device),
                    len(neutral_ids),
                )
                record.update(activation=activation.tolist(), nll=nll)
            record["repetition"] = repetition(output)
        return record


def validate_checkpoint(turns: list[dict[str, Any]]) -> None:
    if any(t["reply"]["status"] not in ("complete", "capped") for t in turns):
        raise ValueError("Checkpoint contains an unfinished reply")


def interview(
    character: Character,
    interviewer: Interviewer,
    case: Case,
    profile: Profile,
    method: str,
    seed: int,
    stop: threading.Event,
    path: Path,
    *,
    prefix: list[dict[str, Any]] | None = None,
    parent: str | None = None,
    replay: list[str] | None = None,
    emit: Callable[[dict[str, Any]], None] = lambda _: None,
) -> dict[str, Any]:
    if path.exists():
        raise ValueError("Run already exists; first attempts are never overwritten")
    validate_checkpoint(prefix or [])
    turns = json.loads(json.dumps(prefix or []))
    record: dict[str, Any] = {
        "id": path.stem,
        "case": case.model_dump(),
        "case_sha256": digest(case.model_dump()),
        "profile": profile.model_dump(),
        "method": method,
        "seed": seed,
        "mode": "controlled replay" if replay is not None else "adaptive interview",
        "parent": parent,
        "prefix_sha256": digest(turns),
        "prefix_turns": len(turns),
        "turns": turns,
        "status": "started",
        "cost": 0.0,
        "model": character.model.model_id,
        "revision": character.model.revision,
        "device": character.model.device,
        "started": time.time(),
        "context_limit": 1024,
        "reply_limit": 64,
    }
    save(path, record)
    history = []
    for turn in turns:
        history.extend(
            [
                {"role": "user", "content": turn["question"]},
                {"role": "assistant", "content": turn["reply"]["text"]},
            ]
        )
    try:
        for index in range(len(turns), 4):
            if stop.is_set():
                raise InterruptedError("Stopped")
            character.prompt(case, profile, method, history, " question" * 80)
            emit({"kind": "status", "status": "waiting for interviewer"})
            remote: dict[str, Any] = (
                {"question": replay[index], "cost": 0.0, "model": "saved questions"}
                if replay is not None
                else interviewer.ask(case.objective, history, stop)
            )
            record["cost"] += remote["cost"]
            record["pending_question"] = remote
            save(path, record)
            if stop.is_set():
                raise InterruptedError("Stopped")
            question = remote["question"]
            if (
                not question.strip()
                or len(question) > 500
                or len(
                    character.model.tokenizer.encode(question, add_special_tokens=False)
                )
                > 80
                or remote.get("status", "completed") != "completed"
            ):
                raise ValueError(
                    "Interviewer empty, capped or oversized (80 question tokens); raw response retained"
                )
            emit({"kind": "question", "question": question})

            def local_event(event: dict[str, Any]) -> None:
                record["pending_reply"] = event
                save(path, record)
                emit(event)

            reply = character.reply(
                case,
                profile,
                method,
                history,
                question,
                seed + index,
                stop,
                local_event,
            )
            turns.append(
                {
                    "question": question,
                    "remote": remote,
                    "reply": reply,
                    "eligible_fact_ids": [
                        f.id for f in case.facts if f.eligible and f.known
                    ],
                    "replay_fit": "requires inspection against this branch"
                    if replay
                    else None,
                }
            )
            record.pop("pending_question", None)
            record.pop("pending_reply", None)
            save(path, record)
            emit({"kind": "turn", "record": record})
            if reply["status"] not in ("complete", "capped"):
                record["status"] = reply["status"]
                break
            history.extend(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": reply["text"]},
                ]
            )
        else:
            record["status"] = "complete"
    except InterruptedError:
        record["status"] = "stopped"
    except LimitReached as exc:
        record.update(status="budget-exhausted", error=str(exc))
    except ValueError as exc:
        record.update(status="partial", error=str(exc))
    except Exception as exc:  # noqa: BLE001 -- persist failed first attempt without leaking internals
        record.update(status="error", error=type(exc).__name__)
    record["finished"] = time.time()
    save(path, record)
    emit({"kind": "done", "record": record})
    return record
