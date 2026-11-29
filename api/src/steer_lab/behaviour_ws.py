"""Single-owner lab transport, with durable first attempts and explicit forks."""

import asyncio
import contextlib
import json
import logging
import math
import threading
from pathlib import Path
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from .behaviour import STUDY, Character, interview, validate_checkpoint
from .behaviour_budget import Ledger
from .behaviour_protocol import (
    LAB_CLIENT,
    LabCatalog,
    LabError,
    LabList,
    LabRun,
    LabStart,
    LabStop,
    LabUpdate,
)
from .behaviour_remote import Interviewer, price_usage
from .behaviour_spec import AXES, Case, Profile, cases, character_prompt, profiles
from .dials import DirectionRecord, digest
from .model import LoadedModel


def vectors_for(model: LoadedModel) -> dict[str, Any]:
    if model.model_id == "tiny-random-test-only":
        return {
            a: {
                "unit": [1.0] + [0.0] * 31,
                "typical_size": 0.5,
                "levels": {"low": -0.05, "middle": 0.0, "high": 0.05},
                "status": "Synthetic test vector; no behavioural evidence",
            }
            for a in ("detail", "cooperation", "anxiety")
        }
    policy = json.loads((STUDY / "policy.json").read_text())
    contract = {
        "cases": [c.model_dump() for c in cases()],
        "role_prompts": [
            character_prompt(c, Profile(id="neutral"), "neutral") for c in cases()
        ],
        "axes": AXES,
    }
    if digest(contract) != policy["case_contract_sha256"]:
        raise ValueError("M5 case/behaviour contract differs from frozen policy")
    found = {}
    for path in STUDY.glob("vector-*.json"):
        row = json.loads(path.read_text())
        if digest(row) != policy["vector_sha256"].get(
            path.stem.removeprefix("vector-")
        ):
            raise ValueError("M5 vector file differs from frozen policy")
        DirectionRecord.model_validate(row)
        if (
            row["model"] != model.model_id
            or row["revision"] != model.revision
            or row["layer"] != 14
        ):
            raise ValueError("M5 vector model identity mismatch")
        manifests = [json.loads(p.read_text()) for p in STUDY.glob("*-manifest.json")]
        if not any(
            m.get("sha256") == row["identity"]
            and digest({k: v for k, v in m.items() if k != "sha256"}) == m["sha256"]
            for m in manifests
        ):
            raise ValueError("M5 manifest identity mismatch")
        for level, amount in row["levels"].items():
            if level not in ("low", "middle", "high") or not math.isfinite(amount):
                raise ValueError("Invalid M5 level")
            checks = [t for t in row["tested"] if t["coefficient"] == amount]
            if not checks or not all(t["coherent"] for t in checks):
                raise ValueError("Unmeasured or disruptive M5 level")
        found[path.stem.removeprefix("vector-")] = row
    return found


async def lab_socket(
    ws: WebSocket, model: LoadedModel, owner: asyncio.Lock, ledger: Ledger, folder: Path
) -> None:
    from .ws import allowed_origin

    if not allowed_origin(ws.headers.get("origin")):
        await ws.close(code=1008)
        return
    await ws.accept()
    test = model.model_id == "tiny-random-test-only"
    vectors = vectors_for(model)
    assessment_path = STUDY / "evidence-status.json"
    assessment = (
        json.loads(assessment_path.read_text())
        if assessment_path.exists() and not test
        else {}
    )
    supported = profiles()
    by_profile = {p.id: p for p in supported}
    by_case = {c.id: c for c in cases()}
    internal = [
        p.id
        for p in supported
        if all(
            a in vectors and level in vectors[a]["levels"]
            for a, level in p.targets.items()
        )
    ]
    # Combination entries are enabled only by separately frozen joint measurements.
    joint = STUDY / "combinations.json"
    if joint.exists() and not test:
        joint_rows = json.loads(joint.read_text())
        policy = json.loads((STUDY / "policy.json").read_text())
        if digest(joint_rows) != policy.get("combinations_sha256"):
            raise ValueError("Combination list differs from frozen policy")
        for item in joint_rows:
            profile = Profile.model_validate(item["profile"])
            supported.append(profile)
            by_profile[profile.id] = profile
            if item["coherent"] and item["vector_sha256"] == {
                a: digest(vectors[a]) for a in profile.targets
            }:
                internal.append(profile.id)
    folder.mkdir(parents=True, exist_ok=True)

    def records() -> dict[str, dict[str, Any]]:
        paths = list(folder.glob("*.json"))
        if not test:
            paths += list(STUDY.glob("*interview-*.json"))
        found = {}
        notes_path = STUDY / "path-observations.json"
        notes = (
            json.loads(notes_path.read_text())
            if notes_path.exists() and not test
            else {}
        )
        for path in paths:
            try:
                record = json.loads(path.read_text())
                record["observations"] = notes.get(path.stem, [])
                remote = [
                    t["remote"] for t in record["turns"][record["prefix_turns"] :]
                ]
                if record.get("pending_question"):
                    remote.append(record["pending_question"])
                record["usage_cost"] = sum(
                    price_usage(r["usage"]) if r.get("usage") else r["cost"]
                    for r in remote
                )
                json.dumps(LabRun.model_validate(record).model_dump(), allow_nan=False)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                # Retain the failed file, without exposing its contents in logs.
                logging.getLogger(__name__).warning(
                    "Skipping malformed lab record %s", path.name
                )
                continue
            found[path.stem] = record
        return found

    async def catalog() -> None:
        budget = ledger.snapshot()
        await ws.send_json(
            LabCatalog(
                cases=list(by_case.values()),
                profiles=supported,
                internal_profiles=internal,
                evidence={
                    a: assessment.get(a, r["status"]) for a, r in vectors.items()
                },
                definitions={a: d["levels"] for a, d in AXES.items()},
                budget_usd=budget["usd"],
                budget_seconds=budget["seconds"],
                test_mode=test,
                runs=[LabRun.model_validate(r) for r in records().values()],
            ).model_dump()
        )

    stop = threading.Event()
    task: asyncio.Task[None] | None = None
    active_id: str | None = None
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    def emit(event: dict[str, Any]) -> None:
        update = LabUpdate(request_id=active_id or "", **event).model_dump()
        loop.call_soon_threadsafe(queue.put_nowait, update)

    async def writer() -> None:
        while True:
            await ws.send_json(await queue.get())

    writer_task = asyncio.create_task(writer())

    async def run(
        command: LabStart,
        case: Case,
        profile: Profile,
        prefix: list[dict[str, Any]],
        questions: list[str] | None,
    ) -> None:
        try:
            await asyncio.to_thread(
                interview,
                Character(model, ledger, vectors),
                Interviewer(ledger, test=test),
                case,
                profile,
                command.method,
                command.seed,
                stop,
                folder / (command.request_id + ".json"),
                prefix=prefix,
                parent=command.parent,
                replay=questions,
                emit=emit,
            )
        finally:
            owner.release()

    try:
        await catalog()
        while True:
            raw = await ws.receive_text()
            response_id: str | None = None
            try:
                if len(raw) > 4000:
                    raise ValueError("Lab request too large")
                command = LAB_CLIENT.validate_json(raw)
                if not isinstance(command, LabList):
                    response_id = command.request_id
                if isinstance(command, LabStop):
                    if command.request_id != active_id:
                        raise ValueError("Stale stop request")
                    stop.set()
                    continue
                if isinstance(command, LabList):
                    await catalog()
                    continue
                if (folder / (command.request_id + ".json")).exists():
                    raise ValueError(
                        "Request already recorded; inspect the saved first attempt"
                    )
                if owner.locked():
                    raise ValueError(
                        "Local model is busy; stop or wait for the active run"
                    )
                if (
                    command.case_id not in by_case
                    or command.profile_id not in by_profile
                ):
                    raise ValueError("Unknown case or profile")
                profile = by_profile[command.profile_id]
                if command.method == "neutral" and profile.targets:
                    raise ValueError("Neutral requires no added controls")
                if command.method == "internal" and profile.id not in internal:
                    raise ValueError("Internal setting or combination unavailable")
                prefix = []
                questions = None
                case = by_case[command.case_id]
                if command.parent:
                    parent = records().get(command.parent)
                    if (
                        parent is None
                        or parent["case_sha256"] != digest(case.model_dump())
                        or parent["seed"] != command.seed
                    ):
                        raise ValueError("Fork/replay requires matching case and seed")
                    if command.checkpoint > len(parent["turns"]):
                        raise ValueError("Checkpoint is not complete")
                    prefix = parent["turns"][: command.checkpoint]
                    validate_checkpoint(prefix)
                    if command.replay:
                        if len(parent["turns"]) != 4:
                            raise ValueError("Replay needs four saved questions")
                        validate_checkpoint(parent["turns"])
                        questions = [t["question"] for t in parent["turns"]]
                elif command.checkpoint or command.replay:
                    raise ValueError("Checkpoint/replay needs a saved parent")
                await owner.acquire()
                active_id = command.request_id
                stop.clear()
                task = asyncio.create_task(
                    run(command, case, profile, prefix, questions)
                )
            except (ValueError, ValidationError) as exc:
                await ws.send_json(
                    LabError(
                        request_id=response_id,
                        message="Invalid lab request: " + str(exc).split("\n")[0],
                    ).model_dump()
                )
    except WebSocketDisconnect:
        pass
    finally:
        stop.set()
        if task:
            await task
        writer_task.cancel()
        with contextlib.suppress(
            asyncio.CancelledError, WebSocketDisconnect, RuntimeError
        ):
            await writer_task
