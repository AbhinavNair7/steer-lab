"""Loopback streaming transport; one inference worker owns the local model at a time."""

import asyncio
import contextlib
import os
import tempfile
import threading
from collections.abc import AsyncIterator
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from .behaviour_budget import STATE, Ledger, model_owner
from .behaviour_ws import lab_socket
from .dials import CalibratedDial, load_dials
from .model import LoadedModel, load
from .protocol import (
    CLIENT,
    Error,
    Message,
    Rewind,
    Say,
    SetDials,
    SetEmphasis,
    Start,
    Stop,
)
from .scenes import Scene, load_scene
from .session import Session, SessionError
from .settings import API_ROOT, settings


def allowed_origin(origin: str | None) -> bool:
    if origin is None:
        return True  # Local CLI clients do not send an Origin header.
    parsed = urlparse(origin)
    return parsed.scheme in ("http", "https") and parsed.hostname in (
        "localhost",
        "127.0.0.1",
        "::1",
    )


def create_app(
    model: LoadedModel | None = None,
    *,
    dials: dict[str, CalibratedDial] | None = None,
    gates: dict[str, Any] | None = None,
) -> FastAPI:
    engine = model
    measured_dials = dials or {}
    measured_gates = gates or {}
    scene: Scene | None = None
    limitations: list[str] = []
    owner = asyncio.Lock()
    ledger: Ledger | None = None
    lab_folder = STATE / "runs"
    resources = ExitStack()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        nonlocal engine, measured_dials, measured_gates, scene, ledger, lab_folder
        test = os.environ.get("STEER_TEST_MODEL") == "1" or (
            engine is not None and engine.model_id == "tiny-random-test-only"
        )
        state = (
            Path(resources.enter_context(tempfile.TemporaryDirectory()))
            if test
            else STATE
        )
        ledger = Ledger(state / "ledger.sqlite3")
        lab_folder = state / "runs"
        config = settings()
        if not test:
            config.evidence()
            resources.enter_context(model_owner())
        scene = load_scene(API_ROOT / config.scene_file)
        if engine is None:
            if os.environ.get("STEER_TEST_MODEL") == "1":
                from .tiny import tiny_dials, tiny_model

                engine = tiny_model()
                measured_dials = tiny_dials()
                limitations.append("Random-weight test model: transport checks only.")
            else:
                evidence = config.evidence()
                assert config.model is not None
                # Shared M3 service startup is independent of the M5 allowance.
                engine = await asyncio.to_thread(
                    load,
                    config.model,
                    config.device,
                    config.dtype,
                    revision=evidence["gates"]["S2"]["revision"],
                    local_files_only=True,
                )
                measured_dials = load_dials(engine, scene, evidence)
                measured_gates = evidence["gates"]
                if evidence.get("owner_exception"):
                    limitations.append(
                        "S2 coherence failed; the owner accepted the recorded coherence tail. "
                        "Surprise and repetition are measured on every reply."
                    )
        limitations.append(
            "Dials were calibrated individually on the first case, at 64 tokens. "
            "Combined settings, other cases and longer conversations are not validated; "
            "absolute NLL has no live neutral baseline."
        )
        try:
            yield
        finally:
            resources.close()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "ready": engine is not None,
            "context_limit": 1024,
            "reply_limit": 64,
            "model": engine.model_id if engine else None,
            "device": engine.device if engine else None,
            "capabilities": Session(
                engine, scene, measured_dials, measured_gates
            ).capabilities
            if engine is not None and scene is not None
            else [],
        }

    @app.websocket("/lab")
    async def experiment(ws: WebSocket) -> None:
        assert engine is not None and ledger is not None
        await lab_socket(ws, engine, owner, ledger, lab_folder)

    @app.websocket("/ws")
    async def websocket(ws: WebSocket) -> None:
        if not allowed_origin(ws.headers.get("origin")):
            await ws.close(code=1008)
            return
        await ws.accept()
        if engine is None or scene is None:
            await ws.send_json(
                Error(message="No measured model is configured.").model_dump()
            )
            await ws.close(code=1013)
            return
        if owner.locked():
            await ws.send_json(
                Error(message="This local engine already has a session.").model_dump()
            )
            await ws.close(code=1013)
            return
        await owner.acquire()
        session = Session(engine, scene, measured_dials, measured_gates, limitations)
        stop = threading.Event()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        worker: asyncio.Task[None] | None = None
        run_id: str | None = None

        def enqueue(event: Message) -> None:
            queue.put_nowait({**event.model_dump(), "run_id": run_id})

        async def write_events() -> None:
            while True:
                await ws.send_json(await queue.get())

        writer = asyncio.create_task(write_events())

        def emit(event: Message) -> None:
            loop.call_soon_threadsafe(enqueue, event)

        async def run_reply(command: Say | Rewind) -> None:
            try:
                terminal: Message = await asyncio.to_thread(
                    session.generate, command, stop, emit
                )
            except SessionError as exc:
                # These are bounded session validation messages, not raw model failures.
                terminal = Error(message="Invalid reply request: " + str(exc))
            except Exception:  # noqa: BLE001 -- preserve worker cleanup without leaking internals
                terminal = Error(
                    message="Local generation failed; start a new session."
                )
            # A completion event cannot race the still-running inference thread.
            enqueue(terminal)

        try:
            while True:
                raw = await ws.receive_text()
                if len(raw) > 16000:
                    enqueue(Error(message="Message exceeds the local size limit."))
                    continue
                try:
                    command = CLIENT.validate_json(raw)
                    if not isinstance(command, Start) and command.run_id != run_id:
                        raise ValueError("Stale run")
                    if isinstance(command, Stop):
                        stop.set()
                        continue
                    if worker and not worker.done():
                        raise ValueError(
                            "Stop the current reply before changing the session."
                        )
                    if isinstance(command, Start):
                        ready = session.start(
                            command.scene_id, command.case_id, command.mode
                        )
                        run_id = command.run_id
                        enqueue(ready)
                    elif isinstance(command, SetDials):
                        enqueue(session.set_dials(command.values))
                    elif isinstance(command, SetEmphasis):
                        enqueue(session.set_emphasis(command.line, command.weight))
                    elif isinstance(command, (Say, Rewind)):
                        if not session.active:
                            raise ValueError("Start a session first.")
                        stop.clear()
                        worker = asyncio.create_task(run_reply(command))
                    else:
                        enqueue(Error(message="This capability is unavailable."))
                except (ValidationError, ValueError):
                    enqueue(
                        Error(
                            message="Invalid or unavailable command for this session."
                        )
                    )
        except WebSocketDisconnect:
            pass
        finally:
            stop.set()
            try:
                if worker:
                    await worker
            finally:
                writer.cancel()
                with contextlib.suppress(
                    asyncio.CancelledError, WebSocketDisconnect, RuntimeError
                ):
                    await writer
                owner.release()

    return app


app = create_app()
