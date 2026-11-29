"""Terminal client for the same measured engine session as the WebSocket service."""

import threading

from .dials import load_dials
from .model import load
from .protocol import Message, Rail, ReplyMetrics, Rewind, Say, TokenEvent
from .scenes import load_scene
from .session import Session, SessionError
from .settings import API_ROOT, settings


def chat(case_id: str | None) -> None:
    config = settings()
    evidence = config.evidence()
    assert config.model
    loaded = load(
        config.model,
        config.device,
        config.dtype,
        revision=evidence["gates"]["S2"]["revision"],
        local_files_only=True,
    )
    scene = load_scene(API_ROOT / config.scene_file)
    session = Session(
        loaded, scene, load_dials(loaded, scene, evidence), evidence["gates"]
    )
    ready = session.start(None, case_id)
    print(f"{session.case.name} | {loaded.model_id} | {loaded.device}")
    print(
        "Fictional practice toy. /dial NAME -1..1, /rewind TOKEN, /quit. Session is not saved."
    )
    if evidence.get("owner_exception"):
        print("S2 coherence failed; the owner accepted the recorded anxiety tail.")
    for dial in ready.dials:
        print(f"{dial.id}: {dial.value:+.2f} — {dial.status}")
    print("Replies are capped at 64 tokens. Absolute NLL has no live neutral baseline.")
    printed = ""
    last_rail: Rail | None = None

    def emit(event: Message) -> None:
        nonlocal printed, last_rail
        if isinstance(event, TokenEvent):
            stable = event.text.rstrip("\ufffd")
            if stable.startswith(printed):
                print(stable[len(printed) :], end="", flush=True)
                printed = stable
        elif isinstance(event, Rail):
            last_rail = event
        elif isinstance(event, ReplyMetrics):
            surprise = (
                f"{event.nll:.3f} nats/token"
                if event.nll is not None
                else "no reply tokens"
            )
            print(
                f"\nSurprise: {surprise}; repetition: {event.repetition:.1%}"
                + (
                    " (above 20% calibration limit)"
                    if event.repetition_exceeded
                    else ""
                )
            )

    while True:
        try:
            message = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if message == "/quit":
            return
        if not message:
            continue
        try:
            if message.startswith("/dial "):
                parts = message.split()
                name, value = (
                    ("anxiety", parts[1]) if len(parts) == 2 else (parts[1], parts[2])
                )
                session.set_dials({name: float(value)})
                print(f"{name} {float(value):+.2f}")
                continue
            command: Say | Rewind
            if message.startswith("/rewind "):
                command = Rewind(type="rewind", token=int(message.split()[1]))
            else:
                command = Say(type="say", text=message)
            printed = ""
            last_rail = None
            print("Model > ", end="", flush=True)
            done = session.generate(command, threading.Event(), emit)
            if last_rail is not None:
                print("Attention shares, last eight tokens (not a causal explanation):")
                for line_id, share in last_rail.shares.items():
                    print(f"  {line_id:24s} {share:.4f}")
            print(
                f"Reply tokens: {done.reply_start}–{done.reply_start + done.reply_tokens}; "
                f"reroll with /rewind {done.reply_start}"
            )
        except (SessionError, ValueError, IndexError):
            print(
                "Invalid or unavailable request. Use /dial NAME -1..1 or /rewind TOKEN."
            )
