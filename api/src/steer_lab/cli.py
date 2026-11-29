"""CLI entry point for independently repeatable gates."""

import argparse
import json
import os
import platform
import re
from pathlib import Path
from typing import Any


def safe_error(exc: Exception) -> str:
    message = str(exc)
    if token := os.environ.get("HF_TOKEN"):
        message = message.replace(token, "[redacted]")
    return re.sub(r"(https?://[^\s?]+)\?[^\s]+", r"\1?[redacted]", message)


def summary(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: summary(item)
            for key, item in value.items()
            if key
            not in {"training", "calibration", "held_out", "direction", "rows", "text"}
        }
    if isinstance(value, list):
        return [summary(item) for item in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(prog="steer-lab")
    commands = parser.add_subparsers(dest="command", required=True)
    reconcile = commands.add_parser(
        "reconcile-usd", help="Owner-only settlement of unresolved M5 provider usage"
    )
    reconcile.add_argument("--ledger", type=Path, required=True)
    reconcile.add_argument("--entry", required=True)
    reconcile.add_argument("--actual-usd", type=float, required=True)
    reconcile.add_argument("--note", required=True)
    compare = commands.add_parser("compare", help="Bounded offline M2.1 comparison")
    compare.add_argument("--study", type=Path, required=True)
    compare.add_argument(
        "--phase", choices=("development", "development2", "final"), default="final"
    )
    compare.add_argument(
        "--action", choices=("prepare", "run", "blind", "summarize"), default="run"
    )
    compare.add_argument("--max-blocks", type=int)
    blind = commands.add_parser("blind", help="Owner's ten-pair blind steering check")
    blind.add_argument("--results", type=Path)
    chat_parser = commands.add_parser(
        "chat", help="Talk with the model selected by the spike"
    )
    chat_parser.add_argument("--case")
    serve = commands.add_parser("serve", help="Run the configured engine on localhost")
    serve.add_argument("--port", type=int, default=8000)
    gates = commands.add_parser("gates", help="Run S3–S6 on the selected cached model")
    gates.add_argument("--output", type=Path, required=True)
    dials = commands.add_parser(
        "build-dials", help="Build and measure the fixed dials locally"
    )
    dials.add_argument("--output", type=Path, required=True)
    dials.add_argument("--resume", action="store_true")
    spike = commands.add_parser("spike", help="Run an actual model capability gate")
    spike.add_argument("--model", required=True)
    spike.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    spike.add_argument("--dtype", choices=("bfloat16", "float16", "float32"))
    spike.add_argument("--gate", choices=("all", "S1", "S2"), default="all")
    spike.add_argument("--tokens", type=int, default=64)
    spike.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "reconcile-usd":
        from .behaviour_budget import Ledger, model_owner

        if not args.ledger.is_file():
            parser.error(
                "ledger must be an existing file; never recreate lost accounting"
            )
        try:
            with model_owner(args.ledger.parent / "model.lock"):
                Ledger(args.ledger).reconcile_usd(
                    args.entry, args.actual_usd, args.note
                )
        except (ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        print(f"Reconciled USD entry {args.entry}; no provider request made.")
        return
    if args.command == "compare":
        from .comparison import command

        if args.max_blocks is not None and args.max_blocks < 1:
            parser.error("max-blocks must be positive")
        command(args.study, args.phase, args.action, args.max_blocks)
        return
    if args.command == "serve":
        if not 1024 <= args.port <= 65535:
            parser.error("port must be in 1024–65535")
        import uvicorn

        uvicorn.run("steer_lab.ws:app", host="127.0.0.1", port=args.port)
        return
    if args.command in ("gates", "build-dials"):
        if args.command == "gates":
            from .m2_gates import run as run_gates

            run_gates(args.output)
        else:
            from .build_dials import run as run_dials

            run_dials(args.output, resume=args.resume)
        print(f"Measurements retained at {args.output}")
        return
    if args.command == "blind":
        from .blind import run_blind
        from .settings import API_ROOT, settings

        result_path = args.results
        if result_path is None:
            selected = settings()
            selected.evidence()
            assert selected.spike_result is not None
            result_path = API_ROOT / selected.spike_result
        run_blind(result_path)
        return
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    if args.command == "chat":
        from .chat import chat

        chat(args.case)
        return
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    import torch
    import transformers

    from .evaluate import run_s2
    from .full_spike import run_full
    from .spike import run_s1

    try:
        if args.gate == "all":
            result = run_full(
                args.model, args.device, args.tokens, args.output, args.dtype
            )
        elif args.gate == "S1":
            result = run_s1(args.model, args.device, args.tokens, args.dtype)
        else:
            result = run_s2(args.model, args.device, args.output, dtype_name=args.dtype)
        if args.gate == "S2":
            result["pass"] = result["automatic_pass"]
    except Exception as exc:  # noqa: BLE001 -- CLI boundary persists failures, always exits nonzero.
        result = {
            "gate": args.gate,
            "pass": False,
            "model": args.model,
            "device": args.device,
            "error_type": type(exc).__name__,
            "error": safe_error(exc),
            "status": "error; not a completed gate measurement",
        }
    result.update(
        {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "platform": platform.platform(),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if args.gate == "all" and "error" not in result:
        # Completed gate evidence is now in the canonical file; retain checkpoints
        # only when an interrupted or erroneous run needs recovery.
        for suffix in ("-partial.json", "-s2.json"):
            args.output.with_name(args.output.stem + suffix).unlink(missing_ok=True)
    print(json.dumps(summary(result), indent=2), flush=True)
    print(f"Evidence: {args.output}", flush=True)
    raise SystemExit(0 if result["pass"] else 1)


if __name__ == "__main__":
    main()
