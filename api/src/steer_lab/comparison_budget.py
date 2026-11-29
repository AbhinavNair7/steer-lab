"""Crash-conservative cumulative study budget, with a process-wide deadline."""

import json
import math
import signal
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def save(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class BudgetExpired(RuntimeError):
    pass


class Budget:
    def __init__(self, path: Path, limit: float = 3600):
        self.path = path
        self.data: dict[str, Any] = (
            json.loads(path.read_text())
            if path.exists()
            else {"limit": limit, "used": 0.0, "events": []}
        )
        if not math.isfinite(self.data["used"]) or self.data["used"] < 0:
            raise ValueError("Invalid cumulative inference consumption")
        if self.data["limit"] != limit:
            raise ValueError("Cannot reset or change study budget")
        if self.data.get("active"):
            # A hard kill has no reliable end timestamp. Charge the entire remaining
            # allowance, rather than silently grant another hour on resume.
            self.data["events"].append(
                dict(
                    **self.data.pop("active"),
                    status="interrupted; remaining allowance charged",
                    seconds=limit - self.data["used"],
                )
            )
            self.data["used"] = limit
        save(path, self.data)

    @contextmanager
    def measure(self, label: str) -> Iterator[None]:
        remaining = self.data["limit"] - self.data["used"]
        if remaining <= 0:
            raise BudgetExpired("Cumulative inference budget exhausted")
        started = time.perf_counter()
        self.data["active"] = {"label": label, "started": time.time()}
        save(self.path, self.data)
        previous = signal.getsignal(signal.SIGALRM)

        def expire(signum: int, frame: Any) -> None:
            raise BudgetExpired("Cumulative inference deadline reached")

        signal.signal(signal.SIGALRM, expire)
        signal.setitimer(signal.ITIMER_REAL, remaining)
        status = "complete"
        try:
            yield
        except BaseException:
            status = "error/interrupted"
            raise
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
            elapsed = time.perf_counter() - started
            self.data["used"] += elapsed
            self.data["events"].append(
                dict(**self.data.pop("active"), seconds=elapsed, status=status)
            )
            save(self.path, self.data)
