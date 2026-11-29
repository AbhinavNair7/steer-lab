"""One crash-conservative ledger shared by every M5 caller on this checkout."""

import json
import logging
import os
import sqlite3
import subprocess
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .settings import API_ROOT


def shared_state() -> Path:
    # Git worktrees are alternate checkouts of this same local experiment.
    result = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=API_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=5,
    )
    common = Path(result.stdout.strip()) if result.returncode == 0 else None
    root = (
        common.parent / "api"
        if common and (common.parent / "api").is_dir()
        else API_ROOT
    )
    return root / ".cache/behaviour-lab"


STATE = shared_state()
WATCHDOG_GRACE_SECONDS = 10.0
logger = logging.getLogger(__name__)


class LimitReached(RuntimeError):
    pass


class Ledger:
    def __init__(
        self,
        path: Path = STATE / "ledger.sqlite3",
        *,
        usd_cap: float | None = 100.0,
        seconds_cap: float | None = 7200.0,
        soft: frozenset[str] = frozenset(),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        # Caps are per study ledger; M5's default file keeps its persisted caps.
        if path.resolve() == (STATE / "ledger.sqlite3").resolve() and (
            usd_cap,
            seconds_cap,
        ) != (
            100.0,
            7200.0,
        ):
            raise ValueError("Cannot change persisted M5 caps")
        self.caps = {"usd": usd_cap, "seconds": seconds_cap}
        # Owner-approved soft ceilings: reservations past the cap are marked, not refused.
        self.soft = soft
        with self.connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS entries (id TEXT PRIMARY KEY, kind TEXT, label TEXT, reserved REAL, actual REAL, state TEXT, metadata TEXT)"
            )
            db.execute("CREATE TABLE IF NOT EXISTS ledger_meta (id TEXT PRIMARY KEY)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS ledger_caps (kind TEXT PRIMARY KEY, cap REAL)"
            )
            db.execute("BEGIN IMMEDIATE")
            # The first caller fixes this file's caps; later callers must match them.
            stored = dict(db.execute("SELECT kind, cap FROM ledger_caps").fetchall())
            if not stored:
                db.executemany(
                    "INSERT INTO ledger_caps VALUES (?,?)", self.caps.items()
                )
            elif stored != self.caps:
                raise ValueError(
                    f"Ledger caps are fixed at {stored}; refusing {self.caps}"
                )
            if not db.execute(
                "SELECT id FROM ledger_meta WHERE id='initialised'"
            ).fetchone():
                snapshot = (
                    API_ROOT.parent
                    / "docs/results/behaviour-lab-v1/budget-snapshot.json"
                )
                if (
                    path == STATE / "ledger.sqlite3"
                    and snapshot.exists()
                    and not db.execute("SELECT id FROM entries LIMIT 1").fetchone()
                ):
                    saved = json.loads(snapshot.read_text())
                    if saved["usd_cap"] != 100 or saved["seconds_cap"] != 7200:
                        raise ValueError("Cannot change persisted M5 caps")
                    for row in saved["entries"]:
                        db.execute(
                            "INSERT INTO entries VALUES (?,?,?,?,?,?,?)",
                            tuple(
                                row[k]
                                for k in (
                                    "id",
                                    "kind",
                                    "label",
                                    "reserved",
                                    "actual",
                                    "state",
                                    "metadata",
                                )
                            ),
                        )
                db.execute("INSERT INTO ledger_meta VALUES ('initialised')")

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def reserve(self, kind: str, amount: float, label: str) -> str:
        import math

        cap = self.caps[kind]
        if not math.isfinite(amount) or amount <= 0:
            raise ValueError("Invalid reservation")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            uncertain = db.execute(
                "SELECT COUNT(*) FROM entries WHERE kind=? "
                "AND (state='uncertain' OR (kind='usd' AND state='reserved'))",
                (kind,),
            ).fetchone()[0]
            used = db.execute(
                "SELECT COALESCE(SUM(COALESCE(actual,reserved)),0) FROM entries WHERE kind=?",
                (kind,),
            ).fetchone()[0]
            if not math.isfinite(used) or used < 0:
                raise LimitReached("Corrupt budget ledger; no dispatch")
            over = cap is not None and used + amount > cap
            if uncertain or (over and kind not in self.soft):
                raise LimitReached("Budget exhausted or unresolved usage; no dispatch")
            key = uuid.uuid4().hex
            db.execute(
                "INSERT INTO entries VALUES (?,?,?,?,NULL,?,?)",
                (key, kind, label, amount, "reserved", json.dumps({"over_cap": over})),
            )
        return key

    def finish(self, key: str, amount: float | None, metadata: dict[str, Any]) -> None:
        import math

        if amount is not None and (not math.isfinite(amount) or amount < 0):
            raise ValueError("Invalid usage")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT reserved,state FROM entries WHERE id=?", (key,)
            ).fetchone()
            if row is None or row[1] != "reserved":
                raise ValueError("Reservation already settled or missing")
            if amount is not None and amount > row[0]:
                logger.error("Usage exceeded reservation for ledger entry %s", key)
            db.execute(
                "UPDATE entries SET actual=?,state=?,metadata=? WHERE id=?",
                (
                    amount,
                    "complete" if amount is not None else "uncertain",
                    json.dumps(metadata),
                    key,
                ),
            )

    def reconcile_usd(self, key: str, amount: float, note: str) -> None:
        """Owner-only recovery after checking provider billing and stopping callers."""
        import math

        if not math.isfinite(amount) or amount < 0 or not note.strip():
            raise ValueError("Reconciliation needs finite nonnegative USD and a note")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT kind,state,metadata,reserved FROM entries WHERE id=?", (key,)
            ).fetchone()
            if (
                row is None
                or row[0] != "usd"
                or row[1] not in {"reserved", "uncertain"}
            ):
                raise ValueError("Only unresolved USD entries can be reconciled")
            metadata = json.loads(row[2])
            metadata["owner_reconciliation"] = {
                "note": note,
                "previous_state": row[1],
                "actual_usd": amount,
            }
            if amount > row[3]:
                logger.error("Usage exceeded reservation for ledger entry %s", key)
            db.execute(
                "UPDATE entries SET actual=?,state='complete',metadata=? WHERE id=?",
                (amount, json.dumps(metadata), key),
            )

    def snapshot(self) -> dict[str, Any]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT id,kind,label,reserved,actual,state,metadata FROM entries ORDER BY rowid"
            ).fetchall()
        entries = [
            dict(
                zip(
                    ("id", "kind", "label", "reserved", "actual", "state", "metadata"),
                    row,
                    strict=True,
                )
            )
            for row in rows
        ]
        return {
            "usd_cap": self.caps["usd"],
            "seconds_cap": self.caps["seconds"],
            "usd": sum(
                r["actual"] if r["actual"] is not None else r["reserved"]
                for r in entries
                if r["kind"] == "usd"
            ),
            "seconds": sum(
                r["actual"] if r["actual"] is not None else r["reserved"]
                for r in entries
                if r["kind"] == "seconds"
            ),
            "entries": entries,
        }

    @contextmanager
    def local(self, label: str, maximum: float = 120) -> Iterator[float]:
        import math

        if not math.isfinite(maximum) or maximum <= 0:
            raise ValueError("Invalid local deadline")
        # Reserve the hard bound, including time for cooperative cleanup. An
        # unfinished seconds row stays charged at this amount without blocking.
        hard_limit = maximum + WATCHDOG_GRACE_SECONDS
        key = self.reserve("seconds", hard_limit, label)
        start = time.monotonic()
        watchdog = threading.Timer(hard_limit, lambda: os._exit(124))
        watchdog.daemon = True
        watchdog.start()
        try:
            yield start + maximum
        finally:
            watchdog.cancel()
            self.finish(key, time.monotonic() - start, {"label": label})


@contextmanager
def model_owner(path: Path = STATE / "model.lock") -> Iterator[None]:
    """A separate process cannot load or use a second local character concurrently."""
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Local model already owned by another process") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
