"""Replay storage — one JSONL file per run, filesystem is the source of truth.

Hardened for the ways this actually breaks in production: a process killed
mid-write leaves a torn final line; two writers (a run and a fork of it) touch
the directory at once; a run log grows past what a UI can load; and secrets
must never land on disk.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path

from .events import Event
from .redaction import Redactor

_RUN_ID_RE = re.compile(r"^run_[A-Za-z0-9_\-]{1,64}$")

try:  # POSIX advisory locking; absent on Windows
    import fcntl
except ImportError:  # pragma: no cover - platform dependent
    fcntl = None  # type: ignore[assignment]


class RunStore:
    def __init__(
        self,
        root: str | Path = "runs",
        redactor: Redactor | None = None,
        max_event_bytes: int = 256_000,
    ):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.redactor = redactor if redactor is not None else Redactor(enabled=True)
        self.max_event_bytes = max_event_bytes
        self.corrupt_lines: dict[str, int] = {}

    def new_run_id(self) -> str:
        return time.strftime("run_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]

    def path(self, run_id: str) -> Path:
        if not _RUN_ID_RE.match(run_id or ""):
            raise ValueError(f"invalid run id: {run_id!r}")
        return self.root / f"{run_id}.jsonl"

    def append(self, run_id: str, event: Event) -> None:
        line = self.redactor.event(event).to_json()
        if len(line) > self.max_event_bytes:
            # never let one pathological payload make the log unreadable
            trimmed = Event(
                seq=event.seq,
                type=event.type,
                data={
                    "_oversized": True,
                    "original_bytes": len(line),
                    "type": event.type,
                    "preview": line[: self.max_event_bytes // 2],
                },
                ts=event.ts,
            )
            line = trimmed.to_json()
        with open(self.path(run_id), "a") as f:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())
            finally:
                if fcntl is not None:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def _read_lines(self, run_id: str) -> list[str]:
        p = self.path(run_id)
        if not p.exists():
            return []
        with open(p, encoding="utf-8", errors="replace") as f:
            return [ln for ln in f if ln.strip()]

    def events(
        self, run_id: str, since_seq: int | None = None, limit: int | None = None
    ) -> list[Event]:
        """Parse a run log, skipping any torn/corrupt lines (counted, not fatal)."""
        out: list[Event] = []
        corrupt = 0
        for line in self._read_lines(run_id):
            try:
                ev = Event.from_json(line)
            except (json.JSONDecodeError, KeyError, TypeError):
                corrupt += 1
                continue
            if since_seq is not None and ev.seq <= since_seq:
                continue
            out.append(ev)
            if limit is not None and len(out) >= limit:
                break
        if corrupt:
            self.corrupt_lines[run_id] = corrupt
        return out

    def exists(self, run_id: str) -> bool:
        try:
            return self.path(run_id).exists()
        except ValueError:
            return False

    def summary(self, run_id: str) -> dict | None:
        events = self.events(run_id)
        if not events:
            return None
        first, last = events[0], events[-1]
        score = next(
            (e.data for e in reversed(events) if e.type == "score"), None
        )
        return {
            "run_id": run_id,
            "task": first.data.get("task", ""),
            "scenario": first.data.get("scenario"),
            "parent_run": first.data.get("parent_run"),
            "fork_step": first.data.get("fork_step"),
            "created": first.ts,
            "status": last.data.get("status", "running")
            if last.type == "run_end"
            else "running",
            "events": len(events),
            "score": score,
            "corrupt_lines": self.corrupt_lines.get(run_id, 0),
        }

    def list_runs(self, limit: int | None = None) -> list[dict]:
        """Run summaries, newest first. Unreadable runs are skipped, not fatal."""
        out = []
        for p in sorted(self.root.glob("run_*.jsonl"), reverse=True):
            try:
                s = self.summary(p.stem)
            except (OSError, ValueError):
                continue
            if s:
                out.append(s)
            if limit is not None and len(out) >= limit:
                break
        return out
