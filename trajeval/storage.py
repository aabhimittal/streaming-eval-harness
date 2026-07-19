"""Replay storage — one JSONL file per run, filesystem is the source of truth."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

from .events import Event


class RunStore:
    def __init__(self, root: str | Path = "runs"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def new_run_id(self) -> str:
        return time.strftime("run_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]

    def path(self, run_id: str) -> Path:
        if "/" in run_id or ".." in run_id:
            raise ValueError("invalid run id")
        return self.root / f"{run_id}.jsonl"

    def append(self, run_id: str, event: Event) -> None:
        with open(self.path(run_id), "a") as f:
            f.write(event.to_json() + "\n")
            f.flush()
            os.fsync(f.fileno())

    def events(self, run_id: str) -> list[Event]:
        p = self.path(run_id)
        if not p.exists():
            return []
        with open(p) as f:
            return [Event.from_json(line) for line in f if line.strip()]

    def exists(self, run_id: str) -> bool:
        return self.path(run_id).exists()

    def list_runs(self) -> list[dict]:
        """Run summaries derived from each file's first/last lines, newest first."""
        out = []
        for p in sorted(self.root.glob("run_*.jsonl"), reverse=True):
            run_id = p.stem
            try:
                with open(p) as f:
                    lines = [ln for ln in f if ln.strip()]
                if not lines:
                    continue
                first = json.loads(lines[0])
                last = json.loads(lines[-1])
                score = None
                for ln in reversed(lines):
                    d = json.loads(ln)
                    if d["type"] == "score":
                        score = d["data"]
                        break
                out.append(
                    {
                        "run_id": run_id,
                        "task": first["data"].get("task", ""),
                        "scenario": first["data"].get("scenario"),
                        "parent_run": first["data"].get("parent_run"),
                        "fork_step": first["data"].get("fork_step"),
                        "created": first.get("ts"),
                        "status": last["data"].get("status", "running")
                        if last["type"] == "run_end"
                        else "running",
                        "events": len(lines),
                        "score": score,
                    }
                )
            except (json.JSONDecodeError, KeyError):
                continue
        return out
