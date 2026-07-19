"""Event model. A run is an append-only sequence of typed events (JSONL on disk).

Event types:
    run_start    {task, messages?, scenario?, parent_run?, fork_step?}
    model_turn   {text, tool_calls: [{id, name, args}]}
    tool_call    {call_id, name, args}
    tool_result  {call_id, name, ok, result?, error?, latency_ms}
    violation    {policy, severity, message, at_seq}
    score        {score, violations, per_policy}          (final summary)
    run_end      {status, final_output?, error?}
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field


@dataclass
class Event:
    seq: int
    type: str
    data: dict
    ts: float = field(default_factory=time.time)

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"), default=str)

    @staticmethod
    def from_json(line: str) -> "Event":
        d = json.loads(line)
        return Event(seq=d["seq"], type=d["type"], data=d["data"], ts=d.get("ts", 0.0))
