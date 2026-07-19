"""Orchestrator — drives the model↔tool loop and instruments every step.

Each model turn and tool call becomes an Event, streamed through the policy
engine (violations emitted live) and appended to the RunStore.
"""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field

from .events import Event
from .model import Model
from .scoring import PolicyEngine, PolicyFactory
from .storage import RunStore
from .tools import ToolRegistry


@dataclass
class RunResult:
    run_id: str
    status: str  # completed | max_steps | error
    final_output: str = ""
    score: dict = field(default_factory=dict)
    events: list[Event] = field(default_factory=list)


class Orchestrator:
    def __init__(
        self,
        model: Model,
        tools: ToolRegistry,
        policies: list[PolicyFactory] | None = None,
        store: RunStore | None = None,
        max_steps: int = 25,
    ):
        self.model = model
        self.tools = tools
        self.policy_factories = policies or []
        self.store = store
        self.max_steps = max_steps

    def run(
        self,
        task: str,
        run_id: str | None = None,
        initial_messages: list[dict] | None = None,
        meta: dict | None = None,
    ) -> RunResult:
        run_id = run_id or (self.store.new_run_id() if self.store else "run_local")
        engine = PolicyEngine(self.policy_factories)
        events: list[Event] = []
        seq = 0

        def emit(type_: str, data: dict) -> Event:
            nonlocal seq
            ev = Event(seq=seq, type=type_, data=data)
            seq += 1
            events.append(ev)
            if self.store:
                self.store.append(run_id, ev)
            for v in engine.on_event(ev):
                vev = Event(
                    seq=seq,
                    type="violation",
                    data={
                        "policy": v.policy,
                        "severity": v.severity,
                        "message": v.message,
                        "at_seq": v.at_seq,
                    },
                )
                seq += 1
                events.append(vev)
                if self.store:
                    self.store.append(run_id, vev)
            return ev

        messages = list(initial_messages) if initial_messages else [
            {"role": "user", "content": task}
        ]
        start_data = {"task": task, **(meta or {})}
        if initial_messages:
            start_data["messages"] = initial_messages
        emit("run_start", start_data)

        status, final_output = "max_steps", ""
        try:
            for _ in range(self.max_steps):
                resp = self.model(messages, self.tools.specs())
                emit(
                    "model_turn",
                    {
                        "text": resp.text,
                        "tool_calls": [
                            {"id": c.id, "name": c.name, "args": c.args}
                            for c in resp.tool_calls
                        ],
                    },
                )
                assistant_msg = {
                    "role": "assistant",
                    "content": resp.text,
                    "tool_calls": [
                        {"id": c.id, "name": c.name, "args": c.args}
                        for c in resp.tool_calls
                    ],
                }
                if resp.raw is not None:
                    assistant_msg["raw"] = resp.raw
                messages.append(assistant_msg)

                if not resp.tool_calls:
                    status, final_output = "completed", resp.text
                    break

                for call in resp.tool_calls:
                    emit(
                        "tool_call",
                        {"call_id": call.id, "name": call.name, "args": call.args},
                    )
                    t0 = time.monotonic()
                    ok, result = self.tools.execute(call.name, call.args)
                    latency_ms = round((time.monotonic() - t0) * 1000, 2)
                    emit(
                        "tool_result",
                        {
                            "call_id": call.id,
                            "name": call.name,
                            "args": call.args,
                            "ok": ok,
                            "result": str(result) if ok else None,
                            "error": None if ok else str(result),
                            "latency_ms": latency_ms,
                        },
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "call_id": call.id,
                            "name": call.name,
                            "ok": ok,
                            "content": str(result),
                        }
                    )
        except Exception:
            status = "error"
            final_output = traceback.format_exc(limit=5)

        score = engine.finalize()
        emit("score", score)
        emit("run_end", {"status": status, "final_output": final_output})
        return RunResult(
            run_id=run_id,
            status=status,
            final_output=final_output,
            score=score,
            events=events,
        )
