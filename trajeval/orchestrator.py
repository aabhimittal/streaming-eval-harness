"""Orchestrator — drives the model↔tool loop and instruments every step.

Each model turn and tool call becomes an Event, streamed through the policy
engine (violations emitted live) and appended to the RunStore.

Production concerns handled here rather than left to the caller:
  * tool calls may run in parallel, each with its own timeout
  * a hung tool cannot hang the run (the call is abandoned, the run continues)
  * oversized tool output is truncated before it re-enters the context
  * a model that raises is retried with backoff, then recorded as an event
  * the whole run is bounded by steps *and* wall-clock deadline
"""

from __future__ import annotations

import time
import traceback
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Callable

from .events import Event
from .model import Model
from .scoring import PolicyEngine, PolicyFactory
from .storage import RunStore
from .tools import ToolRegistry
from .usage import Usage


@dataclass
class RunResult:
    run_id: str
    status: str  # completed | max_steps | deadline | error | model_error
    final_output: str = ""
    score: dict = field(default_factory=dict)
    events: list[Event] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)

    @property
    def violations(self) -> list[Event]:
        return [e for e in self.events if e.type == "violation"]


def _truncate(text: str, limit: int) -> tuple[str, bool, int]:
    raw = len(text)
    if raw <= limit:
        return text, False, raw
    head = limit * 2 // 3
    tail = limit - head
    return (
        f"{text[:head]}\n…[{raw - limit} bytes truncated]…\n{text[-tail:]}",
        True,
        raw,
    )


class Orchestrator:
    def __init__(
        self,
        model: Model,
        tools: ToolRegistry,
        policies: list[PolicyFactory] | None = None,
        store: RunStore | None = None,
        max_steps: int = 25,
        tool_timeout_s: float | None = 30.0,
        parallel_tools: bool = False,
        max_result_chars: int = 20_000,
        deadline_s: float | None = None,
        model_retries: int = 2,
        retry_backoff_s: float = 0.0,
        on_event: Callable[[Event], None] | None = None,
    ):
        self.model = model
        self.tools = tools
        self.policy_factories = policies or []
        self.store = store
        self.max_steps = max_steps
        self.tool_timeout_s = tool_timeout_s
        self.parallel_tools = parallel_tools
        self.max_result_chars = max_result_chars
        self.deadline_s = deadline_s
        self.model_retries = model_retries
        self.retry_backoff_s = retry_backoff_s
        self.on_event = on_event

    # --- tool execution -------------------------------------------------
    def _execute(self, name: str, args) -> tuple[bool, str, float, bool, int]:
        """Runs one tool. Returns (ok, payload, latency_ms, truncated, raw_bytes)."""
        t0 = time.monotonic()
        if self.tool_timeout_s is None:
            ok, result = self.tools.execute(name, args)
        else:
            pool = ThreadPoolExecutor(max_workers=1)
            fut = pool.submit(self.tools.execute, name, args)
            try:
                ok, result = fut.result(timeout=self.tool_timeout_s)
                pool.shutdown(wait=False)
            except FutureTimeout:
                # the worker thread cannot be killed; it is abandoned as a daemon
                pool.shutdown(wait=False)
                ok, result = False, (
                    f"TimeoutError: {name} exceeded {self.tool_timeout_s}s and was "
                    "abandoned"
                )
            except Exception as exc:  # defensive: pool failures are data too
                pool.shutdown(wait=False)
                ok, result = False, f"{type(exc).__name__}: {exc}"
        latency_ms = round((time.monotonic() - t0) * 1000, 2)
        payload, truncated, raw = _truncate(str(result), self.max_result_chars)
        return ok, payload, latency_ms, truncated, raw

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
        started = time.monotonic()
        total_usage = Usage()

        def _record(ev: Event) -> None:
            events.append(ev)
            if self.store:
                try:
                    self.store.append(run_id, ev)
                except OSError:
                    pass  # a full disk must not destroy an in-flight evaluation
            if self.on_event:
                try:
                    self.on_event(ev)
                except Exception:
                    pass

        def emit(type_: str, data: dict) -> Event:
            nonlocal seq
            ev = Event(seq=seq, type=type_, data=data)
            seq += 1
            _record(ev)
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
                _record(vev)
            return ev

        messages = list(initial_messages) if initial_messages else [
            {"role": "user", "content": task}
        ]
        start_data = {"task": task, **(meta or {})}
        if initial_messages:
            start_data["messages"] = initial_messages
        emit("run_start", start_data)

        def over_deadline() -> bool:
            return (
                self.deadline_s is not None
                and (time.monotonic() - started) > self.deadline_s
            )

        status, final_output = "max_steps", ""
        try:
            for _ in range(self.max_steps):
                if over_deadline():
                    status = "deadline"
                    break

                resp, model_error = None, None
                for attempt in range(self.model_retries + 1):
                    try:
                        resp = self.model(messages, self.tools.specs())
                        break
                    except Exception as exc:
                        model_error = f"{type(exc).__name__}: {exc}"
                        emit(
                            "model_error",
                            {"error": model_error, "attempt": attempt + 1,
                             "retries_left": self.model_retries - attempt},
                        )
                        if attempt < self.model_retries and self.retry_backoff_s:
                            time.sleep(self.retry_backoff_s * (2**attempt))
                if resp is None:
                    status, final_output = "model_error", model_error or "model failed"
                    break

                usage = getattr(resp, "usage", None) or Usage()
                total_usage = total_usage + usage
                calls = [
                    {"id": c.id, "name": c.name, "args": c.args} for c in resp.tool_calls
                ]
                emit(
                    "model_turn",
                    {
                        "text": resp.text,
                        "tool_calls": calls,
                        "usage": usage.to_dict(),
                        "model": getattr(resp, "model", None),
                    },
                )
                assistant_msg = {
                    "role": "assistant",
                    "content": resp.text,
                    "tool_calls": calls,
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

                if self.parallel_tools and len(resp.tool_calls) > 1:
                    with ThreadPoolExecutor(max_workers=len(resp.tool_calls)) as pool:
                        outcomes = list(
                            pool.map(
                                lambda c: self._execute(c.name, c.args), resp.tool_calls
                            )
                        )
                else:
                    outcomes = [self._execute(c.name, c.args) for c in resp.tool_calls]

                for call, (ok, payload, latency_ms, truncated, raw) in zip(
                    resp.tool_calls, outcomes
                ):
                    emit(
                        "tool_result",
                        {
                            "call_id": call.id,
                            "name": call.name,
                            "args": call.args,
                            "ok": ok,
                            "result": payload if ok else None,
                            "error": None if ok else payload,
                            "latency_ms": latency_ms,
                            "truncated": truncated,
                            "result_bytes": raw,
                        },
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "call_id": call.id,
                            "name": call.name,
                            "ok": ok,
                            "content": payload,
                        }
                    )
        except KeyboardInterrupt:
            status, final_output = "error", "interrupted"
        except Exception:
            status = "error"
            final_output = traceback.format_exc(limit=5)

        score = engine.finalize()
        for v in engine.late:  # end-of-run findings belong in the stream too
            _record(Event(seq=seq, type="violation", data={
                "policy": v.policy, "severity": v.severity,
                "message": v.message, "at_seq": v.at_seq, "late": True}))
            seq += 1
        score["usage"] = total_usage.to_dict()
        score["wall_ms"] = round((time.monotonic() - started) * 1000, 2)
        emit("score", score)
        emit("run_end", {"status": status, "final_output": final_output})
        return RunResult(
            run_id=run_id,
            status=status,
            final_output=final_output,
            score=score,
            events=events,
            usage=total_usage,
        )
