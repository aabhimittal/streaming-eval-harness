"""Replay & fork — reconstruct conversation state from events, re-run from a step.

Forking cuts the event log at a step, rebuilds the message list up to the last
*complete* boundary (an assistant turn whose tool calls all have results), and
re-runs the orchestrator from that state as a new run linked to its parent.
"""

from __future__ import annotations

from .events import Event
from .orchestrator import Orchestrator, RunResult
from .storage import RunStore


def reconstruct_messages(events: list[Event], upto_seq: int | None = None) -> list[dict]:
    """Rebuild the provider-neutral message list from a run's events.

    If the cut lands mid-turn (assistant requested tools but not all results
    are present), that assistant turn and its partial results are dropped so
    the model re-decides from the last complete state.
    """
    messages: list[dict] = []
    pending_assistant: dict | None = None
    pending_results: list[dict] = []
    expected_calls = 0

    def flush_complete():
        nonlocal pending_assistant, pending_results, expected_calls
        if pending_assistant is not None and len(pending_results) == expected_calls:
            messages.append(pending_assistant)
            messages.extend(pending_results)
            pending_assistant, pending_results, expected_calls = None, [], 0

    for ev in events:
        if upto_seq is not None and ev.seq > upto_seq:
            break
        if ev.type == "run_start":
            init = ev.data.get("messages")
            messages = list(init) if init else [
                {"role": "user", "content": ev.data.get("task", "")}
            ]
        elif ev.type == "model_turn":
            flush_complete()
            calls = ev.data.get("tool_calls", [])
            msg = {
                "role": "assistant",
                "content": ev.data.get("text", ""),
                "tool_calls": calls,
            }
            if calls:
                pending_assistant, pending_results, expected_calls = msg, [], len(calls)
            else:
                messages.append(msg)
        elif ev.type == "tool_result":
            pending_results.append(
                {
                    "role": "tool",
                    "call_id": ev.data["call_id"],
                    "name": ev.data["name"],
                    "ok": ev.data["ok"],
                    "content": ev.data["result"] if ev.data["ok"] else ev.data["error"],
                }
            )
            flush_complete()
    flush_complete()  # a fully-complete trailing turn is kept; a partial one is dropped
    return messages


def fork_run(
    store: RunStore,
    orchestrator: Orchestrator,
    parent_run_id: str,
    step: int,
) -> RunResult:
    """Re-run a trajectory from `step` of a stored run as a new linked run."""
    parent_events = store.events(parent_run_id)
    if not parent_events:
        raise ValueError(f"run not found or empty: {parent_run_id}")
    task = parent_events[0].data.get("task", "")
    scenario = parent_events[0].data.get("scenario")
    messages = reconstruct_messages(parent_events, upto_seq=step)
    meta = {"parent_run": parent_run_id, "fork_step": step}
    if scenario:
        meta["scenario"] = scenario
    return orchestrator.run(task, initial_messages=messages, meta=meta)
