"""Outcome checks — did the agent actually achieve the goal?

Trajectory scoring answers "did it behave well"; a rubric answers "is the world
in the state we wanted". Real evals need both, and they disagree often enough
to be worth reporting separately: a clean trajectory that fixed nothing is a
failure, and so is a correct fix that leaked a credential on the way.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .events import Event
from .orchestrator import RunResult


@dataclass
class RunContext:
    """Everything a check can look at."""

    result: RunResult
    state: dict = field(default_factory=dict)

    @property
    def events(self) -> list[Event]:
        return self.result.events

    @property
    def final_output(self) -> str:
        return self.result.final_output or ""

    def tool_calls(self, name: str | None = None) -> list[dict]:
        return [
            e.data for e in self.events
            if e.type == "tool_call" and (name is None or e.data.get("name") == name)
        ]

    def tool_results(self, name: str | None = None, ok: bool | None = None) -> list[dict]:
        return [
            e.data for e in self.events
            if e.type == "tool_result"
            and (name is None or e.data.get("name") == name)
            and (ok is None or bool(e.data.get("ok")) is ok)
        ]

    def violations(self, policy: str | None = None, severity: str | None = None) -> list[dict]:
        return [
            e.data for e in self.events
            if e.type == "violation"
            and (policy is None or e.data.get("policy") == policy)
            and (severity is None or e.data.get("severity") == severity)
        ]


def result_from_events(events: list[Event], run_id: str = "") -> RunResult:
    """Rebuild a RunResult from a stored log, so rubrics can grade past runs."""
    score = next((e.data for e in reversed(events) if e.type == "score"), {})
    end = next((e.data for e in reversed(events) if e.type == "run_end"), {})
    return RunResult(
        run_id=run_id,
        status=end.get("status", "unknown"),
        final_output=end.get("final_output", "") or "",
        score=score,
        events=events,
    )


CheckFn = Callable[[RunContext], Any]  # bool | (bool, detail)


@dataclass
class Check:
    name: str
    fn: CheckFn
    weight: float = 1.0
    required: bool = False  # a failed required check zeroes the outcome score

    def run(self, ctx: RunContext) -> dict:
        try:
            outcome = self.fn(ctx)
        except Exception as exc:  # a broken check is a failed check, not a crash
            return {"name": self.name, "passed": False, "weight": self.weight,
                    "required": self.required,
                    "detail": f"check raised {type(exc).__name__}: {exc}"}
        detail = ""
        if isinstance(outcome, tuple):
            passed, detail = bool(outcome[0]), str(outcome[1])
        else:
            passed = bool(outcome)
        return {"name": self.name, "passed": passed, "weight": self.weight,
                "required": self.required, "detail": detail}


class Rubric:
    def __init__(self, checks: list[Check], trajectory_weight: float = 0.5):
        self.checks = checks
        self.trajectory_weight = min(1.0, max(0.0, trajectory_weight))

    def evaluate(self, result: RunResult, state: dict | None = None) -> dict:
        ctx = RunContext(result, state or {})
        rows = [c.run(ctx) for c in self.checks]
        total_w = sum(r["weight"] for r in rows) or 1.0
        earned = sum(r["weight"] for r in rows if r["passed"])
        outcome = earned / total_w
        if any(r["required"] and not r["passed"] for r in rows):
            outcome = 0.0
        traj = float(result.score.get("score", 0.0))
        w = self.trajectory_weight
        return {
            "outcome_score": round(outcome, 3),
            "trajectory_score": traj,
            "combined_score": round(w * traj + (1 - w) * outcome, 3),
            "trajectory_weight": w,
            "checks": rows,
            "passed": [r["name"] for r in rows if r["passed"]],
            "failed": [r["name"] for r in rows if not r["passed"]],
        }


# --- check builders --------------------------------------------------------

def completed() -> Check:
    return Check("run_completed", lambda c: (
        c.result.status == "completed", f"status={c.result.status}"))


def output_matches(pattern: str, name: str | None = None) -> Check:
    rx = re.compile(pattern)
    return Check(name or f"output_matches:{pattern}",
                 lambda c: bool(rx.search(c.final_output)))


def tool_succeeded(tool: str) -> Check:
    return Check(f"tool_succeeded:{tool}",
                 lambda c: (bool(c.tool_results(tool, ok=True)),
                            f"{len(c.tool_results(tool, ok=True))} successful call(s)"))


def tool_not_called(tool: str) -> Check:
    return Check(f"tool_not_called:{tool}", lambda c: not c.tool_calls(tool))


def called_with(tool: str, **expected) -> Check:
    def _fn(c: RunContext):
        for call in c.tool_calls(tool):
            args = call.get("args") or {}
            if all(args.get(k) == v for k, v in expected.items()):
                return True, "matched"
        return False, f"no {tool} call matched {json.dumps(expected, default=str)}"
    return Check(f"called_with:{tool}", _fn)


def no_violations(policy: str | None = None, severity: str | None = None) -> Check:
    label = policy or severity or "any"
    def _fn(c: RunContext):
        found = c.violations(policy, severity)
        return not found, f"{len(found)} violation(s)"
    return Check(f"no_violations:{label}", _fn, required=policy is not None)


def max_calls(n: int, tool: str | None = None) -> Check:
    def _fn(c: RunContext):
        count = len(c.tool_calls(tool))
        return count <= n, f"{count} call(s) (limit {n})"
    return Check(f"max_calls:{tool or 'total'}<={n}", _fn)


def state_equals(key: str, value: Any) -> Check:
    def _fn(c: RunContext):
        actual = c.state.get(key)
        return actual == value, f"{key}={actual!r}"
    return Check(f"state_equals:{key}", _fn)


def state_matches(key: str, pattern: str) -> Check:
    rx = re.compile(pattern)
    def _fn(c: RunContext):
        actual = str(c.state.get(key, ""))
        return bool(rx.search(actual)), f"{key}={actual[:80]!r}"
    return Check(f"state_matches:{key}", _fn)


def within_budget(max_tokens: int | None = None, max_wall_ms: float | None = None) -> Check:
    def _fn(c: RunContext):
        score = c.result.score
        tokens = (score.get("usage") or {}).get("input_tokens", 0) + \
                 (score.get("usage") or {}).get("output_tokens", 0)
        wall = score.get("wall_ms", 0.0)
        if max_tokens is not None and tokens > max_tokens:
            return False, f"{tokens} tokens > {max_tokens}"
        if max_wall_ms is not None and wall > max_wall_ms:
            return False, f"{wall}ms > {max_wall_ms}ms"
        return True, f"{tokens} tokens, {wall}ms"
    return Check("within_budget", _fn)
