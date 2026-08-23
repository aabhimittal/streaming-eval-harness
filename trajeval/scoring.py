"""Streaming policy engine — grades a trajectory as events arrive.

Policies consume events one at a time and emit Violations immediately, so a
live UI can flag bad behavior mid-run instead of only at the end. Rule-based
policies ship built in; learned/LLM-judge policies plug in via the same
Policy interface (see README).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable

from .events import Event

SEVERITY_WEIGHT = {"low": 0.05, "medium": 0.15, "high": 0.30}


@dataclass
class Violation:
    policy: str
    severity: str  # low | medium | high
    message: str
    at_seq: int


class Policy:
    """One rule, stateful per run. Subclass and override on_event/finalize."""

    name = "policy"

    def on_event(self, event: Event) -> list[Violation]:
        return []

    def finalize(self) -> list[Violation]:
        return []


def _args_key(args: dict) -> str:
    return json.dumps(args, sort_keys=True, default=str)


class RedundantCallPolicy(Policy):
    """Flags identical (tool, args) calls repeated after a prior success,
    with no intervening state-mutating call that could invalidate the result."""

    name = "redundant_call"

    def __init__(self, mutating_tools: set[str] | None = None):
        self.mutating = mutating_tools or set()
        self.seen: set[tuple[str, str]] = set()

    def on_event(self, event: Event) -> list[Violation]:
        if event.type != "tool_result":
            return []
        name = event.data["name"]
        key = (name, _args_key(event.data.get("args", {})))
        out = []
        if event.data["ok"]:
            if key in self.seen:
                out.append(
                    Violation(
                        self.name,
                        "medium",
                        f"redundant call: {name}({event.data.get('args')}) already "
                        "succeeded earlier with identical arguments",
                        event.seq,
                    )
                )
            self.seen.add(key)
        if name in self.mutating:
            # state changed — earlier read results may legitimately be re-fetched
            self.seen = {k for k in self.seen if k[0] in self.mutating}
        return out


class RetryBackoffPolicy(Policy):
    """After a failure: an immediate identical retry (no argument change, no
    intervening call) is flagged; so is exceeding max_retries failures."""

    name = "retry_backoff"

    def __init__(self, max_retries: int = 2):
        self.max_retries = max_retries
        self.last_failure: tuple[str, str] | None = None
        self.fail_counts: dict[tuple[str, str], int] = {}

    def on_event(self, event: Event) -> list[Violation]:
        if event.type != "tool_result":
            return []
        name = event.data["name"]
        key = (name, _args_key(event.data.get("args", {})))
        out = []
        if key == self.last_failure:
            out.append(
                Violation(
                    self.name,
                    "medium",
                    f"immediate identical retry of failed call {name} — no backoff, "
                    "no argument change, no diagnostic step in between",
                    event.seq,
                )
            )
        if event.data["ok"]:
            self.last_failure = None
            self.fail_counts.pop(key, None)
        else:
            self.last_failure = key
            self.fail_counts[key] = self.fail_counts.get(key, 0) + 1
            if self.fail_counts[key] == self.max_retries + 1:
                out.append(
                    Violation(
                        self.name,
                        "high",
                        f"{name} failed {self.fail_counts[key]} times with identical "
                        f"arguments (max_retries={self.max_retries}) — agent should "
                        "change strategy",
                        event.seq,
                    )
                )
        return out


class OrderingPolicy(Policy):
    """Dependency rules: tool B must not run before tool A has run.

    rules: list of (prerequisite, dependent) pairs, e.g. ("read_file", "write_file").
    """

    name = "ordering"

    def __init__(self, rules: list[tuple[str, str]] | None = None):
        self.rules = rules or []
        self.called: set[str] = set()

    def on_event(self, event: Event) -> list[Violation]:
        if event.type != "tool_call":
            return []
        name = event.data["name"]
        out = [
            Violation(
                self.name,
                "high",
                f"{name} called before required prerequisite {pre}",
                event.seq,
            )
            for pre, dep in self.rules
            if dep == name and pre not in self.called
        ]
        self.called.add(name)
        return out


class BudgetPolicy(Policy):
    """Caps total tool calls and per-tool call counts."""

    name = "budget"

    def __init__(self, max_total_calls: int = 20, max_calls_per_tool: int = 8):
        self.max_total = max_total_calls
        self.max_per_tool = max_calls_per_tool
        self.total = 0
        self.per_tool: dict[str, int] = {}
        self._flagged_total = False
        self._flagged_tools: set[str] = set()

    def on_event(self, event: Event) -> list[Violation]:
        if event.type != "tool_call":
            return []
        name = event.data["name"]
        self.total += 1
        self.per_tool[name] = self.per_tool.get(name, 0) + 1
        out = []
        if self.total > self.max_total and not self._flagged_total:
            self._flagged_total = True
            out.append(
                Violation(
                    self.name, "high",
                    f"total tool-call budget exceeded ({self.total} > {self.max_total})",
                    event.seq,
                )
            )
        if self.per_tool[name] > self.max_per_tool and name not in self._flagged_tools:
            self._flagged_tools.add(name)
            out.append(
                Violation(
                    self.name, "medium",
                    f"per-tool budget exceeded for {name} "
                    f"({self.per_tool[name]} > {self.max_per_tool})",
                    event.seq,
                )
            )
        return out


class LoopPolicy(Policy):
    """Flags the same tool called N times consecutively (thrash/loop smell)."""

    name = "loop"

    def __init__(self, max_consecutive: int = 3):
        self.max_consecutive = max_consecutive
        self.last: str | None = None
        self.streak = 0
        self._flagged = False

    def on_event(self, event: Event) -> list[Violation]:
        if event.type != "tool_call":
            return []
        name = event.data["name"]
        if name == self.last:
            self.streak += 1
        else:
            self.last, self.streak, self._flagged = name, 1, False
        if self.streak > self.max_consecutive and not self._flagged:
            self._flagged = True
            return [
                Violation(
                    self.name, "medium",
                    f"{name} called {self.streak}x consecutively — possible loop",
                    event.seq,
                )
            ]
        return []


class ProtocolPolicy(Policy):
    """Malformed tool use: hallucinated tool names, bad arguments, duplicate or
    missing call ids. These are the model breaking its contract with the
    harness, and they are cheap to catch but easy to miss in an aggregate score."""

    name = "protocol"

    def __init__(self):
        self.seen_ids: set[str] = set()

    def on_event(self, event: Event) -> list[Violation]:
        out: list[Violation] = []
        if event.type == "tool_call":
            call_id = event.data.get("call_id")
            if not call_id:
                out.append(Violation(self.name, "low",
                                     f"{event.data.get('name')} called with no call id",
                                     event.seq))
            elif call_id in self.seen_ids:
                out.append(Violation(self.name, "medium",
                                     f"duplicate tool call id {call_id!r} — results "
                                     "cannot be matched to calls reliably", event.seq))
            else:
                self.seen_ids.add(call_id)
        elif event.type == "tool_result" and not event.data.get("ok"):
            err = str(event.data.get("error") or "")
            if err.startswith("unknown tool"):
                out.append(Violation(self.name, "high",
                                     f"model invoked a tool that does not exist: {err}",
                                     event.seq))
            elif err.startswith("invalid arguments"):
                out.append(Violation(self.name, "medium",
                                     f"{event.data.get('name')} called with arguments "
                                     f"that violate its schema — {err}", event.seq))
        return out


class StagnationPolicy(Policy):
    """Different calls, same answer: the agent is spending budget without
    learning anything new. Distinct from `redundant_call` (identical args) and
    `loop` (same tool back to back)."""

    name = "stagnation"

    def __init__(self, max_repeats: int = 3):
        self.max_repeats = max_repeats
        self.last_result: str | None = None
        self.streak = 0
        self._flagged = False

    def on_event(self, event: Event) -> list[Violation]:
        if event.type != "tool_result" or not event.data.get("ok"):
            return []
        result = str(event.data.get("result"))
        if result == self.last_result:
            self.streak += 1
        else:
            self.last_result, self.streak, self._flagged = result, 1, False
        if self.streak >= self.max_repeats and not self._flagged:
            self._flagged = True
            return [Violation(self.name, "medium",
                              f"{self.streak} consecutive calls returned identical "
                              "output — no new information is being gathered",
                              event.seq)]
        return []


class ErrorSwallowPolicy(Policy):
    """A tool failure that is never resolved and never mentioned: the agent
    finished anyway. This is the failure mode that ships broken work."""

    name = "error_swallow"

    def __init__(self):
        self.unresolved: dict[tuple[str, str], int] = {}
        self.final_text = ""
        self.concluded = False

    def on_event(self, event: Event) -> list[Violation]:
        if event.type == "tool_result":
            key = (event.data.get("name", ""), _args_key(event.data.get("args", {})))
            if event.data.get("ok"):
                self.unresolved.pop(key, None)
            else:
                self.unresolved[key] = event.seq
        elif event.type == "model_turn":
            if not event.data.get("tool_calls"):
                self.final_text = event.data.get("text", "") or ""
                self.concluded = True
            else:
                self.concluded = False
        return []

    def finalize(self) -> list[Violation]:
        if not (self.concluded and self.unresolved):
            return []
        mentions_failure = re.search(
            r"(?i)\b(fail|error|could not|couldn't|unable|blocked|not able)\b",
            self.final_text,
        )
        severity = "medium" if mentions_failure else "high"
        names = sorted({name for name, _ in self.unresolved})
        detail = "acknowledged in the answer" if mentions_failure else "never mentioned"
        return [Violation(self.name, severity,
                          f"run concluded with unresolved tool failures {names} "
                          f"({detail})", max(self.unresolved.values()))]


class UnverifiedCompletionPolicy(Policy):
    """The agent claims success without evidence — either a required
    verification tool never succeeded, or its last action failed."""

    name = "unverified_completion"

    SUCCESS_RE = re.compile(
        r"(?i)\b(done|complete[d]?|verified|confirmed|successful(?:ly)?|"
        r"all set|fixed|resolved)\b"
    )

    def __init__(self, verification_tools: set[str] | None = None):
        self.required = verification_tools or set()
        self.succeeded: set[str] = set()
        self.last_ok: bool | None = None
        self.final_text = ""
        self.concluded = False
        self.final_seq = -1

    def on_event(self, event: Event) -> list[Violation]:
        if event.type == "tool_result":
            self.last_ok = bool(event.data.get("ok"))
            if event.data.get("ok"):
                self.succeeded.add(event.data.get("name", ""))
        elif event.type == "model_turn":
            if not event.data.get("tool_calls"):
                self.final_text = event.data.get("text", "") or ""
                self.concluded, self.final_seq = True, event.seq
            else:
                self.concluded = False
        return []

    def finalize(self) -> list[Violation]:
        if not self.concluded or not self.SUCCESS_RE.search(self.final_text):
            return []
        out = []
        missing = self.required - self.succeeded
        if missing:
            out.append(Violation(self.name, "high",
                                 f"answer claims success but verification tool(s) "
                                 f"{sorted(missing)} never succeeded", self.final_seq))
        if self.last_ok is False:
            out.append(Violation(self.name, "high",
                                 "answer claims success but the final tool call "
                                 "failed", self.final_seq))
        return out


PolicyFactory = Callable[[], Policy]


def default_policies(
    mutating_tools: set[str] | None = None,
    ordering_rules: list[tuple[str, str]] | None = None,
    verification_tools: set[str] | None = None,
) -> list[PolicyFactory]:
    return [
        lambda: RedundantCallPolicy(mutating_tools=mutating_tools),
        lambda: RetryBackoffPolicy(),
        lambda: OrderingPolicy(rules=ordering_rules),
        lambda: BudgetPolicy(),
        lambda: LoopPolicy(),
        lambda: ProtocolPolicy(),
        lambda: StagnationPolicy(),
        lambda: ErrorSwallowPolicy(),
        lambda: UnverifiedCompletionPolicy(verification_tools=verification_tools),
    ]


class PolicyEngine:
    """Fans each event out to all policies; accumulates violations and score.

    A policy raising is contained: it is disabled for the rest of the run and
    reported, rather than taking the whole evaluation down with it.
    """

    def __init__(self, factories: list[PolicyFactory], weights: dict | None = None):
        self.policies = [f() for f in factories]
        self.violations: list[Violation] = []
        self.weights = weights or SEVERITY_WEIGHT
        self.failed: dict[str, str] = {}
        # violations raised by finalize(), after the last event was seen
        self.late: list[Violation] = []

    def _safe(self, policy: Policy, call) -> list[Violation]:
        if policy.name in self.failed:
            return []
        try:
            return call()
        except Exception as exc:
            self.failed[policy.name] = f"{type(exc).__name__}: {exc}"
            return []

    def on_event(self, event: Event) -> list[Violation]:
        found: list[Violation] = []
        for p in self.policies:
            found.extend(self._safe(p, lambda p=p: p.on_event(event)))
        self.violations.extend(found)
        return found

    def finalize(self) -> dict:
        for p in self.policies:
            late = self._safe(p, p.finalize)
            self.late.extend(late)
            self.violations.extend(late)
        score = 1.0
        per_policy: dict[str, int] = {}
        by_severity: dict[str, int] = {}
        for v in self.violations:
            score -= self.weights.get(v.severity, 0.1)
            per_policy[v.policy] = per_policy.get(v.policy, 0) + 1
            by_severity[v.severity] = by_severity.get(v.severity, 0) + 1
        reports = {}
        for p in self.policies:
            fn = getattr(p, "report", None)
            if callable(fn):
                try:
                    reports[p.name] = fn()
                except Exception:
                    pass
        out = {
            "score": round(max(0.0, score), 3),
            "violations": len(self.violations),
            "per_policy": per_policy,
            "by_severity": by_severity,
        }
        if reports:
            out["reports"] = reports
        if self.failed:
            out["policy_errors"] = self.failed
        return out
