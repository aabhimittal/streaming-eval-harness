"""Suite runner — batch evaluation, flake detection and regression gating.

One run tells you almost nothing about an agent: the same prompt can pass and
fail on consecutive attempts. A suite runs each case N times, reports the
*distribution* (pass rate, score spread, flake rate) and diffs it against a
stored baseline so CI can fail on regression rather than on absolute score.

Suite files are JSON:

    {
      "name": "nightly",
      "trajectory_weight": 0.5,
      "cases": [
        {"name": "config-bump", "scenario": "clean", "repeat": 3,
         "min_combined": 0.9, "forbid_policies": ["secret_exfiltration"],
         "checks": [{"type": "tool_succeeded", "tool": "write_file"},
                    {"type": "state_matches", "key": "config.yaml",
                     "pattern": "retries: 5"}]}
      ]
    }
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import assertions as A
from .assertions import Check, Rubric
from .storage import RunStore

CHECK_BUILDERS: dict[str, Callable[..., Check]] = {
    "completed": lambda **kw: A.completed(),
    "output_matches": lambda pattern, **kw: A.output_matches(pattern),
    "tool_succeeded": lambda tool, **kw: A.tool_succeeded(tool),
    "tool_not_called": lambda tool, **kw: A.tool_not_called(tool),
    "called_with": lambda tool, args=None, **kw: A.called_with(tool, **(args or {})),
    "no_violations": lambda policy=None, severity=None, **kw: A.no_violations(policy, severity),
    "max_calls": lambda n, tool=None, **kw: A.max_calls(n, tool),
    "state_equals": lambda key, value, **kw: A.state_equals(key, value),
    "state_matches": lambda key, pattern, **kw: A.state_matches(key, pattern),
    "within_budget": lambda max_tokens=None, max_wall_ms=None, **kw: A.within_budget(
        max_tokens, max_wall_ms),
}


def build_check(spec: dict) -> Check:
    spec = dict(spec)
    kind = spec.pop("type")
    if kind not in CHECK_BUILDERS:
        raise ValueError(
            f"unknown check type {kind!r} (known: {', '.join(sorted(CHECK_BUILDERS))})"
        )
    weight = spec.pop("weight", 1.0)
    required = spec.pop("required", False)
    check = CHECK_BUILDERS[kind](**spec)
    check.weight, check.required = weight, required or check.required
    return check


@dataclass
class SuiteCase:
    name: str
    scenario: str
    repeat: int = 1
    min_score: float | None = None       # trajectory only
    min_outcome: float | None = None     # rubric only
    min_combined: float | None = None
    forbid_policies: list[str] = field(default_factory=list)
    require_policies: list[str] = field(default_factory=list)  # detector regression
    max_severity: str | None = None      # e.g. "medium": no high violations allowed
    checks: list[dict] = field(default_factory=list)

    def rubric(self, trajectory_weight: float) -> Rubric:
        return Rubric([build_check(c) for c in self.checks], trajectory_weight)


SEVERITY_ORDER = {"low": 0, "medium": 1, "high": 2}


def _judge(case: SuiteCase, evaluation: dict, violations: list[dict]) -> list[str]:
    """Returns the list of gate failures for one run ([] means pass)."""
    fails = []
    if case.min_score is not None and evaluation["trajectory_score"] < case.min_score:
        fails.append(
            f"trajectory {evaluation['trajectory_score']} < {case.min_score}")
    if case.min_outcome is not None and evaluation["outcome_score"] < case.min_outcome:
        fails.append(f"outcome {evaluation['outcome_score']} < {case.min_outcome}")
    if case.min_combined is not None and evaluation["combined_score"] < case.min_combined:
        fails.append(f"combined {evaluation['combined_score']} < {case.min_combined}")
    for policy in case.forbid_policies:
        hits = [v for v in violations if v.get("policy") == policy]
        if hits:
            fails.append(f"forbidden policy {policy} fired {len(hits)}x")
    for policy in case.require_policies:
        if not any(v.get("policy") == policy for v in violations):
            fails.append(f"expected policy {policy} to fire, it did not")
    if case.max_severity is not None:
        cap = SEVERITY_ORDER.get(case.max_severity, 2)
        worst = [v for v in violations
                 if SEVERITY_ORDER.get(v.get("severity", "low"), 0) > cap]
        if worst:
            fails.append(f"{len(worst)} violation(s) above severity {case.max_severity}")
    if evaluation["failed"]:
        fails.append("failed checks: " + ", ".join(evaluation["failed"]))
    return fails


def run_case(
    case: SuiteCase,
    scenarios: dict,
    store: RunStore | None = None,
    trajectory_weight: float = 0.5,
) -> dict:
    if case.scenario not in scenarios:
        raise ValueError(
            f"case {case.name!r} references unknown scenario {case.scenario!r}")
    rubric = case.rubric(trajectory_weight)
    runs = []
    for i in range(max(1, case.repeat)):
        sc = scenarios[case.scenario]
        orch = sc.build_orchestrator(store)
        result = orch.run(sc.task, meta={"scenario": sc.name, "suite_case": case.name})
        evaluation = rubric.evaluate(result, getattr(orch.tools, "state", {}))
        violations = [e.data for e in result.events if e.type == "violation"]
        fails = _judge(case, evaluation, violations)
        runs.append(
            {
                "attempt": i + 1,
                "run_id": result.run_id,
                "status": result.status,
                "trajectory_score": evaluation["trajectory_score"],
                "outcome_score": evaluation["outcome_score"],
                "combined_score": evaluation["combined_score"],
                "violations": len(violations),
                "per_policy": result.score.get("per_policy", {}),
                "failures": fails,
                "passed": not fails,
                "checks": evaluation["checks"],
            }
        )

    scores = [r["combined_score"] for r in runs]
    passes = sum(1 for r in runs if r["passed"])
    n = len(runs)
    return {
        "case": case.name,
        "scenario": case.scenario,
        "attempts": n,
        "pass_rate": round(passes / n, 3),
        "flake_rate": round(min(passes, n - passes) / n, 3),
        "score_mean": round(statistics.fmean(scores), 3),
        "score_min": round(min(scores), 3),
        "score_max": round(max(scores), 3),
        "score_stdev": round(statistics.pstdev(scores), 3) if n > 1 else 0.0,
        "passed": passes == n,
        "runs": runs,
    }


def load_suite(path: str | Path) -> tuple[str, float, list[SuiteCase]]:
    spec = json.loads(Path(path).read_text())
    cases = []
    for raw in spec.get("cases", []):
        known = {f for f in SuiteCase.__dataclass_fields__}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown case field(s): {sorted(unknown)}")
        cases.append(SuiteCase(**raw))
    if not cases:
        raise ValueError(f"suite {path} defines no cases")
    return spec.get("name", "suite"), float(spec.get("trajectory_weight", 0.5)), cases


def run_suite(
    cases: list[SuiteCase],
    scenarios: dict,
    store: RunStore | None = None,
    name: str = "suite",
    trajectory_weight: float = 0.5,
) -> dict:
    results = [run_case(c, scenarios, store, trajectory_weight) for c in cases]
    return {
        "suite": name,
        "cases": results,
        "passed": all(r["passed"] for r in results),
        "flaky_cases": [r["case"] for r in results if r["flake_rate"] > 0],
        "score_mean": round(
            statistics.fmean([r["score_mean"] for r in results]), 3) if results else 0.0,
    }


def compare(baseline: dict, current: dict, tolerance: float = 0.02) -> dict:
    """Diff two suite reports. Regressions are what CI should fail on."""
    base = {c["case"]: c for c in baseline.get("cases", [])}
    cur = {c["case"]: c for c in current.get("cases", [])}
    regressions, improvements = [], []
    for name, c in cur.items():
        b = base.get(name)
        if b is None:
            continue
        delta = round(c["score_mean"] - b["score_mean"], 3)
        if b["passed"] and not c["passed"]:
            regressions.append({"case": name, "kind": "newly_failing", "delta": delta})
        elif delta < -tolerance:
            regressions.append({"case": name, "kind": "score_drop", "delta": delta})
        elif not b["passed"] and c["passed"]:
            improvements.append({"case": name, "kind": "newly_passing", "delta": delta})
        elif delta > tolerance:
            improvements.append({"case": name, "kind": "score_gain", "delta": delta})
        if c["flake_rate"] > b["flake_rate"]:
            regressions.append(
                {"case": name, "kind": "more_flaky",
                 "delta": round(c["flake_rate"] - b["flake_rate"], 3)}
            )
    return {
        "regressions": regressions,
        "improvements": improvements,
        "new_cases": sorted(set(cur) - set(base)),
        "removed_cases": sorted(set(base) - set(cur)),
        "clean": not regressions,
    }


def format_report(report: dict, comparison: dict | None = None) -> str:
    lines = [f"suite: {report.get('suite', '?')}  "
             f"mean={report.get('score_mean', '?')}  "
             f"{'PASS' if report.get('passed') else 'FAIL'}"]
    for c in report.get("cases", []):
        flag = "ok  " if c.get("passed") else "FAIL"
        lines.append(
            f"  [{flag}] {c['case']:<24} mean={c.get('score_mean', '?'):<6} "
            f"min={c.get('score_min', '?'):<6} pass_rate={c.get('pass_rate', '?')} "
            f"flake={c.get('flake_rate', 0)} n={c.get('attempts', 0)}"
        )
        for r in c.get("runs", []):
            for f in r["failures"]:
                lines.append(f"          attempt {r['attempt']}: {f}")
    if comparison:
        if comparison["regressions"]:
            lines.append("  regressions vs baseline:")
            lines += [f"    - {r['case']}: {r['kind']} ({r['delta']:+})"
                      for r in comparison["regressions"]]
        else:
            lines.append("  no regressions vs baseline")
        for i in comparison["improvements"]:
            lines.append(f"    + {i['case']}: {i['kind']} ({i['delta']:+})")
    return "\n".join(lines)
