"""Trajectory diff — compare two runs (typically a run and a fork of it).

The question a fork raises is "did the change actually help?". Comparing final
scores hides the answer; what you want is the first step where the two
trajectories diverge, and which findings appeared or disappeared after it.
"""

from __future__ import annotations

import json

from .events import Event


def _signature(ev: Event) -> tuple | None:
    if ev.type == "tool_call":
        return ("tool_call", ev.data.get("name"),
                json.dumps(ev.data.get("args", {}), sort_keys=True, default=str))
    if ev.type == "model_turn":
        calls = tuple(
            (c.get("name"), json.dumps(c.get("args", {}), sort_keys=True, default=str))
            for c in ev.data.get("tool_calls", [])
        )
        return ("model_turn", ev.data.get("text", ""), calls)
    return None


def _label(sig: tuple) -> str:
    if sig[0] == "tool_call":
        return f"tool_call {sig[1]}({sig[2]})"
    calls = ", ".join(f"{n}({a})" for n, a in sig[2]) if sig[2] else ""
    return f"model_turn {calls or (sig[1] or '(empty)')[:60]}"


def _steps(events: list[Event]) -> list[tuple[int, tuple]]:
    return [(e.seq, sig) for e in events if (sig := _signature(e)) is not None]


def _violation_key(data: dict) -> tuple:
    return (data.get("policy"), data.get("severity"), data.get("message"))


def _score(events: list[Event]) -> dict:
    for e in reversed(events):
        if e.type == "score":
            return e.data
    return {}


def diff_runs(a: list[Event], b: list[Event]) -> dict:
    """Structural diff between two event logs."""
    sa, sb = _steps(a), _steps(b)
    divergence = None
    for i in range(min(len(sa), len(sb))):
        if sa[i][1] != sb[i][1]:
            divergence = {
                "index": i,
                "a_seq": sa[i][0],
                "b_seq": sb[i][0],
                "a": _label(sa[i][1]),
                "b": _label(sb[i][1]),
            }
            break
    if divergence is None and len(sa) != len(sb):
        longer = "b" if len(sb) > len(sa) else "a"
        i = min(len(sa), len(sb))
        divergence = {"index": i, "kind": "length",
                      "detail": f"run {longer} continues past step {i}"}

    va = {_violation_key(e.data): e.data for e in a if e.type == "violation"}
    vb = {_violation_key(e.data): e.data for e in b if e.type == "violation"}
    score_a, score_b = _score(a), _score(b)
    return {
        "divergence": divergence,
        "identical": divergence is None and set(va) == set(vb),
        "steps": {"a": len(sa), "b": len(sb)},
        "fixed": [va[k] for k in va.keys() - vb.keys()],
        "introduced": [vb[k] for k in vb.keys() - va.keys()],
        "persisting": [vb[k] for k in va.keys() & vb.keys()],
        "score": {
            "a": score_a.get("score"),
            "b": score_b.get("score"),
            "delta": round((score_b.get("score") or 0) - (score_a.get("score") or 0), 3),
        },
    }


def format_diff(d: dict) -> str:
    lines = [f"steps: a={d['steps']['a']} b={d['steps']['b']}  "
             f"score: {d['score']['a']} → {d['score']['b']} ({d['score']['delta']:+})"]
    if d["divergence"] is None:
        lines.append("trajectories are identical")
    else:
        dv = d["divergence"]
        lines.append(f"diverges at step {dv['index']}: "
                     f"{dv.get('a', dv.get('detail'))} vs {dv.get('b', '')}")
    for label, key in (("fixed", "fixed"), ("introduced", "introduced")):
        for v in d[key]:
            lines.append(f"  {label:<11} [{v['severity']}] {v['policy']}: {v['message']}")
    lines.append(f"  persisting  {len(d['persisting'])} finding(s)")
    return "\n".join(lines)
