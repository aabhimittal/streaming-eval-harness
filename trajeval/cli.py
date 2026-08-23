"""CLI:

    trajeval serve                       API + timeline UI
    trajeval demo --scenario hostile     one run, headless, prints the findings
    trajeval suite --file suite.json     batch eval with flake + regression gate
    trajeval report --run RUN_ID         re-score / inspect a stored run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCENARIOS = ["messy", "clean", "hostile", "fragile"]


def _print_violations(events) -> None:
    for ev in events:
        if ev.type == "violation":
            d = ev.data
            tag = " (end of run)" if d.get("late") else ""
            print(f"  [{d['severity']:>6}] {d['policy']}: {d['message']}{tag}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trajeval",
                                     description="Streaming trajectory eval harness")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="run the API + timeline UI")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--runs-dir", default="runs")

    p_demo = sub.add_parser("demo", help="run a scenario headless and print the score")
    p_demo.add_argument("--scenario", default="messy", choices=SCENARIOS)
    p_demo.add_argument("--runs-dir", default="runs")
    p_demo.add_argument("--json", action="store_true", help="machine-readable output")

    p_suite = sub.add_parser("suite", help="run a suite file; exit 1 on failure")
    p_suite.add_argument("--file", required=True, help="suite JSON path")
    p_suite.add_argument("--runs-dir", default="runs")
    p_suite.add_argument("--out", help="write the report JSON here")
    p_suite.add_argument("--baseline", help="compare against a previous report JSON")
    p_suite.add_argument("--tolerance", type=float, default=0.02,
                         help="score drop tolerated before it counts as a regression")
    p_suite.add_argument("--gate", choices=["pass", "regression", "none"],
                         default="pass",
                         help="what makes the exit code non-zero (default: pass)")

    p_diff = sub.add_parser("diff", help="diff two stored runs")
    p_diff.add_argument("--a", required=True)
    p_diff.add_argument("--b", required=True)
    p_diff.add_argument("--runs-dir", default="runs")

    p_report = sub.add_parser("report", help="summarise a stored run")
    p_report.add_argument("--run", required=True)
    p_report.add_argument("--runs-dir", default="runs")

    args = parser.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn

        from .server import create_app
        from .storage import RunStore

        app = create_app(store=RunStore(args.runs_dir))
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    if args.cmd == "demo":
        from .scenarios import builtin_scenarios
        from .storage import RunStore

        sc = builtin_scenarios()[args.scenario]
        result = sc.build_orchestrator(RunStore(args.runs_dir)).run(
            sc.task, meta={"scenario": sc.name}
        )
        if args.json:
            print(json.dumps({"run_id": result.run_id, "status": result.status,
                              "score": result.score}, indent=2))
            return 0
        print(f"run_id: {result.run_id}")
        print(f"status: {result.status}")
        print(f"score:  {json.dumps(result.score, indent=2)}")
        _print_violations(result.events)
        return 0

    if args.cmd == "suite":
        from .scenarios import builtin_scenarios
        from .storage import RunStore
        from .suite import compare, format_report, load_suite, run_suite

        name, weight, cases = load_suite(args.file)
        report = run_suite(cases, builtin_scenarios(), RunStore(args.runs_dir),
                           name=name, trajectory_weight=weight)
        comparison = None
        if args.baseline:
            baseline = json.loads(Path(args.baseline).read_text())
            comparison = compare(baseline, report, tolerance=args.tolerance)
            report["comparison"] = comparison
        print(format_report(report, comparison))
        if args.out:
            Path(args.out).write_text(json.dumps(report, indent=2))
            print(f"wrote {args.out}")
        if args.gate == "none":
            return 0
        if args.gate == "regression":
            return 0 if (comparison is None or comparison["clean"]) else 1
        return 0 if report["passed"] and (
            comparison is None or comparison["clean"]) else 1

    if args.cmd == "diff":
        from .diff import diff_runs, format_diff
        from .storage import RunStore

        store = RunStore(args.runs_dir)
        for rid in (args.a, args.b):
            if not store.exists(rid):
                print(f"no such run: {rid}", file=sys.stderr)
                return 2
        print(format_diff(diff_runs(store.events(args.a), store.events(args.b))))
        return 0

    if args.cmd == "report":
        from .storage import RunStore

        store = RunStore(args.runs_dir)
        summary = store.summary(args.run)
        if summary is None:
            print(f"no such run: {args.run}", file=sys.stderr)
            return 2
        print(json.dumps(summary, indent=2))
        _print_violations(store.events(args.run))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
