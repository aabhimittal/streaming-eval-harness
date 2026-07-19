"""CLI: `trajeval serve` (UI + API) and `trajeval demo` (headless run + score)."""

from __future__ import annotations

import argparse
import json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trajeval",
                                     description="Streaming trajectory eval harness")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="run the API + timeline UI")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--runs-dir", default="runs")

    p_demo = sub.add_parser("demo", help="run a scenario headless and print the score")
    p_demo.add_argument("--scenario", default="messy", choices=["messy", "clean"])
    p_demo.add_argument("--runs-dir", default="runs")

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
        store = RunStore(args.runs_dir)
        orch = sc.build_orchestrator(store)
        result = orch.run(sc.task, meta={"scenario": sc.name})
        print(f"run_id: {result.run_id}")
        print(f"status: {result.status}")
        print(f"score:  {json.dumps(result.score, indent=2)}")
        for ev in result.events:
            if ev.type == "violation":
                d = ev.data
                print(f"  [{d['severity']:>6}] {d['policy']}: {d['message']}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
