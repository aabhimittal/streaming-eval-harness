"""FastAPI server — REST + SSE over the run store, serves the frontend.

Endpoints:
    GET  /api/runs                  run summaries
    GET  /api/runs/{id}/events      full event log
    GET  /api/runs/{id}/stream      SSE live tail (replays existing, then follows)
    GET  /api/runs/{id}/messages    reconstructed conversation (optional ?upto=seq)
    GET  /api/scenarios             available scenario names
    GET  /api/runs/{id}/report      findings grouped by policy/severity + reports
    GET  /api/runs/{id}/diff/{other} structural diff between two runs
    POST /api/runs/{id}/rubric      grade a stored run against declarative checks
    POST /api/runs {scenario}       start a new run (background thread)
    POST /api/runs/{id}/fork {step} fork at step and re-run
"""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from .assertions import Rubric, result_from_events
from .diff import diff_runs
from .replay import reconstruct_messages
from .suite import build_check
from .scenarios import Scenario, builtin_scenarios
from .storage import RunStore

FRONTEND = Path(__file__).resolve().parent.parent / "frontend" / "index.html"


class NewRun(BaseModel):
    scenario: str = "messy"


class ForkReq(BaseModel):
    step: int


class RubricReq(BaseModel):
    checks: list[dict] = []
    trajectory_weight: float = 0.5


def create_app(
    store: RunStore | None = None, scenarios: dict[str, Scenario] | None = None
) -> FastAPI:
    store = store or RunStore()
    scenarios = scenarios or builtin_scenarios()
    app = FastAPI(title="trajeval", version="0.2.0")

    def _scenario(name: str) -> Scenario:
        sc = scenarios.get(name)
        if sc is None:
            raise HTTPException(404, f"unknown scenario: {name}")
        return sc

    @app.get("/api/scenarios")
    def list_scenarios():
        return [{"name": s.name, "task": s.task} for s in scenarios.values()]

    @app.get("/api/runs")
    def list_runs(limit: int | None = None):
        return store.list_runs(limit=limit)

    def _events(run_id: str, **kw):
        try:
            evs = store.events(run_id, **kw)
        except ValueError as exc:  # malformed run id
            raise HTTPException(400, str(exc)) from exc
        if not evs:
            raise HTTPException(404, "run not found")
        return evs

    @app.get("/api/runs/{run_id}/events")
    def run_events(run_id: str, since: int | None = None, limit: int | None = None):
        evs = _events(run_id, since_seq=since, limit=limit)
        return [{"seq": e.seq, "type": e.type, "data": e.data, "ts": e.ts} for e in evs]

    @app.get("/api/runs/{run_id}/messages")
    def run_messages(run_id: str, upto: int | None = None):
        return reconstruct_messages(_events(run_id), upto_seq=upto)

    @app.get("/api/runs/{run_id}/report")
    def run_report(run_id: str):
        evs = _events(run_id)
        findings = [e.data for e in evs if e.type == "violation"]
        by_severity: dict[str, list] = {}
        for f in findings:
            by_severity.setdefault(f.get("severity", "low"), []).append(f)
        return {
            "summary": store.summary(run_id),
            "findings": findings,
            "by_severity": {k: len(v) for k, v in by_severity.items()},
            "worst": sorted(
                findings,
                key=lambda f: {"high": 0, "medium": 1, "low": 2}.get(f.get("severity"), 3),
            )[:10],
        }

    @app.get("/api/runs/{run_id}/diff/{other_id}")
    def run_diff(run_id: str, other_id: str):
        return diff_runs(_events(run_id), _events(other_id))

    @app.post("/api/runs/{run_id}/rubric")
    def run_rubric(run_id: str, req: RubricReq):
        evs = _events(run_id)
        try:
            checks = [build_check(c) for c in req.checks]
        except (ValueError, TypeError) as exc:
            raise HTTPException(400, str(exc)) from exc
        rubric = Rubric(checks, req.trajectory_weight)
        return rubric.evaluate(result_from_events(evs, run_id))

    @app.post("/api/runs")
    def start_run(req: NewRun):
        sc = _scenario(req.scenario)
        run_id = store.new_run_id()
        orch = sc.build_orchestrator(store)
        threading.Thread(
            target=orch.run,
            args=(sc.task,),
            kwargs={"run_id": run_id, "meta": {"scenario": sc.name}},
            daemon=True,
        ).start()
        return {"run_id": run_id}

    @app.post("/api/runs/{run_id}/fork")
    def fork(run_id: str, req: ForkReq):
        evs = _events(run_id)
        scenario_name = evs[0].data.get("scenario")
        if not scenario_name:
            raise HTTPException(400, "run has no scenario metadata; cannot re-run")
        sc = _scenario(scenario_name)
        orch = sc.build_orchestrator(store)
        # run synchronously in a thread but return the new id immediately
        new_id = store.new_run_id()

        def _do_fork():
            parent_events = store.events(run_id)
            messages = reconstruct_messages(parent_events, upto_seq=req.step)
            orch.run(
                sc.task,
                run_id=new_id,
                initial_messages=messages,
                meta={
                    "scenario": sc.name,
                    "parent_run": run_id,
                    "fork_step": req.step,
                },
            )

        threading.Thread(target=_do_fork, daemon=True).start()
        return {"run_id": new_id, "parent_run": run_id, "fork_step": req.step}

    @app.get("/api/runs/{run_id}/stream")
    async def stream(run_id: str):
        try:
            path = store.path(run_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

        async def gen():
            pos = 0
            done = False
            idle = 0
            while not done and idle < 600:  # ~60s of silence => give up
                if path.exists():
                    with open(path) as f:
                        f.seek(pos)
                        chunk = f.read()
                        pos = f.tell()
                    if chunk:
                        idle = 0
                        for line in chunk.splitlines():
                            if not line.strip():
                                continue
                            yield f"data: {line}\n\n"
                            try:
                                if json.loads(line)["type"] == "run_end":
                                    done = True
                            except json.JSONDecodeError:
                                pass
                        continue
                idle += 1
                await asyncio.sleep(0.1)
            yield "event: done\ndata: {}\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.get("/")
    def index():
        return FileResponse(FRONTEND)

    return app
