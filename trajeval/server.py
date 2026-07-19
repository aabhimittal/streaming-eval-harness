"""FastAPI server — REST + SSE over the run store, serves the frontend.

Endpoints:
    GET  /api/runs                  run summaries
    GET  /api/runs/{id}/events      full event log
    GET  /api/runs/{id}/stream      SSE live tail (replays existing, then follows)
    GET  /api/runs/{id}/messages    reconstructed conversation (optional ?upto=seq)
    GET  /api/scenarios             available scenario names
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

from .replay import fork_run, reconstruct_messages
from .scenarios import Scenario, builtin_scenarios
from .storage import RunStore

FRONTEND = Path(__file__).resolve().parent.parent / "frontend" / "index.html"


class NewRun(BaseModel):
    scenario: str = "messy"


class ForkReq(BaseModel):
    step: int


def create_app(
    store: RunStore | None = None, scenarios: dict[str, Scenario] | None = None
) -> FastAPI:
    store = store or RunStore()
    scenarios = scenarios or builtin_scenarios()
    app = FastAPI(title="trajeval", version="0.1.0")

    def _scenario(name: str) -> Scenario:
        sc = scenarios.get(name)
        if sc is None:
            raise HTTPException(404, f"unknown scenario: {name}")
        return sc

    @app.get("/api/scenarios")
    def list_scenarios():
        return [{"name": s.name, "task": s.task} for s in scenarios.values()]

    @app.get("/api/runs")
    def list_runs():
        return store.list_runs()

    @app.get("/api/runs/{run_id}/events")
    def run_events(run_id: str):
        evs = store.events(run_id)
        if not evs:
            raise HTTPException(404, "run not found")
        return [{"seq": e.seq, "type": e.type, "data": e.data, "ts": e.ts} for e in evs]

    @app.get("/api/runs/{run_id}/messages")
    def run_messages(run_id: str, upto: int | None = None):
        evs = store.events(run_id)
        if not evs:
            raise HTTPException(404, "run not found")
        return reconstruct_messages(evs, upto_seq=upto)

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
        evs = store.events(run_id)
        if not evs:
            raise HTTPException(404, "run not found")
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
        path = store.path(run_id)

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
