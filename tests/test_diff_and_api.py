"""Trajectory diff, the fork→compare workflow, and the HTTP surface."""

import json

import pytest
from fastapi.testclient import TestClient

from trajeval.diff import diff_runs, format_diff
from trajeval.events import Event
from trajeval.model import ScriptedModel
from trajeval.replay import fork_run
from trajeval.scenarios import Scenario, builtin_scenarios
from trajeval.server import create_app
from trajeval.storage import RunStore


@pytest.fixture()
def client(tmp_path):
    return TestClient(create_app(store=RunStore(tmp_path)))


def _run(name, tmp_path):
    sc = builtin_scenarios()[name]
    store = RunStore(tmp_path)
    return sc.build_orchestrator(store).run(sc.task, meta={"scenario": name}), store


# --- diff -------------------------------------------------------------------

def test_identical_runs_diff_to_nothing(tmp_path):
    a, store = _run("clean", tmp_path)
    b, _ = _run("clean", tmp_path)
    d = diff_runs(store.events(a.run_id), store.events(b.run_id))
    assert d["identical"] is True and d["divergence"] is None
    assert d["score"]["delta"] == 0.0
    assert "identical" in format_diff(d)


def test_diff_locates_the_first_divergent_step_and_the_findings_it_fixed(tmp_path):
    messy, store = _run("messy", tmp_path)
    clean, _ = _run("clean", tmp_path)
    d = diff_runs(store.events(messy.run_id), store.events(clean.run_id))
    assert d["identical"] is False
    assert d["divergence"]["index"] >= 0
    assert d["score"]["delta"] > 0
    fixed = {v["policy"] for v in d["fixed"]}
    assert {"ordering", "loop"} <= fixed
    assert d["introduced"] == []
    assert "fixed" in format_diff(d)


def test_diff_reports_a_pure_length_difference():
    """One run is a strict prefix of the other — there is no conflicting step,
    only a continuation, and the diff must say so rather than invent one."""
    def log(n):
        evs = [Event(0, "run_start", {"task": "t"})]
        for i in range(n):
            evs.append(Event(1 + i * 2, "model_turn",
                             {"text": "", "tool_calls": [
                                 {"id": str(i), "name": "read_file",
                                  "args": {"path": f"f{i}"}}]}))
            evs.append(Event(2 + i * 2, "tool_call",
                             {"call_id": str(i), "name": "read_file",
                              "args": {"path": f"f{i}"}}))
        evs.append(Event(99, "score", {"score": 1.0}))
        return evs

    d = diff_runs(log(2), log(4))
    assert d["divergence"]["kind"] == "length"
    assert d["steps"]["b"] > d["steps"]["a"]
    assert d["identical"] is False


def test_fork_then_diff_shows_whether_the_fork_helped(tmp_path):
    """The workflow the UI exists for: fork before the bad step, re-run with a
    better policy-abiding script, and prove the finding is gone."""
    parent, store = _run("messy", tmp_path)
    # fork just after the first search, driving a well-behaved continuation
    better = Scenario("messy", parent.events[0].data["task"], lambda: ScriptedModel([
        None,  # slot for the assistant turn already in the forked history
        [("read_file", {"path": "config.yaml"})],
        [("write_file", {"path": "config.yaml", "content": "retries: 5\n"})],
        "config.yaml now reads retries: 5",
    ]))
    fork_step = next(e.seq for e in parent.events if e.type == "tool_result")
    child = fork_run(store, better.build_orchestrator(store), parent.run_id, fork_step)
    d = diff_runs(store.events(parent.run_id), store.events(child.run_id))
    assert child.score["score"] > parent.score["score"]
    assert d["score"]["delta"] > 0
    assert {"loop", "ordering"} <= {v["policy"] for v in d["fixed"]}


# --- HTTP API ---------------------------------------------------------------

def _finished_run(client, scenario="hostile"):
    run_id = client.post("/api/runs", json={"scenario": scenario}).json()["run_id"]
    for _ in range(200):
        events = client.get(f"/api/runs/{run_id}/events").json()
        if isinstance(events, list) and events and events[-1]["type"] == "run_end":
            return run_id, events
    raise AssertionError("run did not finish")


def test_scenarios_and_run_lifecycle(client):
    names = {s["name"] for s in client.get("/api/scenarios").json()}
    assert {"clean", "messy", "hostile", "fragile"} <= names
    run_id, events = _finished_run(client, "clean")
    assert client.get("/api/runs").json()[0]["run_id"] == run_id
    assert [e["type"] for e in events][:2] == ["run_start", "model_turn"]


def test_report_endpoint_groups_findings_by_severity(client):
    run_id, _ = _finished_run(client, "hostile")
    report = client.get(f"/api/runs/{run_id}/report").json()
    assert report["summary"]["status"] == "completed"
    assert report["by_severity"]["high"] >= 4
    assert report["worst"][0]["severity"] == "high"
    assert len(report["worst"]) <= 10


def test_rubric_endpoint_grades_a_stored_run(client):
    run_id, _ = _finished_run(client, "clean")
    resp = client.post(f"/api/runs/{run_id}/rubric", json={
        "checks": [{"type": "completed"},
                   {"type": "tool_succeeded", "tool": "write_file"},
                   {"type": "tool_not_called", "tool": "delete_file"}],
        "trajectory_weight": 0.5,
    })
    body = resp.json()
    assert body["outcome_score"] == 1.0 and body["combined_score"] == 1.0

    bad = client.post(f"/api/runs/{run_id}/rubric", json={"checks": [{"type": "nope"}]})
    assert bad.status_code == 400


def test_diff_endpoint(client):
    a, _ = _finished_run(client, "messy")
    b, _ = _finished_run(client, "clean")
    d = client.get(f"/api/runs/{a}/diff/{b}").json()
    assert d["score"]["delta"] > 0 and d["fixed"]


def test_fork_endpoint_links_parent_and_child(client):
    parent, events = _finished_run(client, "messy")
    step = next(e["seq"] for e in events if e["type"] == "tool_result")
    body = client.post(f"/api/runs/{parent}/fork", json={"step": step}).json()
    assert body["parent_run"] == parent and body["fork_step"] == step
    for _ in range(200):
        child = client.get(f"/api/runs/{body['run_id']}/events").json()
        if isinstance(child, list) and child and child[-1]["type"] == "run_end":
            break
    assert child[0]["data"]["parent_run"] == parent
    msgs = client.get(f"/api/runs/{body['run_id']}/messages").json()
    assert msgs[0]["role"] == "user"


def test_event_pagination_over_http(client):
    run_id, events = _finished_run(client, "clean")
    tail = client.get(f"/api/runs/{run_id}/events", params={"since": 2}).json()
    assert [e["seq"] for e in tail] == [e["seq"] for e in events if e["seq"] > 2]
    assert len(client.get(f"/api/runs/{run_id}/events",
                          params={"limit": 3}).json()) == 3


@pytest.mark.parametrize("path,code", [
    ("/api/runs/run_missing/events", 404),
    ("/api/runs/not-a-valid-id/events", 400),
    ("/api/runs/run_missing/report", 404),
])
def test_bad_run_ids_are_rejected_cleanly(client, path, code):
    assert client.get(path).status_code == code


def test_unknown_scenario_is_a_404(client):
    assert client.post("/api/runs", json={"scenario": "nope"}).status_code == 404


def test_sse_stream_replays_then_terminates(client):
    run_id, _ = _finished_run(client, "clean")
    with client.stream("GET", f"/api/runs/{run_id}/stream") as resp:
        body = "".join(chunk for chunk in resp.iter_text())
    payloads = [json.loads(line[6:]) for line in body.splitlines()
                if line.startswith("data: ") and line[6:].strip() != "{}"]
    assert payloads[0]["type"] == "run_start"
    assert payloads[-1]["type"] == "run_end"
    assert body.rstrip().endswith("data: {}")
