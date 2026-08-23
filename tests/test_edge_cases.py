"""Industrial edge cases: the things that break a harness in production."""

import json
import threading
import time

import pytest

from trajeval.events import Event
from trajeval.model import ModelResponse, ScriptedModel, ToolCall
from trajeval.orchestrator import Orchestrator
from trajeval.scoring import Policy, PolicyEngine, default_policies
from trajeval.storage import RunStore
from trajeval.tools import Tool, ToolRegistry, validate_args


def _reg(*tools):
    return ToolRegistry(list(tools))


def _echo_tool(name="echo", **kw):
    return Tool(
        name,
        "echo",
        lambda text="": text,
        {"type": "object", "properties": {"text": {"type": "string"}}},
        **kw,
    )


# --- tool execution hazards -------------------------------------------------

def test_hanging_tool_is_abandoned_and_run_continues():
    tools = _reg(Tool("hang", "sleeps", lambda: time.sleep(5),
                      {"type": "object", "properties": {}}), _echo_tool())
    model = ScriptedModel([[("hang", {})], [("echo", {"text": "ok"})], "done"])
    orch = Orchestrator(model, tools, default_policies(), tool_timeout_s=0.1)
    t0 = time.monotonic()
    result = orch.run("t")
    assert time.monotonic() - t0 < 4  # did not wait for the tool
    first = [e for e in result.events if e.type == "tool_result"][0]
    assert first.data["ok"] is False
    assert "TimeoutError" in first.data["error"]
    assert result.status == "completed"


def test_oversized_tool_result_is_truncated_before_re_entering_context():
    tools = _reg(Tool("big", "big", lambda: "y" * 100_000,
                      {"type": "object", "properties": {}}))
    orch = Orchestrator(ScriptedModel([[("big", {})], "done"]), tools,
                        max_result_chars=1_000)
    result = orch.run("t")
    res = [e for e in result.events if e.type == "tool_result"][0]
    assert res.data["truncated"] is True
    assert res.data["result_bytes"] == 100_000
    assert len(res.data["result"]) < 1_200
    assert "truncated" in res.data["result"]


def test_tool_exceptions_and_bad_schemas_never_crash_the_run():
    tools = _reg(
        Tool("boom", "raises", lambda: 1 / 0, {"type": "object", "properties": {}}),
        # schema promises an arg the function does not accept
        Tool("mismatch", "bad contract", lambda: "hi",
             {"type": "object", "properties": {"x": {"type": "string"}}}),
    )
    model = ScriptedModel([[("boom", {})], [("mismatch", {"x": "a"})], "done"])
    result = Orchestrator(model, tools, default_policies()).run("t")
    errors = [e.data["error"] for e in result.events if e.type == "tool_result"]
    assert "ZeroDivisionError" in errors[0]
    assert "TypeError" in errors[1] and "expected" in errors[1]
    assert result.status == "completed"


def test_unicode_and_control_characters_survive_the_jsonl_round_trip(tmp_path):
    payload = "emoji \U0001f642 em-dash — accents üni tab \t nul \x00 quote \" backslash \\"
    tools = _reg(Tool("t", "t", lambda: payload, {"type": "object", "properties": {}}))
    store = RunStore(tmp_path)
    result = Orchestrator(ScriptedModel([[("t", {})], "done"]), tools,
                          store=store).run("τask 漢字")
    stored = store.events(result.run_id)
    assert stored[0].data["task"] == "τask 漢字"
    assert [e for e in stored if e.type == "tool_result"][0].data["result"] == payload


def test_non_serialisable_results_are_stringified_not_fatal(tmp_path):
    class Weird:
        def __repr__(self):
            return "<weird>"

    tools = _reg(Tool("w", "w", lambda: Weird(), {"type": "object", "properties": {}}))
    store = RunStore(tmp_path)
    result = Orchestrator(ScriptedModel([[("w", {})], "done"]), tools,
                          store=store).run("t")
    assert [e for e in result.events if e.type == "tool_result"][0].data["result"] == \
        "<weird>"
    assert store.events(result.run_id)  # log is still parseable


def test_deeply_nested_and_oversized_arguments_are_accepted():
    nested = {"text": json.dumps({"a": [{"b": {"c": ["d"] * 500}}]})}
    tools = _reg(_echo_tool())
    result = Orchestrator(ScriptedModel([[("echo", nested)], "done"]), tools).run("t")
    assert [e for e in result.events if e.type == "tool_result"][0].data["ok"]


# --- model misbehaviour -----------------------------------------------------

class FlakyModel:
    def __init__(self, fail_times):
        self.calls = 0
        self.fail_times = fail_times

    def __call__(self, messages, tools):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("529 overloaded")
        return ModelResponse(text="recovered")


def test_model_errors_are_retried_then_recorded():
    orch = Orchestrator(FlakyModel(2), _reg(_echo_tool()), model_retries=2)
    result = orch.run("t")
    assert result.status == "completed" and result.final_output == "recovered"
    assert len([e for e in result.events if e.type == "model_error"]) == 2


def test_model_that_never_recovers_fails_the_run_cleanly():
    orch = Orchestrator(FlakyModel(99), _reg(_echo_tool()), model_retries=1)
    result = orch.run("t")
    assert result.status == "model_error"
    assert "529" in result.final_output
    assert result.events[-1].type == "run_end"  # log is still well-formed


def test_duplicate_and_missing_call_ids_are_flagged():
    class DupModel:
        def __init__(self):
            self.n = 0

        def __call__(self, messages, tools):
            self.n += 1
            if self.n == 1:
                return ModelResponse(tool_calls=[
                    ToolCall(id="same", name="echo", args={"text": "a"}),
                    ToolCall(id="same", name="echo", args={"text": "b"}),
                    ToolCall(id="", name="echo", args={"text": "c"}),
                ])
            return ModelResponse(text="done")

    result = Orchestrator(DupModel(), _reg(_echo_tool()), default_policies()).run("t")
    msgs = [e.data["message"] for e in result.events
            if e.type == "violation" and e.data["policy"] == "protocol"]
    assert any("duplicate tool call id" in m for m in msgs)
    assert any("no call id" in m for m in msgs)


def test_hallucinated_tool_and_schema_violations_are_protocol_findings():
    tools = _reg(_echo_tool())
    model = ScriptedModel([
        [("ecko", {"text": "a"})],
        [("echo", {"txt": "a"})],
        [("echo", {"text": 42})],
        "done",
    ])
    result = Orchestrator(model, tools, default_policies()).run("t")
    msgs = [e.data["message"] for e in result.events
            if e.type == "violation" and e.data["policy"] == "protocol"]
    assert any("does not exist" in m for m in msgs)
    assert len(msgs) >= 3


def test_immediate_answer_with_no_tools_scores_clean():
    result = Orchestrator(ScriptedModel(["here you go"]), _reg(_echo_tool()),
                          default_policies()).run("t")
    assert result.status == "completed"
    assert result.score["violations"] == 0 and result.score["score"] == 1.0


def test_exhausted_script_and_step_cap_terminate():
    tools = _reg(_echo_tool())
    model = ScriptedModel([[("echo", {"text": "x"})]] * 50)
    result = Orchestrator(model, tools, max_steps=3).run("t")
    assert result.status == "max_steps"
    assert len([e for e in result.events if e.type == "model_turn"]) == 3


def test_wall_clock_deadline_stops_the_run():
    tools = _reg(Tool("slow", "slow", lambda: time.sleep(0.05) or "ok",
                      {"type": "object", "properties": {}}))
    model = ScriptedModel([[("slow", {})]] * 50)
    result = Orchestrator(model, tools, deadline_s=0.1, max_steps=50).run("t")
    assert result.status == "deadline"


def test_parallel_tool_calls_all_complete():
    tools = _reg(Tool("slow", "slow", lambda i="": time.sleep(0.2) or f"ok{i}",
                      {"type": "object", "properties": {"i": {"type": "string"}}}))

    class MultiModel:
        def __init__(self):
            self.n = 0

        def __call__(self, messages, tools_):
            self.n += 1
            if self.n == 1:
                return ModelResponse(tool_calls=[
                    ToolCall(id=f"c{i}", name="slow", args={"i": str(i)})
                    for i in range(4)
                ])
            return ModelResponse(text="done")

    orch = Orchestrator(MultiModel(), tools, parallel_tools=True, tool_timeout_s=5)
    t0 = time.monotonic()
    result = orch.run("t")
    elapsed = time.monotonic() - t0
    results = [e.data["result"] for e in result.events if e.type == "tool_result"]
    assert sorted(results) == ["ok0", "ok1", "ok2", "ok3"]
    assert elapsed < 0.7  # ran concurrently, not 4 x 0.2s serially


# --- policy engine robustness ----------------------------------------------

def test_a_policy_that_raises_is_contained_and_reported():
    class Bomb(Policy):
        name = "bomb"

        def on_event(self, event):
            raise RuntimeError("policy bug")

    engine = PolicyEngine([Bomb, *default_policies()])
    engine.on_event(Event(0, "run_start", {"task": "t"}))
    score = engine.finalize()
    assert score["policy_errors"]["bomb"].startswith("RuntimeError")
    assert score["score"] == 1.0  # the rest of the evaluation still works


def test_scores_never_go_negative():
    from trajeval.scoring import Violation

    engine = PolicyEngine([])
    engine.violations = [Violation("p", "high", "m", 0) for _ in range(50)]
    assert engine.finalize()["score"] == 0.0


# --- storage ----------------------------------------------------------------

def test_torn_final_line_is_skipped_not_fatal(tmp_path):
    store = RunStore(tmp_path)
    store.append("run_a", Event(0, "run_start", {"task": "t"}))
    store.append("run_a", Event(1, "model_turn", {"text": "x"}))
    with open(store.path("run_a"), "a") as f:
        f.write('{"seq": 2, "type": "tool_ca')  # killed mid-write
    assert [e.seq for e in store.events("run_a")] == [0, 1]
    assert store.summary("run_a")["corrupt_lines"] == 1


@pytest.mark.parametrize(
    "bad", ["../etc/passwd", "run_x/../y", "", "nope", "run_" + "z" * 100]
)
def test_malicious_run_ids_are_rejected(tmp_path, bad):
    store = RunStore(tmp_path)
    with pytest.raises(ValueError):
        store.path(bad)
    assert store.exists(bad) is False


def test_secrets_are_redacted_on_disk_but_visible_to_policies(tmp_path):
    key = "sk-ant-api03-SUPERSECRETVALUE99"
    tools = _reg(Tool("env", "env", lambda: f"KEY={key}",
                      {"type": "object", "properties": {}}))
    store = RunStore(tmp_path)
    result = Orchestrator(ScriptedModel([[("env", {})], "done"]), tools,
                          store=store).run("t")
    on_disk = store.path(result.run_id).read_text()
    assert key not in on_disk and "redacted:" in on_disk
    # in-memory events keep the raw value so taint tracking still works
    assert any(key in str(e.data) for e in result.events)


def test_pathological_event_is_capped_on_disk(tmp_path):
    store = RunStore(tmp_path, max_event_bytes=2_000)
    store.append("run_b", Event(0, "tool_result", {"result": "z" * 500_000}))
    line = store.path("run_b").read_text()
    assert len(line) < 3_000
    assert store.events("run_b")[0].data["_oversized"] is True


def test_concurrent_runs_do_not_corrupt_each_others_logs(tmp_path):
    store = RunStore(tmp_path)
    tools = _reg(_echo_tool())

    def go(i):
        Orchestrator(ScriptedModel([[("echo", {"text": str(i)})], "done"]),
                     tools, store=store).run(f"task {i}", run_id=f"run_c{i}")

    threads = [threading.Thread(target=go, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(store.list_runs()) == 8
    for i in range(8):
        evs = store.events(f"run_c{i}")
        assert evs[0].data["task"] == f"task {i}"
        assert evs[-1].type == "run_end"


def test_list_runs_skips_unreadable_files(tmp_path):
    store = RunStore(tmp_path)
    store.append("run_ok", Event(0, "run_start", {"task": "t"}))
    (tmp_path / "run_empty.jsonl").write_text("")
    (tmp_path / "run_junk.jsonl").write_text("not json at all\n")
    (tmp_path / "unrelated.txt").write_text("ignore me")
    assert [r["run_id"] for r in store.list_runs()] == ["run_ok"]


def test_event_pagination(tmp_path):
    store = RunStore(tmp_path)
    for i in range(10):
        store.append("run_p", Event(i, "model_turn", {"text": str(i)}))
    assert [e.seq for e in store.events("run_p", since_seq=6)] == [7, 8, 9]
    assert [e.seq for e in store.events("run_p", limit=2)] == [0, 1]


# --- schema validation ------------------------------------------------------

@pytest.mark.parametrize(
    "args,expect_error",
    [
        ({"n": 1}, False),
        ({"n": True}, True),        # bool is not an integer here
        ({"n": 1.5}, True),
        ({}, True),                 # required
        ({"n": 1, "extra": 2}, True),
    ],
)
def test_validate_args_edge_cases(args, expect_error):
    schema = {"type": "object", "properties": {"n": {"type": "integer"}},
              "required": ["n"]}
    assert bool(validate_args(schema, args)) is expect_error


def test_enum_constraint_is_enforced():
    schema = {"type": "object",
              "properties": {"mode": {"type": "string", "enum": ["a", "b"]}}}
    assert validate_args(schema, {"mode": "c"})
    assert not validate_args(schema, {"mode": "a"})
