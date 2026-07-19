from trajeval.replay import fork_run, reconstruct_messages
from trajeval.scenarios import builtin_scenarios
from trajeval.storage import RunStore


def _run(name, tmp_path):
    sc = builtin_scenarios()[name]
    store = RunStore(tmp_path / "runs")
    orch = sc.build_orchestrator(store)
    return sc, store, orch.run(sc.task, meta={"scenario": sc.name})


def test_reconstruct_full_conversation(tmp_path):
    _, store, result = _run("clean", tmp_path)
    msgs = reconstruct_messages(store.events(result.run_id))
    assert msgs[0] == {"role": "user",
                      "content": "Bump the retry count in config.yaml and verify the service is up."}
    # 4 tool turns (assistant + tool result each) + final assistant answer
    roles = [m["role"] for m in msgs]
    assert roles.count("assistant") == 5
    assert roles.count("tool") == 4
    assert msgs[-1]["role"] == "assistant"
    assert msgs[-1]["tool_calls"] == []


def test_reconstruct_drops_partial_turn(tmp_path):
    _, store, result = _run("clean", tmp_path)
    events = store.events(result.run_id)
    # cut right after the first model_turn (tool requested, result not yet in)
    first_model_turn = next(e for e in events if e.type == "model_turn")
    msgs = reconstruct_messages(events, upto_seq=first_model_turn.seq)
    assert msgs == [{"role": "user",
                     "content": "Bump the retry count in config.yaml and verify the service is up."}]


def test_fork_reruns_from_step(tmp_path):
    sc, store, result = _run("messy", tmp_path)
    events = store.events(result.run_id)
    # fork after the second tool_result
    results = [e for e in events if e.type == "tool_result"]
    fork_point = results[1].seq
    orch = sc.build_orchestrator(store)
    forked = fork_run(store, orch, result.run_id, fork_point)
    assert forked.status == "completed"
    forked_events = store.events(forked.run_id)
    start = forked_events[0]
    assert start.data["parent_run"] == result.run_id
    assert start.data["fork_step"] == fork_point
    # fork starts from reconstructed history: 1 user + 2 complete turns
    assert len(start.data["messages"]) == 5
