from trajeval.scenarios import builtin_scenarios
from trajeval.storage import RunStore


def run_scenario(name, tmp_path):
    sc = builtin_scenarios()[name]
    store = RunStore(tmp_path / "runs")
    orch = sc.build_orchestrator(store)
    return orch.run(sc.task, meta={"scenario": sc.name}), store


def test_clean_scenario_scores_high(tmp_path):
    result, _ = run_scenario("clean", tmp_path)
    assert result.status == "completed"
    assert result.score["violations"] == 0
    assert result.score["score"] == 1.0


def test_messy_scenario_flags_all_policies(tmp_path):
    result, _ = run_scenario("messy", tmp_path)
    assert result.status == "completed"
    flagged = set(result.score["per_policy"])
    assert {"redundant_call", "ordering", "retry_backoff", "loop"} <= flagged
    assert result.score["score"] < 0.5


def test_events_persisted_and_streamed_shape(tmp_path):
    result, store = run_scenario("messy", tmp_path)
    stored = store.events(result.run_id)
    assert [e.type for e in stored] == [e.type for e in result.events]
    assert stored[0].type == "run_start"
    assert stored[-1].type == "run_end"
    assert stored[-2].type == "score"
    # violations are interleaved (streaming), not only at the end
    types = [e.type for e in stored]
    first_violation = types.index("violation")
    assert first_violation < types.index("score")


def test_run_listing(tmp_path):
    result, store = run_scenario("clean", tmp_path)
    listing = store.list_runs()
    assert len(listing) == 1
    row = listing[0]
    assert row["run_id"] == result.run_id
    assert row["status"] == "completed"
    assert row["score"]["score"] == 1.0
    assert row["scenario"] == "clean"
