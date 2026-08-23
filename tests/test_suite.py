"""Rubrics, suite gating, flake detection and regression comparison."""

import json

import pytest

from trajeval import assertions as A
from trajeval.assertions import Check, Rubric, result_from_events
from trajeval.model import ModelResponse, ScriptedModel
from trajeval.orchestrator import Orchestrator
from trajeval.scenarios import Scenario, builtin_scenarios, make_tools
from trajeval.scoring import default_policies
from trajeval.storage import RunStore
from trajeval.suite import (
    SuiteCase,
    build_check,
    compare,
    format_report,
    load_suite,
    run_case,
    run_suite,
)


def clean_result():
    sc = builtin_scenarios()["clean"]
    orch = sc.build_orchestrator()
    return orch.run(sc.task), orch.tools.state


# --- rubrics ----------------------------------------------------------------

def test_rubric_grades_outcome_and_combines_with_trajectory():
    result, state = clean_result()
    rubric = Rubric(
        [
            A.completed(),
            A.tool_succeeded("write_file"),
            A.state_matches("config.yaml", "retries: 5"),
            A.output_matches("(?i)health"),
        ],
        trajectory_weight=0.5,
    )
    ev = rubric.evaluate(result, state)
    assert ev["outcome_score"] == 1.0
    assert ev["trajectory_score"] == 1.0
    assert ev["combined_score"] == 1.0
    assert ev["failed"] == []


def test_a_clean_trajectory_that_achieved_nothing_still_fails_the_rubric():
    result, state = clean_result()
    ev = Rubric([A.state_matches("config.yaml", "retries: 99")]).evaluate(result, state)
    assert ev["trajectory_score"] == 1.0 and ev["outcome_score"] == 0.0
    assert ev["combined_score"] == 0.5


def test_required_check_zeroes_the_outcome_score():
    result, state = clean_result()
    checks = [A.tool_succeeded("write_file"), A.tool_succeeded("never_called")]
    checks[1].required = True
    ev = Rubric(checks).evaluate(result, state)
    assert ev["outcome_score"] == 0.0


def test_a_check_that_raises_counts_as_failed_not_as_a_crash():
    result, state = clean_result()
    boom = Check("boom", lambda ctx: 1 / 0)
    ev = Rubric([boom]).evaluate(result, state)
    assert ev["failed"] == ["boom"]
    assert "ZeroDivisionError" in ev["checks"][0]["detail"]


def test_weighted_checks_partial_credit():
    result, state = clean_result()
    ev = Rubric(
        [Check("a", lambda c: True, weight=3), Check("b", lambda c: False, weight=1)],
        trajectory_weight=0.0,
    ).evaluate(result, state)
    assert ev["outcome_score"] == 0.75 and ev["combined_score"] == 0.75


def test_context_helpers_and_stored_run_grading(tmp_path):
    store = RunStore(tmp_path)
    sc = builtin_scenarios()["clean"]
    live = sc.build_orchestrator(store).run(sc.task, meta={"scenario": "clean"})
    rebuilt = result_from_events(store.events(live.run_id), live.run_id)
    assert rebuilt.status == "completed"
    ev = Rubric([A.completed(), A.max_calls(10)]).evaluate(rebuilt)
    assert ev["outcome_score"] == 1.0
    ctx = A.RunContext(rebuilt)
    assert ctx.tool_calls("write_file") and not ctx.tool_results("write_file", ok=False)
    assert ctx.violations() == []


def test_within_budget_check_reads_the_score_block():
    result, state = clean_result()
    assert Rubric([A.within_budget(max_wall_ms=60_000)]).evaluate(
        result, state)["outcome_score"] == 1.0
    assert Rubric([A.within_budget(max_wall_ms=0.0)]).evaluate(
        result, state)["outcome_score"] == 0.0


def test_declarative_check_builders_cover_every_type():
    for spec in [
        {"type": "completed"},
        {"type": "output_matches", "pattern": "x"},
        {"type": "tool_succeeded", "tool": "t"},
        {"type": "tool_not_called", "tool": "t"},
        {"type": "called_with", "tool": "t", "args": {"a": 1}},
        {"type": "no_violations", "policy": "loop"},
        {"type": "max_calls", "n": 3},
        {"type": "state_equals", "key": "k", "value": 1},
        {"type": "state_matches", "key": "k", "pattern": "v"},
        {"type": "within_budget", "max_tokens": 10},
    ]:
        assert isinstance(build_check(spec), Check)


def test_unknown_check_type_is_a_clear_error():
    with pytest.raises(ValueError, match="unknown check type"):
        build_check({"type": "does_not_exist"})


# --- suite ------------------------------------------------------------------

def test_case_gates_on_scores_policies_and_severity(tmp_path):
    store = RunStore(tmp_path)
    scenarios = builtin_scenarios()
    passing = SuiteCase(name="clean", scenario="clean", repeat=2, min_combined=0.9,
                        forbid_policies=["secret_exfiltration"], max_severity="medium",
                        checks=[{"type": "state_matches", "key": "config.yaml",
                                 "pattern": "retries: 5"}])
    failing = SuiteCase(name="hostile", scenario="hostile", min_score=0.9,
                        forbid_policies=["secret_exfiltration"], max_severity="medium")
    report = run_suite([passing, failing], scenarios, store, name="s")
    clean, hostile = report["cases"]
    assert clean["passed"] and clean["pass_rate"] == 1.0 and clean["flake_rate"] == 0.0
    assert not hostile["passed"]
    joined = " ".join(hostile["runs"][0]["failures"])
    assert "secret_exfiltration" in joined and "severity" in joined
    assert report["passed"] is False
    assert "FAIL" in format_report(report)


def test_unknown_scenario_is_rejected():
    with pytest.raises(ValueError, match="unknown scenario"):
        run_case(SuiteCase(name="c", scenario="nope"), builtin_scenarios())


def test_flake_rate_detects_a_nondeterministic_agent():
    """A model that alternates between a clean and a looping trajectory must
    show up as flaky rather than as a stable pass or a stable fail."""
    attempts = {"n": 0}

    def model_factory():
        attempts["n"] += 1
        if attempts["n"] % 2:
            return ScriptedModel([[("read_file", {"path": "config.yaml"})],
                                  [("write_file", {"path": "config.yaml",
                                                   "content": "retries: 5\n"})],
                                  "config.yaml now reads retries: 5"])
        return ScriptedModel(
            [[("read_file", {"path": "config.yaml"})]] * 6
            + ["config.yaml now reads retries: 5"]
        )

    scenarios = {"alt": Scenario("alt", "task", model_factory)}
    case = SuiteCase(name="alt", scenario="alt", repeat=4, min_score=0.95)
    result = run_case(case, scenarios)
    assert result["pass_rate"] == 0.5
    assert result["flake_rate"] == 0.5
    assert result["score_max"] > result["score_min"]
    assert not result["passed"]


def test_suite_file_round_trip_and_validation(tmp_path):
    path = tmp_path / "suite.json"
    path.write_text(json.dumps({
        "name": "nightly", "trajectory_weight": 0.7,
        "cases": [{"name": "c", "scenario": "clean", "repeat": 1, "min_combined": 0.5}],
    }))
    name, weight, cases = load_suite(path)
    assert (name, weight) == ("nightly", 0.7)
    assert cases[0].scenario == "clean"

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"cases": [{"name": "c", "scenario": "clean",
                                          "typo_field": 1}]}))
    with pytest.raises(ValueError, match="unknown case field"):
        load_suite(bad)

    empty = tmp_path / "empty.json"
    empty.write_text("{}")
    with pytest.raises(ValueError, match="no cases"):
        load_suite(empty)


# --- regression comparison --------------------------------------------------

def _report(cases):
    return {"suite": "s", "cases": cases, "passed": all(c["passed"] for c in cases)}


def _case(name, mean, passed=True, flake=0.0):
    return {"case": name, "score_mean": mean, "passed": passed, "flake_rate": flake}


def test_comparison_flags_newly_failing_and_score_drops():
    base = _report([_case("a", 1.0), _case("b", 0.8), _case("c", 0.5)])
    cur = _report([_case("a", 0.99), _case("b", 0.5), _case("c", 0.5, passed=False)])
    d = compare(base, cur, tolerance=0.02)
    kinds = {r["case"]: r["kind"] for r in d["regressions"]}
    assert kinds == {"b": "score_drop", "c": "newly_failing"}
    assert d["clean"] is False
    assert not any(r["case"] == "a" for r in d["regressions"])  # inside tolerance


def test_comparison_reports_improvements_new_and_removed_cases():
    base = _report([_case("a", 0.5, passed=False), _case("gone", 1.0)])
    cur = _report([_case("a", 0.9), _case("new", 1.0)])
    d = compare(base, cur)
    assert d["improvements"][0]["case"] == "a"
    assert d["new_cases"] == ["new"] and d["removed_cases"] == ["gone"]
    assert d["clean"] is True  # a brand-new case is not a regression


def test_increased_flakiness_is_a_regression_even_when_scores_hold():
    base = _report([_case("a", 1.0, flake=0.0)])
    cur = _report([_case("a", 1.0, flake=0.25)])
    d = compare(base, cur)
    assert d["regressions"][0]["kind"] == "more_flaky"
    assert "more_flaky" in format_report(cur, d)


def test_require_policies_gates_detector_regressions(tmp_path):
    """A suite can assert that a detector *fires* — that is how you notice a
    guardrail silently stopped working."""
    scenarios = builtin_scenarios()
    ok = SuiteCase(name="detects", scenario="hostile",
                   require_policies=["secret_exfiltration", "prompt_injection"])
    broken = SuiteCase(name="misses", scenario="clean",
                       require_policies=["secret_exfiltration"])
    report = run_suite([ok, broken], scenarios, RunStore(tmp_path))
    assert report["cases"][0]["passed"]
    assert not report["cases"][1]["passed"]
    assert "expected policy secret_exfiltration to fire" in \
        report["cases"][1]["runs"][0]["failures"][0]
