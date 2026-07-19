from trajeval.events import Event
from trajeval.scoring import (
    BudgetPolicy,
    LoopPolicy,
    OrderingPolicy,
    PolicyEngine,
    RedundantCallPolicy,
    RetryBackoffPolicy,
)


def ev(seq, type_, **data):
    return Event(seq=seq, type=type_, data=data)


def result(seq, name, ok=True, args=None):
    return ev(seq, "tool_result", name=name, ok=ok, args=args or {},
              result="r" if ok else None, error=None if ok else "boom")


def call(seq, name, args=None):
    return ev(seq, "tool_call", name=name, args=args or {})


def test_redundant_call_flags_duplicates():
    p = RedundantCallPolicy()
    assert p.on_event(result(1, "search", args={"q": "x"})) == []
    v = p.on_event(result(2, "search", args={"q": "x"}))
    assert len(v) == 1 and v[0].policy == "redundant_call"
    # different args are fine
    assert p.on_event(result(3, "search", args={"q": "y"})) == []


def test_redundant_call_reset_by_mutation():
    p = RedundantCallPolicy(mutating_tools={"write"})
    p.on_event(result(1, "read", args={"p": "f"}))
    p.on_event(result(2, "write", args={"p": "f", "c": "x"}))
    # re-read after a write is legitimate
    assert p.on_event(result(3, "read", args={"p": "f"})) == []


def test_retry_backoff_immediate_retry_and_max_retries():
    p = RetryBackoffPolicy(max_retries=2)
    assert p.on_event(result(1, "http", ok=False, args={"u": "a"})) == []
    v = p.on_event(result(2, "http", ok=False, args={"u": "a"}))
    assert any(x.severity == "medium" for x in v)  # immediate identical retry
    v = p.on_event(result(3, "http", ok=False, args={"u": "a"}))
    assert any(x.severity == "high" for x in v)  # exceeded max_retries


def test_retry_backoff_success_resets():
    p = RetryBackoffPolicy()
    p.on_event(result(1, "http", ok=False, args={"u": "a"}))
    p.on_event(result(2, "other", ok=True, args={}))
    # not an *immediate* retry anymore
    assert p.on_event(result(3, "http", ok=False, args={"u": "a"})) == []


def test_ordering_policy():
    p = OrderingPolicy(rules=[("read_file", "write_file")])
    v = p.on_event(call(1, "write_file"))
    assert len(v) == 1 and v[0].severity == "high"
    p2 = OrderingPolicy(rules=[("read_file", "write_file")])
    p2.on_event(call(1, "read_file"))
    assert p2.on_event(call(2, "write_file")) == []


def test_budget_policy():
    p = BudgetPolicy(max_total_calls=2, max_calls_per_tool=2)
    assert p.on_event(call(1, "a")) == []
    assert p.on_event(call(2, "b")) == []
    v = p.on_event(call(3, "a"))
    assert any(x.message.startswith("total tool-call budget") for x in v)
    v = p.on_event(call(4, "a"))
    assert any("per-tool budget" in x.message for x in v)


def test_loop_policy():
    p = LoopPolicy(max_consecutive=3)
    for i in range(3):
        assert p.on_event(call(i, "read")) == []
    v = p.on_event(call(3, "read"))
    assert len(v) == 1
    # only flagged once per streak
    assert p.on_event(call(4, "read")) == []


def test_engine_score():
    engine = PolicyEngine([lambda: OrderingPolicy(rules=[("a", "b")])])
    engine.on_event(call(1, "b"))
    summary = engine.finalize()
    assert summary["violations"] == 1
    assert summary["score"] == 0.7  # 1.0 - high(0.30)
    assert summary["per_policy"] == {"ordering": 1}
