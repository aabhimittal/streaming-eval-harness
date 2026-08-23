"""Cost, latency and context-growth policies."""

from trajeval.events import Event
from trajeval.resource import ContextGrowthPolicy, CostPolicy, LatencyPolicy
from trajeval.usage import PriceBook, Rates, Usage


def feed(policy, events):
    out = []
    for i, (t, d) in enumerate(events):
        out.extend(policy.on_event(Event(i, t, d)))
    out.extend(policy.finalize())
    return out


def turn(model, inp, outp):
    return ("model_turn", {"model": model, "text": "", "tool_calls": [],
                           "usage": {"input_tokens": inp, "output_tokens": outp}})


def test_unknown_model_cost_is_unknown_not_zero():
    p = CostPolicy(max_usd=0.01)
    assert feed(p, [turn("mystery-model", 1_000_000, 1_000_000)]) == []
    assert p.report()["cost_usd"] is None
    assert p.report()["unpriced_models"] == ["mystery-model"]


def test_priced_model_triggers_the_dollar_budget():
    prices = PriceBook({"m": Rates(input_per_mtok=3.0, output_per_mtok=15.0)})
    p = CostPolicy(max_usd=0.01, prices=prices)
    found = feed(p, [turn("m", 1_000_000, 0)])
    assert found and found[0].severity == "high"
    assert p.report()["cost_usd"] == 3.0


def test_cache_tokens_use_their_own_rate():
    rates = Rates(input_per_mtok=3.0, output_per_mtok=15.0,
                  cache_read_per_mtok=0.3, cache_write_per_mtok=3.75)
    u = Usage(input_tokens=0, output_tokens=0,
              cache_read_tokens=1_000_000, cache_write_tokens=1_000_000)
    assert round(rates.cost(u), 4) == 4.05


def test_token_budget_fires_once():
    p = CostPolicy(max_tokens=100)
    found = feed(p, [turn(None, 60, 60), turn(None, 60, 60)])
    assert len(found) == 1 and p.usage.total == 240


def test_usage_addition_and_totals():
    assert (Usage(1, 2) + Usage(3, 4)).to_dict() == {
        "input_tokens": 4, "output_tokens": 6,
        "cache_read_tokens": 0, "cache_write_tokens": 0}
    assert Usage.from_dict({"input_tokens": "5"}).input_tokens == 5
    assert Usage.from_dict(None).total == 0


def test_per_call_slo_and_cumulative_budget():
    p = LatencyPolicy(per_call_ms=100, total_ms=250)
    found = feed(p, [("tool_result", {"name": "a", "latency_ms": ms})
                     for ms in (50, 150, 120)])
    # two calls over the per-call SLO, then the cumulative budget blows once
    assert [v.severity for v in found] == ["medium", "medium", "high"]


def test_percentiles_are_computed_over_the_whole_run():
    p = LatencyPolicy(per_call_ms=None, p95_ms=90)
    found = feed(p, [("tool_result", {"name": "a", "latency_ms": ms})
                     for ms in range(1, 101)])
    assert p.report()["p50_ms"] == 50 and p.report()["max_ms"] == 100
    assert found and "p95" in found[0].message


def test_no_latency_samples_is_not_an_error():
    p = LatencyPolicy(p95_ms=1)
    assert feed(p, []) == []
    assert p.report()["calls"] == 0


def test_context_growth_flags_single_and_cumulative_payloads():
    p = ContextGrowthPolicy(max_result_bytes=100, max_total_bytes=250)
    found = feed(p, [("tool_result", {"name": "a", "result": "x" * 120,
                                      "result_bytes": 120}),
                     ("tool_result", {"name": "b", "result": "x" * 200,
                                      "result_bytes": 200})])
    assert [v.severity for v in found] == ["medium", "medium", "high"]
    assert p.report()["total_result_bytes"] == 320
