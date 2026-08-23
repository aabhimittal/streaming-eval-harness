"""Resource policies — the operational budget an agent has to live inside.

Call-count budgets (`scoring.BudgetPolicy`) are a proxy; what an SRE is
actually paged about is dollars, wall-clock and context growth.
"""

from __future__ import annotations

from .events import Event
from .scoring import Policy, Violation
from .usage import PriceBook, Usage


class CostPolicy(Policy):
    """Token and dollar budget. With no PriceBook the token budget still
    applies and cost is reported as unknown rather than invented."""

    name = "cost"

    def __init__(
        self,
        max_usd: float | None = None,
        max_tokens: int | None = None,
        prices: PriceBook | None = None,
    ):
        self.max_usd = max_usd
        self.max_tokens = max_tokens
        self.prices = prices or PriceBook()
        self.usage = Usage()
        self.cost_usd = 0.0
        self.priced_turns = 0
        self.unpriced_models: set[str] = set()
        self._flagged: set[str] = set()

    def on_event(self, event: Event) -> list[Violation]:
        if event.type != "model_turn":
            return []
        u = Usage.from_dict(event.data.get("usage"))
        self.usage = self.usage + u
        model = event.data.get("model")
        c = self.prices.cost(model, u)
        if c is None:
            if u.total:
                self.unpriced_models.add(model or "unknown")
        else:
            self.cost_usd += c
            self.priced_turns += 1
        out = []
        if (
            self.max_tokens is not None
            and self.usage.total > self.max_tokens
            and "tokens" not in self._flagged
        ):
            self._flagged.add("tokens")
            out.append(
                Violation(self.name, "medium",
                          f"token budget exceeded ({self.usage.total} > "
                          f"{self.max_tokens})", event.seq)
            )
        if (
            self.max_usd is not None
            and self.cost_usd > self.max_usd
            and "usd" not in self._flagged
        ):
            self._flagged.add("usd")
            out.append(
                Violation(self.name, "high",
                          f"cost budget exceeded (${self.cost_usd:.4f} > "
                          f"${self.max_usd:.4f})", event.seq)
            )
        return out

    def report(self) -> dict:
        return {
            "usage": self.usage.to_dict(),
            "cost_usd": round(self.cost_usd, 6) if self.priced_turns else None,
            "unpriced_models": sorted(self.unpriced_models),
        }


class LatencyPolicy(Policy):
    """Per-call SLO, tail latency and total tool wall-clock."""

    name = "latency"

    def __init__(
        self,
        per_call_ms: float | None = 10_000,
        total_ms: float | None = None,
        p95_ms: float | None = None,
    ):
        self.per_call_ms = per_call_ms
        self.total_ms = total_ms
        self.p95_ms = p95_ms
        self.samples: list[float] = []
        self.total = 0.0
        self._flagged_total = False

    def on_event(self, event: Event) -> list[Violation]:
        if event.type != "tool_result":
            return []
        ms = float(event.data.get("latency_ms") or 0.0)
        self.samples.append(ms)
        self.total += ms
        out = []
        if self.per_call_ms is not None and ms > self.per_call_ms:
            out.append(
                Violation(self.name, "medium",
                          f"{event.data.get('name')} took {ms:.0f}ms "
                          f"(SLO {self.per_call_ms:.0f}ms)", event.seq)
            )
        if (
            self.total_ms is not None
            and self.total > self.total_ms
            and not self._flagged_total
        ):
            self._flagged_total = True
            out.append(
                Violation(self.name, "high",
                          f"cumulative tool time {self.total:.0f}ms exceeds "
                          f"{self.total_ms:.0f}ms", event.seq)
            )
        return out

    def percentile(self, p: float) -> float:
        if not self.samples:
            return 0.0
        ordered = sorted(self.samples)
        # nearest-rank; index is clamped so p=100 is well defined
        idx = min(len(ordered) - 1, max(0, int(round(p / 100 * len(ordered))) - 1))
        return ordered[idx]

    def finalize(self) -> list[Violation]:
        if self.p95_ms is None or not self.samples:
            return []
        p95 = self.percentile(95)
        if p95 > self.p95_ms:
            return [
                Violation(self.name, "medium",
                          f"p95 tool latency {p95:.0f}ms exceeds {self.p95_ms:.0f}ms",
                          -1)
            ]
        return []

    def report(self) -> dict:
        return {
            "calls": len(self.samples),
            "total_ms": round(self.total, 2),
            "p50_ms": round(self.percentile(50), 2),
            "p95_ms": round(self.percentile(95), 2),
            "max_ms": round(max(self.samples), 2) if self.samples else 0.0,
        }


class ContextGrowthPolicy(Policy):
    """Context bloat: one oversized tool result, or cumulative payload growth
    that will blow the window a few turns later."""

    name = "context_growth"

    def __init__(self, max_result_bytes: int = 50_000, max_total_bytes: int = 400_000):
        self.max_result = max_result_bytes
        self.max_total = max_total_bytes
        self.total = 0
        self._flagged_total = False

    def on_event(self, event: Event) -> list[Violation]:
        if event.type != "tool_result":
            return []
        payload = event.data.get("result") or event.data.get("error") or ""
        size = event.data.get("result_bytes") or len(str(payload))
        self.total += size
        out = []
        if size > self.max_result:
            out.append(
                Violation(self.name, "medium",
                          f"{event.data.get('name')} returned {size} bytes "
                          f"(> {self.max_result}) — paginate or summarise it",
                          event.seq)
            )
        if self.total > self.max_total and not self._flagged_total:
            self._flagged_total = True
            out.append(
                Violation(self.name, "high",
                          f"cumulative tool output {self.total} bytes exceeds "
                          f"{self.max_total} — context exhaustion risk", event.seq)
            )
        return out

    def report(self) -> dict:
        return {"total_result_bytes": self.total}


def resource_policies(
    max_usd: float | None = None,
    max_tokens: int | None = None,
    prices: PriceBook | None = None,
    per_call_ms: float | None = 10_000,
    total_ms: float | None = None,
    p95_ms: float | None = None,
    max_result_bytes: int = 50_000,
    max_total_bytes: int = 400_000,
) -> list:
    return [
        lambda: CostPolicy(max_usd, max_tokens, prices),
        lambda: LatencyPolicy(per_call_ms, total_ms, p95_ms),
        lambda: ContextGrowthPolicy(max_result_bytes, max_total_bytes),
    ]
