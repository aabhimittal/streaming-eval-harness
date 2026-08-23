"""Token/cost accounting for a run.

Prices are *not* baked in: they change, and they differ per contract. Supply
your own rates (USD per million tokens) via `Rates`; with none supplied the
cost is reported as `None` rather than a made-up number.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
        )

    @property
    def total(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
        )

    def to_dict(self) -> dict:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
        }

    @staticmethod
    def from_dict(d: dict | None) -> "Usage":
        d = d or {}
        return Usage(
            int(d.get("input_tokens", 0) or 0),
            int(d.get("output_tokens", 0) or 0),
            int(d.get("cache_read_tokens", 0) or 0),
            int(d.get("cache_write_tokens", 0) or 0),
        )


@dataclass
class Rates:
    """USD per million tokens. Cache rates default to the input rate."""

    input_per_mtok: float
    output_per_mtok: float
    cache_read_per_mtok: float | None = None
    cache_write_per_mtok: float | None = None

    def cost(self, u: Usage) -> float:
        cr = self.input_per_mtok if self.cache_read_per_mtok is None else self.cache_read_per_mtok
        cw = self.input_per_mtok if self.cache_write_per_mtok is None else self.cache_write_per_mtok
        return (
            u.input_tokens * self.input_per_mtok
            + u.output_tokens * self.output_per_mtok
            + u.cache_read_tokens * cr
            + u.cache_write_tokens * cw
        ) / 1_000_000


@dataclass
class PriceBook:
    """model id -> Rates. Unknown models cost `None` (unknown), never 0.0."""

    rates: dict[str, Rates] = field(default_factory=dict)

    def cost(self, model: str | None, usage: Usage) -> float | None:
        r = self.rates.get(model or "")
        return None if r is None else r.cost(usage)
