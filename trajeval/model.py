"""Model protocol + a deterministic scripted model for offline runs and tests.

The orchestrator speaks a small provider-neutral message format:
    {"role": "user", "content": str}
    {"role": "assistant", "content": str, "tool_calls": [{id, name, args}], "raw": ...}
    {"role": "tool", "call_id": str, "name": str, "ok": bool, "content": str}

Adapters (e.g. trajeval.adapters.anthropic_model) translate to provider wire
formats. `raw` optionally carries provider-specific payload (e.g. content
blocks) for lossless multi-turn round-trips.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from .usage import Usage


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class ModelResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: Any = None
    usage: Usage = field(default_factory=Usage)
    model: str | None = None


class Model(Protocol):
    def __call__(self, messages: list[dict], tools: list[dict]) -> ModelResponse: ...


class ScriptedModel:
    """Replays a fixed sequence of responses — deterministic runs without an API key.

    Each script entry is either a str (final text answer) or a list of
    (tool_name, args) tuples for one turn of tool calls.

    The script position is derived from the conversation (number of assistant
    turns already present), so a forked run resumes the script mid-way
    instead of replaying it from the top.
    """

    def __init__(self, script: list):
        self.script = script

    def __call__(self, messages: list[dict], tools: list[dict]) -> ModelResponse:
        turn = sum(1 for m in messages if m.get("role") == "assistant")
        if turn >= len(self.script):
            return ModelResponse(text="(script exhausted — done)")
        step = self.script[turn]
        if isinstance(step, str):
            return ModelResponse(text=step)
        calls = [
            ToolCall(id=f"call_t{turn}_{i}", name=name, args=args)
            for i, (name, args) in enumerate(step)
        ]
        return ModelResponse(tool_calls=calls)
