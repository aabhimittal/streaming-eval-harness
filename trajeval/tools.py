"""Tool definitions and registry. Tools are plain callables with a JSON schema."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    input_schema: dict = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None):
        self._tools: dict[str, Tool] = {}
        for t in tools or []:
            self.register(t)

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> list[dict]:
        """Provider-neutral tool specs (name/description/input_schema)."""
        return [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in self._tools.values()
        ]

    def execute(self, name: str, args: dict) -> tuple[bool, Any]:
        """Returns (ok, result_or_error_message). Never raises."""
        tool = self._tools.get(name)
        if tool is None:
            return False, f"unknown tool: {name}"
        try:
            return True, tool.fn(**args)
        except Exception as exc:  # tool errors are data, not crashes
            return False, f"{type(exc).__name__}: {exc}"
