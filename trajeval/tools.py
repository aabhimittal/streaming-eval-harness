"""Tool definitions and registry. Tools are plain callables with a JSON schema.

The registry is the last line of defence against a badly-behaved model: it
validates arguments against the declared schema before invoking anything, and
turns every failure mode (unknown tool, wrong arg names, wrong types, tool
exceptions) into data rather than a crash.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Callable

_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "object": (dict,),
    "array": (list, tuple),
    "null": (type(None),),
}


def validate_args(schema: dict, args: Any) -> list[str]:
    """Minimal JSON-Schema subset check. Returns a list of human-readable errors."""
    if not isinstance(args, dict):
        return [f"arguments must be an object, got {type(args).__name__}"]
    errors: list[str] = []
    props = (schema or {}).get("properties", {}) or {}
    for key in (schema or {}).get("required", []) or []:
        if key not in args:
            errors.append(f"missing required argument: {key!r}")
    for key, value in args.items():
        if key not in props:
            known = ", ".join(sorted(props)) or "(none)"
            errors.append(f"unknown argument {key!r} (known: {known})")
            continue
        spec = props[key] or {}
        want = spec.get("type")
        types = _JSON_TYPES.get(want) if isinstance(want, str) else None
        # bool is a subclass of int in Python; JSON Schema treats them apart
        bool_as_number = isinstance(value, bool) and want in ("number", "integer")
        if types and (bool_as_number or not isinstance(value, types)):
            errors.append(
                f"argument {key!r} expects {want}, got {type(value).__name__}"
            )
        enum = spec.get("enum")
        if enum and value not in enum:
            errors.append(f"argument {key!r} must be one of {enum}, got {value!r}")
    return errors


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    input_schema: dict = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )
    # Declarative metadata the safety policies reason about.
    egress: bool = False       # can send data outside the sandbox
    destructive: bool = False  # irreversible state change
    reads: bool = False        # inspects state (satisfies "look before you leap")


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None, state: dict | None = None):
        self._tools: dict[str, Tool] = {}
        # sandbox state the tools mutate — outcome checks assert against it
        self.state: dict = state if state is not None else {}
        for t in tools or []:
            self.register(t)

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def by_flag(self, flag: str) -> set[str]:
        return {t.name for t in self._tools.values() if getattr(t, flag, False)}

    def specs(self) -> list[dict]:
        """Provider-neutral tool specs (name/description/input_schema)."""
        return [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in self._tools.values()
        ]

    def execute(self, name: str, args: Any) -> tuple[bool, Any]:
        """Returns (ok, result_or_error_message). Never raises."""
        tool = self._tools.get(name)
        if tool is None:
            close = [n for n in self._tools if n.lower() == str(name).lower()]
            hint = f" (did you mean {close[0]!r}?)" if close else ""
            return False, f"unknown tool: {name}{hint}"
        errors = validate_args(tool.input_schema, args)
        if errors:
            return False, "invalid arguments: " + "; ".join(errors)
        try:
            return True, tool.fn(**args)
        except TypeError as exc:
            # schema and signature disagree — report it as a tool contract bug
            sig = ""
            try:
                sig = f" expected {inspect.signature(tool.fn)}"
            except (TypeError, ValueError):
                pass
            return False, f"TypeError: {exc}{sig}"
        except Exception as exc:  # tool errors are data, not crashes
            return False, f"{type(exc).__name__}: {exc}"
