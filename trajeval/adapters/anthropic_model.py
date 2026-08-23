"""Anthropic adapter — plug a real Claude model into the Orchestrator.

Requires `pip install trajeval[anthropic]` and credentials in the environment
(ANTHROPIC_API_KEY, or an `ant auth login` profile).

Usage:
    from trajeval.adapters.anthropic_model import AnthropicModel
    orch = Orchestrator(model=AnthropicModel(), tools=registry, policies=...)
"""

from __future__ import annotations

from ..model import ModelResponse, ToolCall
from ..usage import Usage

DEFAULT_MODEL = "claude-opus-4-8"


def _usage_of(response) -> Usage:
    """Reads token counts off a Messages response, tolerating SDK versions that
    do not report cache fields."""
    u = getattr(response, "usage", None)
    if u is None:
        return Usage()
    return Usage(
        input_tokens=getattr(u, "input_tokens", 0) or 0,
        output_tokens=getattr(u, "output_tokens", 0) or 0,
        cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
        cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
    )


class AnthropicModel:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 16000,
        system: str | None = None,
    ):
        import anthropic  # deferred so the core package has no hard dependency

        self.client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.system = system

    @staticmethod
    def _to_api_messages(messages: list[dict]) -> list[dict]:
        """Provider-neutral messages -> Anthropic wire format.

        Assistant turns use the raw content blocks captured on the way out
        when available (keeps thinking blocks intact for same-model replay);
        otherwise blocks are rebuilt from text + tool_calls.
        """
        api: list[dict] = []
        for m in messages:
            role = m["role"]
            if role == "user":
                api.append({"role": "user", "content": m["content"]})
            elif role == "assistant":
                if m.get("raw") is not None:
                    api.append({"role": "assistant", "content": m["raw"]})
                    continue
                blocks: list[dict] = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": m["content"]})
                for c in m.get("tool_calls", []):
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": c["id"],
                            "name": c["name"],
                            "input": c["args"],
                        }
                    )
                api.append({"role": "assistant", "content": blocks or m["content"]})
            elif role == "tool":
                result_block = {
                    "type": "tool_result",
                    "tool_use_id": m["call_id"],
                    "content": m["content"],
                }
                if not m.get("ok", True):
                    result_block["is_error"] = True
                # consecutive tool results merge into one user turn
                if api and api[-1]["role"] == "user" and isinstance(
                    api[-1]["content"], list
                ):
                    api[-1]["content"].append(result_block)
                else:
                    api.append({"role": "user", "content": [result_block]})
        return api

    def __call__(self, messages: list[dict], tools: list[dict]) -> ModelResponse:
        kwargs: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "thinking": {"type": "adaptive"},
            "messages": self._to_api_messages(messages),
        }
        if tools:
            kwargs["tools"] = tools
        if self.system:
            kwargs["system"] = self.system
        response = self.client.messages.create(**kwargs)

        usage = _usage_of(response)
        if response.stop_reason == "refusal":
            return ModelResponse(
                text="(model refused the request)", raw=None,
                usage=usage, model=self.model,
            )

        text_parts: list[str] = []
        calls: list[ToolCall] = []
        raw_blocks: list[dict] = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
                raw_blocks.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                calls.append(ToolCall(id=block.id, name=block.name, args=block.input))
                raw_blocks.append(
                    {
                        "type": "tool_use",
                        "id": block.id,
                        "name": block.name,
                        "input": block.input,
                    }
                )
            elif block.type == "thinking":
                # pass thinking blocks back unchanged for same-model replay
                raw_blocks.append(block.model_dump())
        return ModelResponse(
            text="\n".join(text_parts),
            tool_calls=calls,
            raw=raw_blocks,
            usage=usage,
            model=self.model,
        )
