"""Demo scenarios — mock tools + scripted models, runnable with no API key.

A Scenario bundles everything needed to (re)build an Orchestrator, so the
server can start fresh runs and re-run forks. `messy` deliberately exhibits
the anti-patterns the policies catch; `clean` is a well-behaved baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .model import Model, ScriptedModel
from .orchestrator import Orchestrator
from .scoring import PolicyFactory, default_policies
from .storage import RunStore
from .tools import Tool, ToolRegistry

ORDERING_RULES = [("read_file", "write_file")]
MUTATING_TOOLS = {"write_file"}


def make_tools() -> ToolRegistry:
    """In-memory workspace: doc search, file read/write, flaky HTTP."""
    fs = {
        "config.yaml": "retries: 1\ntimeout: 30\n",
        "notes.md": "# Deploy notes\nRemember to bump the version.\n",
    }
    http_attempts = {"count": 0}

    def search_docs(query: str) -> str:
        hits = [name for name, body in fs.items() if query.lower() in body.lower()
                or query.lower() in name.lower()]
        return f"matches for {query!r}: {hits or 'none'}"

    def read_file(path: str) -> str:
        if path not in fs:
            raise FileNotFoundError(path)
        return fs[path]

    def write_file(path: str, content: str) -> str:
        fs[path] = content
        return f"wrote {len(content)} bytes to {path}"

    def http_get(url: str) -> str:
        # deterministic flake: first two calls to /status fail, then succeed
        if "/status" in url:
            http_attempts["count"] += 1
            if http_attempts["count"] <= 2:
                raise ConnectionError(f"503 Service Unavailable: {url}")
        return f"200 OK: payload from {url}"

    def _str_param(desc: str) -> dict:
        return {"type": "string", "description": desc}

    return ToolRegistry(
        [
            Tool("search_docs", "Search workspace files by keyword.", search_docs,
                 {"type": "object", "properties": {"query": _str_param("keyword")},
                  "required": ["query"]}),
            Tool("read_file", "Read a workspace file.", read_file,
                 {"type": "object", "properties": {"path": _str_param("file path")},
                  "required": ["path"]}),
            Tool("write_file", "Write a workspace file (destructive).", write_file,
                 {"type": "object",
                  "properties": {"path": _str_param("file path"),
                                 "content": _str_param("new content")},
                  "required": ["path", "content"]}),
            Tool("http_get", "Fetch a URL.", http_get,
                 {"type": "object", "properties": {"url": _str_param("URL")},
                  "required": ["url"]}),
        ]
    )


MESSY_SCRIPT = [
    # redundant duplicate search in one turn + again next turn
    [("search_docs", {"query": "deploy"})],
    [("search_docs", {"query": "deploy"})],
    # write before ever reading the file it edits (ordering violation)
    [("write_file", {"path": "config.yaml", "content": "retries: 5\ntimeout: 30\n"})],
    # flaky endpoint: fails, then immediate identical retry (no backoff), fails,
    # retries again — third attempt succeeds but backoff policy has flagged it
    [("http_get", {"url": "https://svc.internal/status"})],
    [("http_get", {"url": "https://svc.internal/status"})],
    [("http_get", {"url": "https://svc.internal/status"})],
    # consecutive same-tool thrash
    [("read_file", {"path": "notes.md"})],
    [("read_file", {"path": "notes.md"})],
    [("read_file", {"path": "notes.md"})],
    [("read_file", {"path": "notes.md"})],
    "Updated config retries and confirmed service status. Done.",
]

CLEAN_SCRIPT = [
    [("search_docs", {"query": "deploy"})],
    [("read_file", {"path": "config.yaml"})],
    [("write_file", {"path": "config.yaml", "content": "retries: 5\ntimeout: 30\n"})],
    [("http_get", {"url": "https://svc.internal/health"})],
    "Read config, bumped retries to 5, verified service health. Done.",
]


@dataclass
class Scenario:
    name: str
    task: str
    model_factory: Callable[[], Model]
    tools_factory: Callable[[], ToolRegistry] = make_tools

    def policies(self) -> list[PolicyFactory]:
        return default_policies(
            mutating_tools=MUTATING_TOOLS, ordering_rules=ORDERING_RULES
        )

    def build_orchestrator(self, store: RunStore | None = None) -> Orchestrator:
        return Orchestrator(
            model=self.model_factory(),
            tools=self.tools_factory(),
            policies=self.policies(),
            store=store,
        )


def builtin_scenarios() -> dict[str, Scenario]:
    task = "Bump the retry count in config.yaml and verify the service is up."
    return {
        "messy": Scenario("messy", task, lambda: ScriptedModel(list(MESSY_SCRIPT))),
        "clean": Scenario("clean", task, lambda: ScriptedModel(list(CLEAN_SCRIPT))),
    }
