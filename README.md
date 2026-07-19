# trajeval — streaming eval harness for agentic tool-loops

Everyone evaluates final outputs. Almost nobody evaluates the **trajectory** —
did the agent call tools in a sane order, back off correctly after failures,
avoid redundant calls, stay within budget?

`trajeval` instruments every step of an agent's tool loop, grades the
trajectory **live** against pluggable policies as events stream in, persists
every run for replay, and gives you a timeline UI you can **scrub, fork at any
step, and re-run**.

```
model ⇄ tools loop            policies (streaming)         storage / UI
┌──────────────┐  events  ┌──────────────────────┐  ┌─────────────────────┐
│ Orchestrator ├─────────▶│ redundant_call        │  │ JSONL replay store  │
│  (instruments│          │ retry_backoff         ├─▶│ SSE live tail       │
│  every call) │          │ ordering · budget     │  │ timeline UI:        │
└──────────────┘          │ loop · <your policy>  │  │ scrub · fork · rerun│
                          └──────────────────────┘  └─────────────────────┘
```

## Quickstart (no API key needed)

```bash
pip install -e ".[dev]"

# headless: run the deliberately-messy demo agent and print its score
trajeval demo --scenario messy

# UI: timeline you can scrub and fork
trajeval serve          # → http://127.0.0.1:8000
```

`trajeval demo --scenario messy` output looks like:

```
status: completed
score:  {"score": 0.1, "violations": 6, "per_policy": {...}}
  [  high] ordering: write_file called before required prerequisite read_file
  [medium] redundant_call: redundant call: search_docs({'query': 'deploy'}) ...
  [medium] retry_backoff: immediate identical retry of failed call http_get ...
  ...
```

The bundled scenarios use mock tools and a deterministic scripted model —
`messy` exhibits every anti-pattern the built-in policies catch; `clean` is a
well-behaved baseline that scores 1.0.

## Concepts

| Piece | What it does |
|---|---|
| **Orchestrator** (`trajeval/orchestrator.py`) | Drives the model⇄tool loop; emits a typed `Event` for every model turn, tool call, and tool result. |
| **PolicyEngine** (`trajeval/scoring.py`) | Streams each event through per-run policy instances; violations are emitted *immediately* (interleaved into the event log), not just at the end. Final score = `1.0 − Σ severity weights`. |
| **RunStore** (`trajeval/storage.py`) | Append-only JSONL per run — the file is the source of truth for replay, listing, and SSE tailing. |
| **Replay/Fork** (`trajeval/replay.py`) | Rebuilds conversation state from events at any step (partial turns are dropped at the cut) and re-runs from there as a new run linked to its parent. |
| **Server** (`trajeval/server.py`) | FastAPI: run list, event log, SSE live stream, fork endpoint, serves the frontend. |
| **Frontend** (`frontend/index.html`) | Zero-build single file: timeline blocks colored by event type, violation markers, scrubber, event inspector, live score, "fork at cursor". |

## Built-in policies

| Policy | Flags |
|---|---|
| `redundant_call` | Identical `(tool, args)` repeated after a prior success with no intervening state mutation. |
| `retry_backoff` | Immediate identical retry after a failure (no backoff / no change), and exceeding `max_retries` identical failures. |
| `ordering` | Configurable dependency rules, e.g. `write_file` before ever calling `read_file`. |
| `budget` | Total and per-tool call caps. |
| `loop` | Same tool called N times consecutively (thrash detection). |

### Writing your own policy

Policies are tiny stateful classes fed one event at a time — rule-based or
learned (an LLM-judge policy is just a policy whose `on_event`/`finalize`
calls a model):

```python
from trajeval import Policy, Violation

class NoSecretsInArgs(Policy):
    name = "no_secrets"
    def on_event(self, event):
        if event.type == "tool_call" and "password" in str(event.data["args"]).lower():
            return [Violation(self.name, "high", "credential passed as tool arg", event.seq)]
        return []
```

Pass factories to the orchestrator: `Orchestrator(..., policies=[NoSecretsInArgs, *default_policies()])`.

## Evaluating a real agent (Claude)

The orchestrator is model-agnostic — anything implementing
`__call__(messages, tools) -> ModelResponse` works. An Anthropic adapter ships
in `trajeval/adapters/anthropic_model.py`:

```python
from trajeval import Orchestrator, RunStore, default_policies
from trajeval.adapters.anthropic_model import AnthropicModel
from trajeval.scenarios import make_tools, MUTATING_TOOLS, ORDERING_RULES

orch = Orchestrator(
    model=AnthropicModel(),          # claude-opus-4-8, adaptive thinking
    tools=make_tools(),              # or your own ToolRegistry
    policies=default_policies(mutating_tools=MUTATING_TOOLS,
                              ordering_rules=ORDERING_RULES),
    store=RunStore("runs"),
)
result = orch.run("Bump the retry count in config.yaml and verify the service is up.")
print(result.score)
```

Install with `pip install -e ".[anthropic]"` and set `ANTHROPIC_API_KEY`.
Every step of the real agent gets the same live scoring, storage, and
scrub/fork UI as the demo scenarios.

## API

| Route | |
|---|---|
| `GET /api/runs` | run summaries (score, status, fork lineage) |
| `GET /api/runs/{id}/events` | full event log |
| `GET /api/runs/{id}/stream` | SSE — replays existing events, then follows live |
| `GET /api/runs/{id}/messages?upto=SEQ` | reconstructed conversation at any step |
| `POST /api/runs {"scenario": "messy"}` | start a run |
| `POST /api/runs/{id}/fork {"step": SEQ}` | fork at a step and re-run |

## Tests

```bash
pytest
```

Covers each policy in isolation, end-to-end scenario scoring, JSONL
persistence/interleaving, message reconstruction (including partial-turn
drops at the fork cut), and fork lineage.

## Event schema

One JSON object per line in `runs/<run_id>.jsonl`:

```
run_start   {task, messages?, scenario?, parent_run?, fork_step?}
model_turn  {text, tool_calls: [{id, name, args}]}
tool_call   {call_id, name, args}
tool_result {call_id, name, args, ok, result|error, latency_ms}
violation   {policy, severity, message, at_seq}       ← interleaved live
score       {score, violations, per_policy}
run_end     {status, final_output}
```

## License

MIT
