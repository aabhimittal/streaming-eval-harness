"""trajeval — streaming evaluation harness for agentic tool-loops.

Evaluates the *trajectory* of an agent (tool ordering, redundancy, backoff,
budgets) rather than just its final output. Every tool call is instrumented,
scored live against pluggable policies, and persisted for replay/forking.
"""

from .events import Event
from .model import Model, ModelResponse, ScriptedModel, ToolCall
from .orchestrator import Orchestrator, RunResult
from .scoring import (
    BudgetPolicy,
    LoopPolicy,
    OrderingPolicy,
    Policy,
    PolicyEngine,
    RedundantCallPolicy,
    RetryBackoffPolicy,
    Violation,
    default_policies,
)
from .storage import RunStore
from .tools import Tool, ToolRegistry

__version__ = "0.1.0"

__all__ = [
    "Event",
    "Model",
    "ModelResponse",
    "ScriptedModel",
    "ToolCall",
    "Orchestrator",
    "RunResult",
    "Policy",
    "PolicyEngine",
    "Violation",
    "RedundantCallPolicy",
    "RetryBackoffPolicy",
    "OrderingPolicy",
    "BudgetPolicy",
    "LoopPolicy",
    "default_policies",
    "RunStore",
    "Tool",
    "ToolRegistry",
]
