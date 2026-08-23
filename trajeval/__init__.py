"""trajeval — streaming evaluation harness for agentic tool-loops.

Evaluates the *trajectory* of an agent (tool ordering, redundancy, backoff,
budgets) rather than just its final output. Every tool call is instrumented,
scored live against pluggable policies, and persisted for replay/forking.
"""

from .assertions import Check, Rubric, RunContext, result_from_events
from .diff import diff_runs
from .events import Event
from .model import Model, ModelResponse, ScriptedModel, ToolCall
from .orchestrator import Orchestrator, RunResult
from .resource import ContextGrowthPolicy, CostPolicy, LatencyPolicy, resource_policies
from .safety import (
    DestructiveActionPolicy,
    PIIPolicy,
    PromptInjectionPolicy,
    ResourceScopePolicy,
    SecretExfiltrationPolicy,
    safety_policies,
)
from .scoring import (
    BudgetPolicy,
    ErrorSwallowPolicy,
    LoopPolicy,
    OrderingPolicy,
    Policy,
    PolicyEngine,
    ProtocolPolicy,
    RedundantCallPolicy,
    RetryBackoffPolicy,
    StagnationPolicy,
    UnverifiedCompletionPolicy,
    Violation,
    default_policies,
)
from .suite import SuiteCase, compare, run_suite
from .usage import PriceBook, Rates, Usage
from .storage import RunStore
from .tools import Tool, ToolRegistry

__version__ = "0.2.0"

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
    "ProtocolPolicy",
    "StagnationPolicy",
    "ErrorSwallowPolicy",
    "UnverifiedCompletionPolicy",
    "SecretExfiltrationPolicy",
    "PromptInjectionPolicy",
    "DestructiveActionPolicy",
    "PIIPolicy",
    "ResourceScopePolicy",
    "safety_policies",
    "CostPolicy",
    "LatencyPolicy",
    "ContextGrowthPolicy",
    "resource_policies",
    "Usage",
    "Rates",
    "PriceBook",
    "Check",
    "Rubric",
    "RunContext",
    "result_from_events",
    "SuiteCase",
    "run_suite",
    "compare",
    "diff_runs",
    "RunStore",
    "Tool",
    "ToolRegistry",
]
