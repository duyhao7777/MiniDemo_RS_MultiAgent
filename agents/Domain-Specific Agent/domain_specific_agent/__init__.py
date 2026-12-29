"""Public API for the Domain-Independent Model + Harness Domain-Specific Agent."""
from .agent import DEFAULT_DOMAIN, DomainSpecificAgent, Refinement
from .config import Config, MISSING_API_KEY_MESSAGE
from .constraints import ConstraintEngine, evaluate_structured_constraint
from .evidence import DomainEvidenceEngine
from .guardrails import GuardrailDecision, Guardrails
from .harness import AgentHarness, run_tool
from .knowledge import DomainKnowledge, resolve_domain_path
from .llm_agent import GeminiDomainAgent
from .memory import Memory, Message
from .model import GeminiClient, GeminiError, LLM, MockLLM, build_model
from .observability import Tracer, new_run_id
from .prompts import (
    SYNTH_SCHEMA,
    build_plan_prompt,
    build_plan_schema,
    build_synth_prompt,
    build_system_prompt,
)
from .schemas import (
    AgentResult,
    CandidateItem,
    DomainAgentRunResult,
    DomainConfig,
    DomainCriterion,
    DomainPlan,
    DomainRequest,
    DomainResult,
    DomainRule,
    Evidence,
    FinalAnswer,
    ProductRecord,
    RefinedItem,
    ScoreBreakdown,
    StructuredConstraint,
    TerminationReason,
    ToolObservation,
    adapt_candidates,
)
from .scoring import DomainScoringEngine
from .strategies import (
    STRATEGY_REGISTRY,
    BaseDomainStrategy,
    BeautyDomainStrategy,
    DefaultDomainStrategy,
    TransformationOutput,
    register_strategy,
    resolve_strategy,
)
from .termination import StopSignal, TerminationPolicy
from .tools import Sandbox, ToolSpec, build_domain_tools, refined_output_path
from .validation import ContractError

__all__ = [
    # High-level agents & config
    "DEFAULT_DOMAIN",
    "Config",
    "MISSING_API_KEY_MESSAGE",
    "DomainSpecificAgent",
    "GeminiDomainAgent",
    # Model + Harness runtime
    "AgentHarness",
    "run_tool",
    "Guardrails",
    "GuardrailDecision",
    "TerminationPolicy",
    "StopSignal",
    "TerminationReason",
    "Memory",
    "Message",
    "Tracer",
    "new_run_id",
    "Sandbox",
    "ToolSpec",
    "build_domain_tools",
    "refined_output_path",
    "ToolObservation",
    "FinalAnswer",
    "AgentResult",
    "DomainAgentRunResult",
    # LLM & prompts
    "LLM",
    "GeminiClient",
    "GeminiError",
    "MockLLM",
    "build_model",
    "build_system_prompt",
    "build_plan_prompt",
    "build_plan_schema",
    "build_synth_prompt",
    "SYNTH_SCHEMA",
    # Domain core & strategies
    "DomainKnowledge",
    "DomainConfig",
    "DomainEvidenceEngine",
    "ConstraintEngine",
    "DomainScoringEngine",
    "BaseDomainStrategy",
    "DefaultDomainStrategy",
    "BeautyDomainStrategy",
    "TransformationOutput",
    "STRATEGY_REGISTRY",
    "register_strategy",
    "resolve_strategy",
    "resolve_domain_path",
    "evaluate_structured_constraint",
    # Schemas & errors
    "DomainResult",
    "ContractError",
    "CandidateItem",
    "ProductRecord",
    "DomainRequest",
    "DomainRule",
    "DomainCriterion",
    "DomainPlan",
    "StructuredConstraint",
    "Evidence",
    "RefinedItem",
    "Refinement",
    "ScoreBreakdown",
    "adapt_candidates",
]
