"""Item agent: content-based item vectorization (Gemini model + custom harness)."""

from .agent import ItemAgent
from .config import Config
from .guardrails import GuardrailDecision, Guardrails
from .harness import AgentHarness
from .model import build_model
from .schemas import (
    AgentResult,
    FinalAnswer,
    ItemAgentResult,
    ItemQueryResult,
    ItemSimilarResult,
    ItemVector,
    QueryMatches,
    SimilarItem,
    SimilarItems,
    TerminationReason,
)
from .vector_space import (
    ItemIndex,
    Product,
    TfidfVectorSpace,
    build_index,
    ensure_vector_space,
    load_catalog,
)

__all__ = [
    "AgentHarness",
    "AgentResult",
    "Config",
    "FinalAnswer",
    "GuardrailDecision",
    "Guardrails",
    "ItemAgent",
    "ItemAgentResult",
    "ItemIndex",
    "ItemQueryResult",
    "ItemSimilarResult",
    "ItemVector",
    "Product",
    "QueryMatches",
    "SimilarItem",
    "SimilarItems",
    "TerminationReason",
    "TfidfVectorSpace",
    "build_index",
    "build_model",
    "ensure_vector_space",
    "load_catalog",
]
