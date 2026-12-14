"""Content-based multi-agent recommendation demo."""

from .coordinator import CoordinatorAgent, Recommendation
from .data import Product, User, UserInteraction, load_catalog, load_interactions, load_users
from .model_config import BASELINE_CONFIG, DEFAULT_CONFIG, RecommenderConfig
from .query_parser import ParseResult, QueryParser
from .structured_query import PriceConstraints, StructuredQuery
from .text_processing import normalize_vietnamese, tokenize

__all__ = [
    "BASELINE_CONFIG",
    "DEFAULT_CONFIG",
    "CoordinatorAgent",
    "ParseResult",
    "PriceConstraints",
    "Product",
    "QueryParser",
    "Recommendation",
    "RecommenderConfig",
    "StructuredQuery",
    "User",
    "UserInteraction",
    "load_catalog",
    "load_interactions",
    "load_users",
    "normalize_vietnamese",
    "tokenize",
]
