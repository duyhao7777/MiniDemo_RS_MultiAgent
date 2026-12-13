"""Content-based multi-agent recommendation demo."""

# TODO(Hieu/Huy): freeze the public export list; RecommendTrace/EvaluationMetrics
# still come from submodules.
from .coordinator import CoordinatorAgent, Recommendation
from .data import Product, User, UserInteraction, load_catalog, load_interactions, load_users
from .model_config import BASELINE_CONFIG, DEFAULT_CONFIG, RecommenderConfig
from .structured_query import PriceConstraints, StructuredQuery
from .text_processing import normalize_vietnamese
from .user_history import POSITIVE_RATING_THRESHOLD, positive_interactions_for_user

__all__ = [
    "BASELINE_CONFIG",
    "DEFAULT_CONFIG",
    "CoordinatorAgent",
    "PriceConstraints",
    "Product",
    "Recommendation",
    "RecommenderConfig",
    "StructuredQuery",
    "User",
    "UserInteraction",
    "load_catalog",
    "load_interactions",
    "load_users",
    "normalize_vietnamese",
    "POSITIVE_RATING_THRESHOLD",
    "positive_interactions_for_user",
]
