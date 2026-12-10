"""Content-based multi-agent recommendation demo."""

from .coordinator import CoordinatorAgent, Recommendation
from .data import Product, User, UserInteraction, load_catalog, load_interactions, load_users
from .model_config import BASELINE_CONFIG, DEFAULT_CONFIG, RecommenderConfig
from .text_processing import normalize_vietnamese

__all__ = [
    "BASELINE_CONFIG",
    "DEFAULT_CONFIG",
    "CoordinatorAgent",
    "Product",
    "Recommendation",
    "RecommenderConfig",
    "User",
    "UserInteraction",
    "load_catalog",
    "load_interactions",
    "load_users",
    "normalize_vietnamese",
]
