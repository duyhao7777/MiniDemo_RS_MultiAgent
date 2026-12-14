"""Content-based multi-agent recommendation demo."""

from .coordinator import CoordinatorAgent, Recommendation
from .data import Product, User, UserInteraction, load_catalog, load_interactions, load_users
from .database import (
    DEFAULT_DB_PATH,
    get_user_by_id,
    get_user_interactions,
    import_csv_to_db,
    init_db,
    load_interactions_from_db,
    load_products_from_db,
    load_users_from_db,
)
from .model_config import BASELINE_CONFIG, DEFAULT_CONFIG, RecommenderConfig
from .text_processing import normalize_vietnamese

__all__ = [
    "BASELINE_CONFIG",
    "DEFAULT_CONFIG",
    "DEFAULT_DB_PATH",
    "CoordinatorAgent",
    "Product",
    "Recommendation",
    "RecommenderConfig",
    "User",
    "UserInteraction",
    "get_user_by_id",
    "get_user_interactions",
    "import_csv_to_db",
    "init_db",
    "load_catalog",
    "load_interactions",
    "load_interactions_from_db",
    "load_products_from_db",
    "load_users",
    "load_users_from_db",
    "normalize_vietnamese",
]
