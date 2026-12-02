"""Content-based multi-agent recommendation demo."""

from .coordinator import CoordinatorAgent, Recommendation
from .data import Product, load_catalog
from .model_config import BASELINE_CONFIG, DEFAULT_CONFIG, RecommenderConfig
from .text_processing import normalize_vietnamese

__all__ = [
    "BASELINE_CONFIG",
    "DEFAULT_CONFIG",
    "CoordinatorAgent",
    "Product",
    "Recommendation",
    "RecommenderConfig",
    "load_catalog",
    "normalize_vietnamese",
]
