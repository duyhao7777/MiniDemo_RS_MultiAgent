"""Content-based multi-agent recommendation demo."""

from .coordinator import CoordinatorAgent, Recommendation
from .data import Product, load_catalog

__all__ = ["CoordinatorAgent", "Product", "Recommendation", "load_catalog"]
