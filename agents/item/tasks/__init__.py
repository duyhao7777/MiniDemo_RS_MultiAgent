"""Task definitions: goal, completion criteria, and result helpers."""

from .item_query import (
    QUERY_GOAL_TEMPLATE,
    prepare_query_task,
    read_query_matches,
    verify_query_matches,
)
from .item_similar import (
    SIMILAR_GOAL_TEMPLATE,
    prepare_similar_task,
    read_similar_items,
    verify_similar_items,
)
from .item_vector import (
    GOAL_TEMPLATE,
    prepare_item_task,
    read_item_vector,
    verify_item_vector,
)

__all__ = [
    "GOAL_TEMPLATE",
    "QUERY_GOAL_TEMPLATE",
    "SIMILAR_GOAL_TEMPLATE",
    "prepare_item_task",
    "prepare_query_task",
    "prepare_similar_task",
    "read_item_vector",
    "read_query_matches",
    "read_similar_items",
    "verify_item_vector",
    "verify_query_matches",
    "verify_similar_items",
]
