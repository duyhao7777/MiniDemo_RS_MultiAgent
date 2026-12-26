"""High-level ItemAgent facade for standalone use and later multi-agent integration."""

from __future__ import annotations

from typing import Any

from .config import Config
from .guardrails import Guardrails
from .harness import AgentHarness
from .model import build_model
from .schemas import (
    ItemAgentResult,
    ItemQueryResult,
    ItemSimilarResult,
    ItemVector,
    QueryMatches,
    SimilarItem,
    SimilarItems,
)
from .tasks import (
    prepare_item_task,
    prepare_query_task,
    prepare_similar_task,
    read_item_vector,
    read_query_matches,
    read_similar_items,
)
from .tools import build_item_tools
from .vector_space import ItemIndex, TfidfVectorSpace, ensure_vector_space, load_catalog


class ItemAgent:
    """Content-based item vectorization agent (Gemini model + custom harness)."""

    def __init__(
        self,
        config: Config | None = None,
        *,
        model: Any | None = None,
        guardrails: Guardrails | None = None,
    ) -> None:
        self.config = config or Config()
        catalog = load_catalog(self.config.catalog_path)
        self.space: TfidfVectorSpace = ensure_vector_space(
            self.config.catalog_path, self.config.artifact_path
        )
        self.index = ItemIndex(catalog, self.space)
        self.model = model if model is not None else build_model(self.config)
        self.harness = AgentHarness(
            model=self.model,
            tools=build_item_tools(self.index, self.config.workspace),
            config=self.config,
            guardrails=guardrails,
        )

    def vector_for(self, product_id: str) -> ItemVector:
        """Deterministic item vector without calling the LLM (useful for batch/indexing)."""
        return self.index.vector_for(product_id)

    def find_similar_items(
        self,
        product_id: str,
        k: int = 5,
        category_filter: str | None = None,
    ) -> list[SimilarItem]:
        """Deterministic item-item neighbors (cosine) without calling the LLM."""
        return self.index.find_similar_items(product_id, k=k, category_filter=category_filter)

    def search_items(
        self,
        query: str,
        k: int = 5,
        category_filter: str | None = None,
    ) -> list[SimilarItem]:
        """Deterministic text-query search (cosine) without calling the LLM."""
        return self.index.search_items(query, k=k, category_filter=category_filter)

    def vectorize(self, product_id: str) -> ItemAgentResult:
        """Run the agent loop for one product and return the verified vector."""
        goal, verify = prepare_item_task(product_id, self.index, self.config.workspace)
        run = self.harness.run(goal, verify=verify)
        item = None
        if run.completed:
            canonical_id = self.index.get(product_id).product_id
            item = read_item_vector(self.config.workspace, canonical_id)
        return ItemAgentResult(run=run, item=item)

    def similarize(
        self,
        product_id: str,
        k: int = 5,
        category_filter: str | None = None,
    ) -> ItemSimilarResult:
        """Run the agent loop to rank similar items and return the verified payload."""
        goal, verify = prepare_similar_task(
            product_id,
            k,
            category_filter,
            self.index,
            self.config.workspace,
        )
        run = self.harness.run(goal, verify=verify)
        similar = None
        if run.completed:
            canonical_id = self.index.get(product_id).product_id
            similar = read_similar_items(self.config.workspace, canonical_id)
        return ItemSimilarResult(run=run, similar=similar)

    def search_query(
        self,
        query: str,
        k: int = 5,
        category_filter: str | None = None,
    ) -> ItemQueryResult:
        """Run the agent loop on a natural-language query and return verified matches."""
        goal, verify = prepare_query_task(
            query,
            k,
            category_filter,
            self.index,
            self.config.workspace,
        )
        run = self.harness.run(goal, verify=verify)
        matches: QueryMatches | None = None
        if run.completed:
            matches = read_query_matches(
                self.config.workspace,
                query,
                k=k,
                category_filter=category_filter,
            )
        return ItemQueryResult(run=run, matches=matches)
