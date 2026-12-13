"""Structured parser output consumed by Coordinator.

UI sends {user_id, message, top_k}; Hoang's parser returns this query.
Unknown fields stay None/empty, never invented.

TODO(Hao): approve this schema as the parser->Coordinator contract.
TODO(Hoang): match these field names/types; `keywords` is a string.
TODO(Hoang): `category` must be a canonical catalog label.
TODO(Hoang): min_price/max_price are VND ints matching Product.price_vnd.
TODO(Hao/Hoang): define how the parser reports "not understood".
TODO(Hao): decide whether from_dict rejects/logs unknown keys.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PriceConstraints:
    """Optional price range; None means no bound."""

    min_price: int | None = None
    max_price: int | None = None


@dataclass(frozen=True)
class StructuredQuery:
    """Minimal query schema shared by parser -> coordinator -> UI."""

    # TODO(Hao): confirm the final field set before Hoang codes the parser.
    keywords: str = ""
    category: str | None = None
    product_type: str | None = None
    constraints: PriceConstraints = field(default_factory=PriceConstraints)
    seed_product_id: str | None = None

    @classmethod
    def from_dict(cls, data: dict) -> StructuredQuery:
        # Accept partial dicts; missing keys default to None/empty.
        # TODO(Hoang/Hao): validate/coerce min_price and max_price.
        # TODO(Hoang): strip and canonicalize category/product_type/seed_product_id.
        raw_constraints = data.get("constraints") or {}
        if isinstance(raw_constraints, PriceConstraints):
            constraints = raw_constraints
        else:
            constraints = PriceConstraints(
                min_price=raw_constraints.get("min_price"),
                max_price=raw_constraints.get("max_price"),
            )
        return cls(
            keywords=(data.get("keywords") or "").strip(),
            category=(data.get("category") or None),
            product_type=(data.get("product_type") or None),
            constraints=constraints,
            seed_product_id=(data.get("seed_product_id") or None),
        )
