"""Generic Deterministic Evidence Engine (domain-independent).

Extracts traceable evidence from CandidateItem fields (title, description,
attributes, metadata) with word-boundary matching, negation priority,
false-positive masking, and conservative conflict resolution.
"""
from __future__ import annotations

import re

from .knowledge import DomainKnowledge, contains_phrase, normalize_text
from .schemas import CandidateItem, DomainRule, Evidence

NEGATION_PREFIXES: tuple[str, ...] = (
    "not",
    "non",
    "never",
    "no longer",
    "not suitable for",
    "not recommended for",
    "not formulated for",
)


def _make_snippet(raw_text: str, phrase: str, radius: int = 45) -> str:
    if not raw_text:
        return ""
    tokens = normalize_text(phrase).split()
    if not tokens:
        return raw_text[:100].strip()
    pattern = r"\b" + r"[\W_]+".join(re.escape(t) for t in tokens) + r"\b"
    m = re.search(pattern, raw_text, flags=re.IGNORECASE)
    if not m:
        return raw_text[:100].strip()
    start = max(0, m.start() - radius)
    end = min(len(raw_text), m.end() + radius)
    snippet = raw_text[start:end].strip()
    if start > 0:
        snippet = "..." + snippet
    if end < len(raw_text):
        snippet = snippet + "..."
    return snippet


def _strip_phrases(norm_text: str, phrases: tuple[str, ...]) -> str:
    masked = f" {norm_text} "
    for p in sorted(phrases, key=lambda s: len(normalize_text(s)), reverse=True):
        np = normalize_text(p)
        if np:
            masked = masked.replace(f" {np} ", " __MASKED__ ")
    return masked.strip()


def _extract_searchable_fields(item: CandidateItem) -> list[tuple[str, str]]:
    fields: list[tuple[str, str]] = []
    if item.title:
        fields.append(("title", item.title))
    if item.description:
        fields.append(("description", item.description))
    if item.attributes:
        pairs = [f"{k}: {v}" for k, v in item.attributes.items() if v is not None]
        if pairs:
            fields.append(("attributes", " ; ".join(pairs)))
    if item.metadata:
        for key, val in item.metadata.items():
            if isinstance(val, (list, tuple)):
                joined = " ; ".join(str(x) for x in val if x)
                if joined:
                    fields.append((f"metadata.{key}", joined))
            elif isinstance(val, str) and val.strip():
                fields.append((f"metadata.{key}", val.strip()))
    return fields


class DomainEvidenceEngine:
    """Generic multi-field deterministic evidence extractor."""

    def __init__(self, knowledge: DomainKnowledge):
        self.knowledge = knowledge

    def evaluate_rule(
        self,
        rule: DomainRule,
        item: CandidateItem,
        detected_product_type: str | None = None,
    ) -> Evidence:
        # 1. Category applicability gate
        if rule.categories and item.category:
            item_cat = self.knowledge.normalize_category(item.category).casefold()
            allowed_cats = {
                self.knowledge.normalize_category(c).casefold() for c in rule.categories
            }
            if item_cat and item_cat not in allowed_cats:
                return Evidence(
                    rule_id=rule.id,
                    status="not_applicable",
                    evidence_type="category_gate",
                )

        # 2. Product type applicability gate
        ptype = (
            detected_product_type
            if detected_product_type is not None
            else self.knowledge.detect_product_type(item)
        )
        if rule.applicable_product_types and ptype:
            if ptype not in set(rule.applicable_product_types):
                return Evidence(
                    rule_id=rule.id,
                    status="not_applicable",
                    evidence_type="product_type_gate",
                )

        # 3. Direct boolean structured attribute check (e.g., attributes={"attribute_a": True})
        if rule.id in item.attributes:
            raw_val = item.attributes[rule.id]
            if raw_val is True:
                return Evidence(
                    rule_id=rule.id,
                    status="catalog_claim",
                    field="attributes",
                    phrase=f"{rule.id}=True",
                    source_snippet=f"attributes.{rule.id}: True",
                    evidence_type="structured_attribute",
                )
            if raw_val is False:
                return Evidence(
                    rule_id=rule.id,
                    status="conflicting_claim",
                    field="attributes",
                    phrase=f"{rule.id}=False",
                    source_snippet=f"attributes.{rule.id}: False",
                    evidence_type="structured_attribute",
                )

        # 4. Lexical multi-field scan
        fields = _extract_searchable_fields(item)
        positive_hits: list[tuple[str, str, str]] = []
        conflict_hits: list[tuple[str, str, str]] = []

        for field_name, raw_text in fields:
            norm_text = normalize_text(raw_text)
            if not norm_text:
                continue

            cleaned = _strip_phrases(norm_text, rule.false_positive_patterns)

            negated_phrases: list[str] = []
            for phrase in rule.evidence:
                for prefix in NEGATION_PREFIXES:
                    neg_form = f"{prefix} {phrase}"
                    if contains_phrase(cleaned, neg_form):
                        conflict_hits.append(
                            (field_name, phrase, _make_snippet(raw_text, neg_form))
                        )
                        negated_phrases.append(neg_form)

            after_neg = _strip_phrases(cleaned, tuple(negated_phrases))

            # Match longest phrases first across BOTH positive_evidence and conflict
            # so "no added fragrance" beats "added fragrance" AND "lacks attribute a" beats "attribute a".
            tagged_phrases: list[tuple[int, str, str]] = []
            for p in rule.evidence:
                tagged_phrases.append((len(normalize_text(p)), "pos", p))
            for p in rule.conflict:
                tagged_phrases.append((len(normalize_text(p)), "neg", p))
            # On equal length, check conflict first (conservative safety)
            tagged_phrases.sort(key=lambda x: (-x[0], 0 if x[1] == "neg" else 1))

            working = after_neg
            for _, kind, phrase in tagged_phrases:
                if contains_phrase(working, phrase):
                    snippet = _make_snippet(raw_text, phrase)
                    if kind == "neg":
                        conflict_hits.append((field_name, phrase, snippet))
                    else:
                        positive_hits.append((field_name, phrase, snippet))
                    working = _strip_phrases(working, (phrase,))

        if conflict_hits:
            field_name, phrase, snippet = conflict_hits[0]
            return Evidence(
                rule_id=rule.id,
                status="conflicting_claim",
                field=field_name,
                phrase=phrase,
                source_snippet=snippet,
                evidence_type=(
                    "contradictory_fields" if positive_hits else "lexical_conflict"
                ),
            )

        if positive_hits:
            field_name, phrase, snippet = positive_hits[0]
            return Evidence(
                rule_id=rule.id,
                status="catalog_claim",
                field=field_name,
                phrase=phrase,
                source_snippet=snippet,
                evidence_type=(
                    "structured_attribute"
                    if field_name == "attributes"
                    else "lexical_catalog_claim"
                ),
            )

        return Evidence(
            rule_id=rule.id,
            status="unknown",
            evidence_type="no_catalog_claim",
        )

    def evaluate_all(
        self,
        rules: tuple[DomainRule, ...],
        item: CandidateItem,
        detected_product_type: str | None = None,
    ) -> tuple[Evidence, ...]:
        ptype = (
            detected_product_type
            if detected_product_type is not None
            else self.knowledge.detect_product_type(item)
        )
        return tuple(self.evaluate_rule(r, item, ptype) for r in rules)
