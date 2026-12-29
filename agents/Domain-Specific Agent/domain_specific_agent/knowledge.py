"""Domain-independent Configuration & Knowledge Loader with strict validation."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

from .schemas import CORE_SUPPORTED_MODES, CandidateItem, DomainConfig, DomainRule

DOMAINS_ROOT = Path(__file__).parent / "domains"
DEFAULT_DOMAIN_DIR = DOMAINS_ROOT / "all_beauty"


def normalize_text(text: str) -> str:
    """Lowercase, normalize hyphens/punctuation to spaces, collapse whitespace."""
    return " ".join(re.findall(r"[^\W_]+", str(text).casefold(), re.UNICODE))


def contains_phrase(normalized_text: str, phrase: str) -> bool:
    """Word-boundary phrase match on normalized text."""
    norm_phrase = normalize_text(phrase)
    return bool(norm_phrase) and f" {norm_phrase} " in f" {normalized_text} "


@dataclass(frozen=True)
class ScoringPolicy:
    max_adjustment: float = 0.15
    product_type_bonus: float = 0.08
    product_type_mismatch_penalty: float = 0.25
    conflict_penalty_weight: float = 0.15
    required_bonus_multiplier: float = 1.0
    preferred_bonus_multiplier: float = 0.8


@dataclass(frozen=True)
class ProductTypeEntry:
    id: str
    category: str
    aliases: tuple[str, ...]


def resolve_domain_path(domain: str | Path) -> Path:
    """Resolve either a registered domain name (e.g. 'all_beauty') or a filesystem path."""
    candidate = Path(domain)
    if candidate.exists():
        return candidate
    named_dir = DOMAINS_ROOT / str(domain)
    if named_dir.is_dir():
        return named_dir
    named_json = DOMAINS_ROOT / f"{domain}.json"
    if named_json.is_file():
        return named_json
    raise FileNotFoundError(
        f"Domain '{domain}' not found as a path or inside {DOMAINS_ROOT}."
    )


class DomainKnowledge:
    """Generic validated loader for domain.json, taxonomy.json, rules.json, scoring.json."""

    def __init__(self, domain: str | Path = DEFAULT_DOMAIN_DIR):
        path = resolve_domain_path(domain)
        if path.is_dir():
            domain_file = path / "domain.json"
            rules_file = path / "rules.json"
            taxonomy_file = path / "taxonomy.json"
            scoring_file = path / "scoring.json"
            if not rules_file.exists():
                raise FileNotFoundError(f"Missing rules.json in domain directory: {path}")
            is_legacy = False
        else:
            domain_file = None
            rules_file = path
            taxonomy_file = None
            scoring_file = None
            is_legacy = True

        raw_rules = json.loads(rules_file.read_text(encoding="utf-8-sig"))
        if not isinstance(raw_rules, dict) or "rules" not in raw_rules:
            raise ValueError(f"Invalid rules configuration in {rules_file}")

        if domain_file is not None and domain_file.exists():
            raw_domain = json.loads(domain_file.read_text(encoding="utf-8-sig"))
            domain_id = str(raw_domain.get("domain_id") or "").strip()
            if not domain_id:
                raise ValueError("domain.json missing required 'domain_id'")
            supported = tuple(raw_domain.get("supported_modes") or CORE_SUPPORTED_MODES)
            if not supported:
                raise ValueError("domain.json supported_modes cannot be empty")
            self.config = DomainConfig(
                domain_id=domain_id,
                display_name=str(raw_domain.get("display_name") or domain_id).strip(),
                version=str(raw_domain.get("version") or "1.0").strip(),
                strategy=str(raw_domain.get("strategy") or "default").strip(),
                description=str(raw_domain.get("description") or "").strip(),
                supported_modes=supported,
                default_comparison_attributes=tuple(
                    raw_domain.get("default_comparison_attributes") or ()
                ),
                safety_policy=str(raw_domain.get("safety_policy") or "").strip(),
                unsupported_hints=tuple(raw_domain.get("unsupported_hints") or ()),
            )
        else:
            domain_id = str(raw_rules.get("domain_id") or raw_rules.get("domain") or "").strip()
            if not domain_id:
                raise ValueError("Missing domain / domain_id in rules file")
            self.config = DomainConfig(
                domain_id=domain_id,
                display_name=domain_id,
                version=str(raw_rules.get("version") or "1.0").strip(),
                strategy="default",
                supported_modes=CORE_SUPPORTED_MODES,
            )

        self.domain: str = self.config.domain_id
        self.version: str = self.config.version
        self.max_adjustment: float = float(raw_rules.get("max_adjustment", 0.15))
        if not math.isfinite(self.max_adjustment) or not 0.0 <= self.max_adjustment <= 1.0:
            raise ValueError("max_adjustment must be in [0, 1]")

        rules_list: list[DomainRule] = []
        for r in raw_rules["rules"]:
            if not isinstance(r, dict):
                raise ValueError("Each rule must be a JSON object")
            weight = float(r.get("default_weight", 1.0))
            if not math.isfinite(weight) or weight <= 0.0:
                raise ValueError(f"Invalid default_weight for rule {r.get('id')!r}: must be > 0")
            rid = str(r.get("id") or "").strip()
            rule = DomainRule(
                id=rid,
                label=str(r.get("label") or rid).strip(),
                query=tuple(r.get("query_aliases") or r.get("query") or ()),
                evidence=tuple(r.get("positive_evidence") or r.get("evidence") or ()),
                conflict=tuple(r.get("negative_evidence") or r.get("conflict") or ()),
                categories=tuple(r.get("applicable_categories") or r.get("categories") or ()),
                description=str(r.get("description") or "").strip(),
                attribute_type=str(r.get("attribute_type") or "property").strip(),
                applicable_product_types=tuple(r.get("applicable_product_types") or ()),
                false_positive_patterns=tuple(r.get("false_positive_patterns") or ()),
                default_weight=weight,
                is_absence_rule=bool(r.get("is_absence_rule", rid.endswith("_free"))),
            )
            if not rule.id or not rule.query or not rule.evidence:
                raise ValueError("Every rule needs id, query, evidence")
            rules_list.append(rule)

        self.rules: tuple[DomainRule, ...] = tuple(rules_list)
        if len({r.id for r in self.rules}) != len(self.rules):
            raise ValueError("Duplicate domain rule ids")
        self.rules_by_id: dict[str, DomainRule] = {r.id: r for r in self.rules}

        # Load & validate taxonomy (only if present in the same domain directory)
        self.category_aliases: dict[str, tuple[str, ...]] = {}
        self.product_types: tuple[ProductTypeEntry, ...] = ()
        if not is_legacy and taxonomy_file is not None and taxonomy_file.exists():
            tax = json.loads(taxonomy_file.read_text(encoding="utf-8-sig"))
            raw_cats = tax.get("categories")
            if raw_cats is not None and not isinstance(raw_cats, dict):
                raise ValueError("taxonomy.json 'categories' must be an object")
            self.category_aliases = {
                str(cat): tuple(aliases) for cat, aliases in (raw_cats or {}).items()
            }
            raw_pts = tax.get("product_types", [])
            if not isinstance(raw_pts, list):
                raise ValueError("taxonomy.json 'product_types' must be a list")
            pts: list[ProductTypeEntry] = []
            for pt in raw_pts:
                if not isinstance(pt, dict) or not pt.get("id") or not pt.get("aliases"):
                    raise ValueError("Invalid product_type entry in taxonomy.json")
                pts.append(
                    ProductTypeEntry(
                        id=str(pt["id"]).strip(),
                        category=str(pt.get("category") or "").strip(),
                        aliases=tuple(pt["aliases"]),
                    )
                )
            if len({p.id for p in pts}) != len(pts):
                raise ValueError("Duplicate product_type ids in taxonomy.json")
            self.product_types = tuple(pts)
        self.product_types_by_id: dict[str, ProductTypeEntry] = {
            pt.id: pt for pt in self.product_types
        }

        # Load & validate scoring configuration
        if not is_legacy and scoring_file is not None and scoring_file.exists():
            sc = json.loads(scoring_file.read_text(encoding="utf-8-sig"))
            max_adj = float(sc.get("max_adjustment", self.max_adjustment))
            if not math.isfinite(max_adj) or not 0.0 <= max_adj <= 1.0:
                raise ValueError("scoring.json max_adjustment must be in [0, 1]")
            self.scoring_policy = ScoringPolicy(
                max_adjustment=max_adj,
                product_type_bonus=float(sc.get("product_type_bonus", 0.08)),
                product_type_mismatch_penalty=float(
                    sc.get("product_type_mismatch_penalty", 0.25)
                ),
                conflict_penalty_weight=float(sc.get("conflict_penalty_weight", 0.15)),
                required_bonus_multiplier=float(sc.get("required_bonus_multiplier", 1.0)),
                preferred_bonus_multiplier=float(sc.get("preferred_bonus_multiplier", 0.8)),
            )
            self.max_adjustment = max_adj
        else:
            self.scoring_policy = ScoringPolicy(max_adjustment=self.max_adjustment)

    def normalize_category(self, raw_category: str) -> str:
        norm = normalize_text(raw_category)
        if not norm:
            return ""
        for canonical, aliases in self.category_aliases.items():
            if norm == normalize_text(canonical) or any(
                norm == normalize_text(a) for a in aliases
            ):
                return canonical
        return raw_category.strip()

    def normalize_product_type(self, raw_type: str) -> str:
        norm = normalize_text(raw_type)
        if not norm:
            return ""
        for pt in self.product_types:
            if norm == normalize_text(pt.id) or any(
                norm == normalize_text(a) for a in pt.aliases
            ):
                return pt.id
        return norm.replace(" ", "_")

    def detect_product_type(self, item: CandidateItem) -> str:
        """Detect canonical product_type from explicit field, title, then description."""
        if item.product_type:
            return self.normalize_product_type(item.product_type)
        if not self.product_types:
            return ""

        title_norm = normalize_text(item.title)
        desc_norm = normalize_text(item.description)
        candidates: list[tuple[int, int, str]] = []
        for pt in self.product_types:
            for alias in pt.aliases:
                alias_norm = normalize_text(alias)
                if contains_phrase(title_norm, alias_norm):
                    candidates.append((2, len(alias_norm), pt.id))
                elif contains_phrase(desc_norm, alias_norm):
                    candidates.append((1, len(alias_norm), pt.id))
        if not candidates:
            return ""
        candidates.sort(key=lambda x: (-x[0], -x[1], x[2]))
        return candidates[0][2]

    def extract_query_product_types(self, query_text: str) -> tuple[str, ...]:
        norm = normalize_text(query_text)
        found: list[tuple[int, str]] = []
        for pt in self.product_types:
            for alias in pt.aliases:
                alias_norm = normalize_text(alias)
                if contains_phrase(norm, alias_norm):
                    idx = f" {norm} ".find(f" {alias_norm} ")
                    found.append((idx, pt.id))
                    break
        found.sort(key=lambda x: x[0])
        ordered: list[str] = []
        for _, pt_id in found:
            if pt_id not in ordered:
                ordered.append(pt_id)
        return tuple(ordered)

    def extract_query_categories(self, query_text: str) -> tuple[str, ...]:
        norm = normalize_text(query_text)
        matched: list[str] = []
        for canonical, aliases in self.category_aliases.items():
            if contains_phrase(norm, canonical) or any(
                contains_phrase(norm, a) for a in aliases
            ):
                matched.append(canonical)
        return tuple(matched)

