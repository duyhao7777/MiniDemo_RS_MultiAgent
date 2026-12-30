"""Pydantic contracts (extra='forbid') for the Interpreter Agent Harness."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

IntentType = Literal[
    "recommend",
    "compare",
    "ask_detail",
    "feedback",
    "clarify",
    "chitchat",
    "out_of_scope",
]

LanguageCode = Literal["vi", "en"]

SentimentType = Literal["positive", "negative", "neutral", "mixed"]

RoutingHint = Literal[
    "user_agent",
    "item_agent",
    "domain_agent",
    "searcher",
    "tools",
    "feedback_agent",
    "goal_planner",
]

FilterOperator = Literal[
    "eq",
    "neq",
    "gt",
    "gte",
    "lt",
    "lte",
    "contains",
    "excludes",
]


class TerminationReason(str, Enum):
    """Explicit stop reasons matching the shared Agent Harness convention."""

    COMPLETED = "completed"
    SHORT_CIRCUITED = "short_circuited"
    MAX_STEPS = "max_steps"
    BUDGET_EXHAUSTED = "budget_exhausted"
    STUCK = "stuck"
    FALLBACK = "fallback"
    ERROR = "error"


class ChatMessage(BaseModel):
    """Single message in the conversation history."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant", "system"]
    content: str


class DomainContext(BaseModel):
    """Domain metadata injected by Manager/app so Interpreter stays domain-agnostic."""

    model_config = ConfigDict(extra="forbid")

    domain_name: str = "general_ecommerce"
    domain_description: str = (
        "Trợ lý gợi ý sản phẩm. Thiết kế tổng quát để dễ dàng đổi ngành hàng "
        "(mỹ phẩm/chăm sóc cá nhân, điện tử, sách, thời trang...)."
    )
    known_categories: list[str] = Field(default_factory=list)
    known_attributes: list[str] = Field(default_factory=list)
    catalog_language: LanguageCode = "vi"
    default_currency: Optional[str] = "VND"
    default_top_k: int = Field(default=5, ge=1)
    max_top_k: int = Field(default=10, ge=1)


# Synced directly with Cuong's real catalog in data/items.csv (250 Vietnamese products, P001-P250)
ALL_BEAUTY_DOMAIN = DomainContext(
    domain_name="all_beauty",
    domain_description=(
        "Sản phẩm làm đẹp & chăm sóc cá nhân (data/items.csv, 250 sản phẩm tiếng Việt, "
        "giá theo VND, 6 danh mục chuẩn)."
    ),
    known_categories=[
        "Skin Care",
        "Hair Care",
        "Makeup",
        "Fragrance",
        "Personal Care",
        "Nail Care",
    ],
    known_attributes=[
        "loại da",
        "loại tóc",
        "không mùi",
        "thuần chay",
        "không thử nghiệm động vật",
        "không paraben",
        "không silicone",
        "spf",
        "dung tích",
        "thành phần",
        "mùi hương",
    ],
    catalog_language="vi",
    default_currency="VND",
    default_top_k=5,
    max_top_k=10,
)


class CustomFilter(BaseModel):
    """Flexible key-operator-value filter for domain-specific attributes."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(description="Tên thuộc tính, ví dụ 'loai_da', 'loai_toc', 'ram'.")
    operator: FilterOperator = Field(
        default="eq",
        description="Toán tử so sánh áp dụng lên metadata của catalog.",
    )
    value: str = Field(description="Giá trị mục tiêu dưới dạng chuỗi.")


class QueryFilters(BaseModel):
    """Structured constraints extracted from the user request."""

    model_config = ConfigDict(extra="forbid")

    category: Optional[str] = None
    brand: Optional[str] = None
    price_min: Optional[float] = None
    price_max: Optional[float] = None
    currency: Optional[str] = None
    min_rating: Optional[float] = None
    include_features: list[str] = Field(default_factory=list)
    exclude_features: list[str] = Field(default_factory=list)
    target_audience: Optional[str] = None
    use_case: Optional[str] = None
    custom_filters: list[CustomFilter] = Field(default_factory=list)
    top_k: Optional[int] = None

    def to_compact_dict(self) -> dict[str, Any]:
        """Return only populated filters for logging or downstream retrieval."""
        data = self.model_dump(exclude_none=True)
        for list_key in ("include_features", "exclude_features", "custom_filters"):
            if not data.get(list_key):
                data.pop(list_key, None)
        return data


class FeedbackSignal(BaseModel):
    """Structured preference/feedback extracted for Manager -> Feedback Agent."""

    model_config = ConfigDict(extra="forbid")

    sentiment: SentimentType = "neutral"
    target_item_ids: list[str] = Field(default_factory=list)
    target_item_names: list[str] = Field(default_factory=list)
    liked_aspects: list[str] = Field(default_factory=list)
    disliked_aspects: list[str] = Field(default_factory=list)
    reason: Optional[str] = None
    action_hint: Literal[
        "update_profile",
        "avoid_similar",
        "prefer_similar",
        "record_rating",
        "none",
    ] = "none"


class ReferenceResolution(BaseModel):
    """Coreference resolution across prior turns and shown recommendations."""

    model_config = ConfigDict(extra="forbid")

    is_followup: bool = False
    resolved_item_ids: list[str] = Field(default_factory=list)
    resolved_item_names: list[str] = Field(default_factory=list)
    carried_constraints_summary: Optional[str] = None


class InterpretedRequest(BaseModel):
    """Normalized request produced by Interpreter and consumed by Manager."""

    model_config = ConfigDict(extra="forbid")

    raw_query: str = Field(description="Original unmodified user message.")
    intent: IntentType = Field(description="Primary intent of the user turn.")
    language: LanguageCode = Field(description="Language of the user's message: 'vi' or 'en'.")
    search_query: str = Field(
        description=(
            "Clean retrieval query in the catalog language (defaults to 'vi'). "
            "Empty string only for chitchat/out_of_scope/clarify."
        )
    )
    rewritten_query: str = Field(
        description="Standalone resolved user request written in the user's language."
    )
    filters: QueryFilters = Field(default_factory=QueryFilters)
    feedback_signal: Optional[FeedbackSignal] = None
    references: ReferenceResolution = Field(default_factory=ReferenceResolution)
    needs_clarification: bool = False
    clarifying_questions: list[str] = Field(default_factory=list)
    routing_hints: list[RoutingHint] = Field(default_factory=list)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    reasoning_summary: str = Field(
        default="",
        description="Brief 1-sentence rationale in the user's language for Manager/Reflector.",
    )
    used_fallback: bool = False
    fallback_reason: Optional[str] = None

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp_confidence(cls, value: Any) -> float:
        if value is None:
            return 0.8
        return max(0.0, min(1.0, float(value)))


class InterpreterInput(BaseModel):
    """Input envelope passed into InterpreterAgent.run()."""

    model_config = ConfigDict(extra="forbid")

    user_message: str
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    chat_history: list[ChatMessage] = Field(default_factory=list)
    last_recommended_items: list[dict[str, Any]] = Field(default_factory=list)
    domain_context: DomainContext = Field(default_factory=DomainContext)


class RunInfo(BaseModel):
    """Execution telemetry matching AgentHarness conventions (agents/item/schemas.py)."""

    model_config = ConfigDict(extra="forbid")

    reason: TerminationReason
    detail: str = ""
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    verify_failures: int = 0
    elapsed_s: float = 0.0
    trace_path: str = ""
    run_id: str = ""

    @property
    def completed(self) -> bool:
        return self.reason in (
            TerminationReason.COMPLETED,
            TerminationReason.SHORT_CIRCUITED,
        )


class InterpreterResult(BaseModel):
    """Full harness envelope combining run telemetry with InterpretedRequest."""

    model_config = ConfigDict(extra="forbid")

    run: RunInfo
    request: InterpretedRequest

    @property
    def completed(self) -> bool:
        return self.run.completed
