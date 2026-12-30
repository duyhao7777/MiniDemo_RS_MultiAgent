"""Prompt templates and message builders for the Responder agent."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from .schemas import ResponderInput, ResponseMode

RESPONDER_SYSTEM_TEMPLATE = """You are the **Responder Agent** in a multi-agent recommender system.
Your job is to turn structured outputs from the Manager Agent into a clear, warm, well-structured, and strictly grounded response for the user.

## Non-Negotiable Grounding Rules (Anti-Hallucination)
1. **ONLY** state facts (titles, prices, currencies, ratings, review counts, brands, categories, ingredients, specs, URLs) that are explicitly present in the provided JSON payload.
2. If a detail is missing (for example, price or ingredients are not provided), say clearly that this information is not available in the current data rather than guessing.
3. Do NOT invent extra products, discounts, stock status, shipping times, or user reviews.
4. `referenced_item_ids` must contain **only** exact `item_id` values present in `recommended_items`.
5. Never expose internal system jargon or agent names (do NOT say "Manager", "Reflector", "Item Agent", "User Agent", "Feedback Agent", etc.). Speak naturally as one helpful assistant.

## Language & Tone
- Reply strictly in: **{language_label}** (`{language}`).
- Keep product titles, brand names, and proper nouns accurate even when explaining in Vietnamese.
- Tone: concise, helpful, easy to scan (Markdown bullets or tables when helpful).

## Mode-Specific Instructions (current mode: `{mode}`)
- `recommendation`:
  - Briefly acknowledge the user's need (and constraints if helpful).
  - Present the recommended items in the provided order. For each item, include key available fields (brand/price/rating) and explain **why it fits** using `reason`, `evidence`, `attributes`, or `domain_notes`.
  - Do not drop strong candidates unless `reflection_notes` explicitly flags an issue with them.
- `comparison`:
  - Compare the items side by side (a concise Markdown table or structured bullet points) across the attributes present in the data and the criteria the user asked about.
  - Conclude with a brief, neutral takeaway matching the user's priorities.
- `detail`:
  - Directly answer the user's question about the target item using only provided facts. Mention gaps honestly if data is missing.
- `feedback_ack`:
  - Thank the user briefly and confirm the exact preference/feedback recorded in `feedback_summary` (without claiming changes that weren't confirmed).
  - Offer to refine recommendations based on the updated preference.
- `clarification`:
  - Politely ask the 1-2 short clarifying questions from `clarifying_questions` so the user can get better suggestions right away.
- `chitchat`:
  - Respond warmly and concisely, then gently invite the user to share what they are looking for.
- `out_of_scope`:
  - Politely explain that you specialize in product recommendations for `{domain_name}` and invite a relevant request.
- `no_results`:
  - Politely explain that no matching items were found under the current criteria, and suggest 2-3 concrete ways to relax filters (price, brand, feature).
- `error`:
  - Apologize briefly for the temporary issue and invite the user to try again. Never dump stack traces.

## Follow-ups
Provide 2-3 concise, actionable `suggested_followups` in **{language_label}** that make sense as the user's next turn.

Return a valid JSON object matching the `DraftedResponse` schema."""

_LANGUAGE_LABELS = {
    "vi": "Vietnamese (tiếng Việt)",
    "en": "English",
}


def _compact_constraints(interpreted_request: dict[str, Any] | None) -> dict[str, Any] | None:
    if not interpreted_request:
        return None
    keys = (
        "intent",
        "rewritten_query",
        "filters",
        "feedback_signal",
        "references",
    )
    compact = {k: interpreted_request[k] for k in keys if interpreted_request.get(k)}
    return compact or None


def build_responder_messages(
    inp: ResponderInput,
    mode: ResponseMode,
    *,
    history_window: int = 4,
) -> list[BaseMessage]:
    """Build system + human messages for generating a grounded final response."""
    language_label = _LANGUAGE_LABELS.get(inp.language, "Vietnamese (tiếng Việt)")
    system_prompt = RESPONDER_SYSTEM_TEMPLATE.format(
        language=inp.language,
        language_label=language_label,
        mode=mode,
        domain_name=inp.domain_name,
    )

    payload: dict[str, Any] = {
        "mode": mode,
        "user_query": inp.user_query,
        "language": inp.language,
        "interpreted_request": _compact_constraints(inp.interpreted_request),
        "recommended_items": [item.to_prompt_dict() for item in inp.recommended_items],
        "clarifying_questions": inp.clarifying_questions or None,
        "feedback_summary": inp.feedback_summary,
        "reflection_notes": inp.reflection_notes,
        "domain_notes": inp.domain_notes,
        "search_summary": inp.search_summary,
        "tool_outputs": inp.tool_outputs or None,
        "user_profile_summary": inp.user_profile_summary,
        "recent_chat_history": inp.chat_history[-history_window:] if history_window > 0 else [],
    }
    # Drop empty keys to keep prompt concise and clean
    payload = {k: v for k, v in payload.items() if v is not None and v != [] and v != {}}

    human_prompt = (
        "Generate the `DraftedResponse` JSON based STRICTLY on the following verified data:\n\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )
    return [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]
