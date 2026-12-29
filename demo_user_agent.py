"""Interactive terminal demo for the domain-agnostic Hybrid User Agent.

Features:
1. Switch between two distinct domains: E-commerce and Movies (proving domain-agnosticism).
2. Simulate Manager Agent requests (`UserAgentRequest`) for both Warm Users and Cold-Start Users.
3. Simulate Feedback Agent events (`FeedbackEvent`) updating SQLite + ChromaDB dynamically,
   then immediately re-run the User Agent to inspect the updated vector, constraints, and memory.
4. Automatically uses resilient live `ChatOpenAI` (with retry 2s -> 4s, `LLM_FALLBACK_MODELS`,
   and safe automatic fallback to Offline Demo Mode) when `OPENAI_API_KEY` is configured in `.env`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

from agents.user_agent import (
    FeedbackEvent,
    OfflineDemoLLM,
    UserAgentRequest,
    UserAgentResponse,
    UserKnowledgeBase,
    resolve_candidate_models,
    run_user_agent,
    update_user_feedback,
)
from data.mock_user_data import get_sample_users, seed_domain_data

DEMO_STORAGE_ROOT = Path("data/demo_store")


def _print_banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


def _print_response(resp: UserAgentResponse) -> None:
    _print_banner(f"UserAgentResponse | user_id={resp.user_id} | request_id={resp.request_id}")
    print(f"Cold-Start Status      : {resp.is_cold_start}")
    print(f"Termination Reason     : {resp.termination_reason}")
    print(f"Token Usage            : {resp.token_usage}")
    print(f"Profile Summary        : {resp.profile_summary}")
    print(f"Long-Term Preferences  : {resp.long_term_preferences}")
    print(f"Short-Term Preferences : {resp.short_term_preferences}")
    print(f"Negative Preferences   : {resp.negative_preferences}")
    print(f"Hard Constraints       : {resp.hard_constraints}")
    print(f"Top Keywords           : {resp.top_keywords}")

    top_vec = list(resp.user_vector.items())[:10]
    print(f"User Vector (top 10)   : {dict(top_vec)}")

    print("Episodic Notes         :")
    if resp.episodic_notes:
        for idx, note in enumerate(resp.episodic_notes, 1):
            print(f"   {idx}. {note}")
    else:
        print("   (none)")

    print("Reasoning Trace        :")
    for step in resp.reasoning_trace:
        print(f"   - {step}")
    print("=" * 72)


def _init_domain_kb(domain: str) -> UserKnowledgeBase:
    domain_dir = DEMO_STORAGE_ROOT / domain
    kb = UserKnowledgeBase(
        db_path=domain_dir / f"{domain}_users.db",
        chroma_path=domain_dir / "chroma_store",
        collection_name=f"episodic_{domain}",
    )
    summary = seed_domain_data(kb, domain, reset=True)
    print(
        f"\n[OK] Seeded '{domain}' dataset: {len(summary['users'])} users, "
        f"{summary['interactions_seeded']} interactions, "
        f"{summary['episodic_notes_seeded']} episodic notes."
    )
    return kb


def _resolve_demo_llm() -> tuple[Any, str]:
    load_dotenv(override=False)
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    candidates = resolve_candidate_models()

    if api_key and api_key != "your_api_key_here":
        provider = base_url if base_url else "OpenAI Default"
        models_str = " -> ".join(candidates)
        # Pass llm=None so run_user_agent uses ResilientLLMRouter (retry + model failover + offline fallback)
        return None, f"LIVE LLM ({models_str} @ {provider})"

    print(
        "\n[Notice] OPENAI_API_KEY is not configured in `.env`.\n"
        "         Running in OFFLINE DEMO MODE (heuristic tool-calling LLM) so you can still\n"
        "         test LangGraph, SQLite, ChromaDB, and Content-Based TF-IDF + Time-Decay.\n"
        "         Set OPENAI_API_KEY in `.env` (see `.env.example`) to switch to live ChatOpenAI."
    )
    return OfflineDemoLLM(), "OFFLINE DEMO MODE (Heuristic Mock LLM)"


def _choose_domain() -> str:
    while True:
        print("\nChoose a domain dataset:")
        print("  1) E-commerce (2 Warm Users + 1 Cold-Start User)")
        print("  2) Movies     (2 Warm Users + 1 Cold-Start User)")
        choice = input("Select [1/2]: ").strip()
        if choice == "1":
            return "ecommerce"
        if choice == "2":
            return "movies"
        print("Invalid choice. Please enter 1 or 2.")


def _choose_user(domain: str) -> dict[str, str]:
    users = get_sample_users(domain)
    print(f"\nAvailable users in '{domain}':")
    for idx, u in enumerate(users, 1):
        print(f"  {idx}) {u['user_id']} - {u['display_name']}")
    while True:
        raw = input(f"Select user [1-{len(users)}]: ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(users):
            return users[int(raw) - 1]
        print("Invalid selection.")


def _simulate_manager_request(
    domain: str,
    kb: UserKnowledgeBase,
    llm: Any,
    selected_user: Optional[dict[str, str]] = None,
) -> None:
    user = selected_user or _choose_user(domain)
    default_query = user["sample_query"]
    print(f"\nDefault sample query for {user['user_id']}:")
    print(f"  \"{default_query}\"")
    custom_query = input("Enter query (press Enter to use default): ").strip()
    query = custom_query or default_query

    hist_raw = input("Use interaction history? [Y/n]: ").strip().lower()
    use_history = hist_raw != "n"

    req = UserAgentRequest(
        user_id=user["user_id"],
        session_id=f"demo-{domain}-session",
        query=query,
        use_history=use_history,
    )
    print("\nRunning Hybrid User Agent (LangGraph + SQLite + ChromaDB + TF-IDF Time-Decay)...")
    resp = run_user_agent(req, kb=kb, llm=llm)
    _print_response(resp)


def _simulate_feedback_and_rerun(domain: str, kb: UserKnowledgeBase, llm: Any) -> None:
    user = _choose_user(domain)
    print(f"\nSimulating Feedback Agent update for user '{user['user_id']}':")

    default_item_name = (
        "UltraLight Aluminum Travel Keyboard" if domain == "ecommerce" else "Quantum Paradox"
    )
    default_tags = (
        "portable, lightweight, wireless, silent"
        if domain == "ecommerce"
        else "sci-fi, time-travel, mind-bending, short"
    )
    default_feedback = (
        "Loved the lightweight travel build, battery lasted all week."
        if domain == "ecommerce"
        else "Loved the clever time-travel twists and concise 105-minute pacing."
    )
    default_constraint = (
        "weight <= 400g" if domain == "ecommerce" else "english subtitles required"
    )

    item_name = input(f"Item name [{default_item_name}]: ").strip() or default_item_name
    tags_raw = input(f"Comma-separated item tags [{default_tags}]: ").strip() or default_tags
    item_tags = [t.strip() for t in tags_raw.split(",") if t.strip()]

    while True:
        score_raw = input("Score (1.0 - 5.0) [4.9]: ").strip() or "4.9"
        try:
            score = float(score_raw)
            if 1.0 <= score <= 5.0:
                break
        except ValueError:
            pass
        print("Please enter a valid number between 1.0 and 5.0.")

    feedback_text = input(f"Feedback text [{default_feedback}]: ").strip() or default_feedback
    new_constraint_raw = input(
        f"New hard constraint (type 'none' to skip) [{default_constraint}]: "
    ).strip()
    if new_constraint_raw.lower() == "none":
        new_constraint = None
    else:
        new_constraint = new_constraint_raw or default_constraint

    event = FeedbackEvent(
        user_id=user["user_id"],
        item_id=f"fb_item_{os.urandom(3).hex()}",
        item_name=item_name,
        item_tags=item_tags,
        score=score,
        feedback_text=feedback_text,
        new_constraint=new_constraint,
    )
    update_result = update_user_feedback(event, kb=kb)
    print("\n[OK] Feedback synced to SQLite + ChromaDB:")
    print(json.dumps(update_result, indent=2, ensure_ascii=False))

    rerun = input("\nRe-run User Agent now to verify updated profile & vector? [Y/n]: ").strip().lower()
    if rerun != "n":
        _simulate_manager_request(domain, kb, llm, selected_user=user)


def main() -> None:
    _print_banner("MiniDemo_RS_MultiAgent - Domain-Agnostic Hybrid User Agent Demo")
    llm, mode_label = _resolve_demo_llm()
    print(f"LLM Mode: {mode_label}")

    domain = _choose_domain()
    kb = _init_domain_kb(domain)

    while True:
        print(f"\n--- Active Domain: {domain.upper()} | Mode: {mode_label} ---")
        print("  1) Simulate Manager Agent Request (Warm / Cold-Start User)")
        print("  2) Simulate Feedback Agent Update & Immediately Re-run User Agent")
        print("  3) Switch Domain Dataset (E-commerce <-> Movies)")
        print("  4) Exit")
        action = input("Choose action [1-4]: ").strip()

        if action == "1":
            _simulate_manager_request(domain, kb, llm)
        elif action == "2":
            _simulate_feedback_and_rerun(domain, kb, llm)
        elif action == "3":
            domain = _choose_domain()
            kb = _init_domain_kb(domain)
        elif action == "4":
            print("\nExiting demo. Goodbye!")
            break
        else:
            print("Invalid option. Please choose 1-4.")


if __name__ == "__main__":
    main()
