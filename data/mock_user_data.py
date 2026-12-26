"""Domain-agnostic mock dataset initializer for E-commerce and Movies domains.

Each dataset seeds:
- 2 Warm Users with distinct historical interactions across varying timestamps
  (to demonstrate Content-Based Weighted TF-IDF + Time-Decay & positive/negative tags),
  hard constraints, and ChromaDB episodic notes.
- 1 Cold-Start User with 0 historical interactions.

Usage:
    python -m data.mock_user_data --domain ecommerce
    python -m data.mock_user_data --domain movies
    python -m data.mock_user_data --domain all
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from typing import Any

from agents.user_agent.knowledge_base import UserKnowledgeBase, get_default_kb


def _days_ago_iso(days: float, reference: datetime | None = None) -> str:
    now = reference or datetime.now(timezone.utc)
    return (now - timedelta(days=days)).isoformat()


def _build_ecommerce_dataset(reference: datetime | None = None) -> dict[str, Any]:
    return {
        "domain": "ecommerce",
        "description": "E-commerce shopping domain (electronics, home, lifestyle).",
        "users": [
            {
                "user_id": "ecom_warm_1",
                "display_name": "Minh (Warm - Tech Minimalist)",
                "role": "warm",
                "demographics": {"age_group": "25-34", "occupation": "software_engineer", "region": "HCM"},
                "preferences": {
                    "liked": ["minimalist", "wireless", "ergonomic", "quiet"],
                    "disliked": ["cheap-plastic", "rgb-gaming"],
                },
                "constraints": ["budget <= $250", "no wired peripherals"],
                "interactions": [
                    {
                        "item_id": "prod_101",
                        "item_name": "QuietPro Wireless ANC Headphones",
                        "item_tags": ["wireless", "noise-cancelling", "minimalist", "usb-c", "audio"],
                        "action": "purchase",
                        "score": 5.0,
                        "review_text": "Super comfortable and great noise cancellation for remote work.",
                        "timestamp": _days_ago_iso(2, reference),
                    },
                    {
                        "item_id": "prod_102",
                        "item_name": "ErgoSlim Silent Wireless Mouse",
                        "item_tags": ["wireless", "ergonomic", "minimalist", "silent", "usb-c"],
                        "action": "purchase",
                        "score": 4.8,
                        "review_text": "Matte black finish looks sleek and clicks are whisper quiet.",
                        "timestamp": _days_ago_iso(6, reference),
                    },
                    {
                        "item_id": "prod_103",
                        "item_name": "Compact Low-Profile Mechanical Keyboard",
                        "item_tags": ["wireless", "ergonomic", "minimalist", "quiet", "compact"],
                        "action": "rating",
                        "score": 4.6,
                        "review_text": "Love the compact desk footprint and tactile quiet switches.",
                        "timestamp": _days_ago_iso(14, reference),
                    },
                    {
                        "item_id": "prod_104",
                        "item_name": "NeonFlash Wired Gaming Headset",
                        "item_tags": ["wired", "rgb-lighting", "bulky", "cheap-plastic", "gaming"],
                        "action": "return",
                        "score": 1.5,
                        "review_text": "Too flashy, heavy plastic build, and the cable gets tangled.",
                        "timestamp": _days_ago_iso(10, reference),
                    },
                    {
                        "item_id": "prod_105",
                        "item_name": "HyperGlow Wired RGB Mousepad",
                        "item_tags": ["gaming", "rgb-lighting", "wired"],
                        "action": "purchase",
                        "score": 4.2,
                        "review_text": "Bought this long ago for a gaming desk setup.",
                        "timestamp": _days_ago_iso(180, reference),
                    },
                ],
                "episodic_notes": [
                    (
                        "User mentioned preferring matte black minimalist desk accessories with "
                        "quiet switches for open-office and remote work environments.",
                        _days_ago_iso(4, reference),
                    ),
                    (
                        "User returned a bulky wired headset because cables clutter their travel backpack.",
                        _days_ago_iso(9, reference),
                    ),
                ],
            },
            {
                "user_id": "ecom_warm_2",
                "display_name": "Lan (Warm - Eco & Sustainable Home)",
                "role": "warm",
                "demographics": {"age_group": "30-39", "occupation": "architect", "region": "Hanoi"},
                "preferences": {
                    "liked": ["eco-friendly", "organic", "bamboo", "handmade"],
                    "disliked": ["single-use-plastic", "synthetic-fragrance"],
                },
                "constraints": ["eco-friendly materials only", "no synthetic fragrance"],
                "interactions": [
                    {
                        "item_id": "prod_201",
                        "item_name": "Organic Bamboo Kitchen Organizer Set",
                        "item_tags": ["eco-friendly", "bamboo", "sustainable", "minimalist", "home"],
                        "action": "purchase",
                        "score": 5.0,
                        "review_text": "Zero plastic packaging and sturdy natural bamboo.",
                        "timestamp": _days_ago_iso(3, reference),
                    },
                    {
                        "item_id": "prod_202",
                        "item_name": "Unscented Organic Cotton Bedding",
                        "item_tags": ["organic", "eco-friendly", "unscented", "hypoallergenic", "home"],
                        "action": "purchase",
                        "score": 4.9,
                        "review_text": "Breathable fabric and gentle on sensitive skin.",
                        "timestamp": _days_ago_iso(8, reference),
                    },
                    {
                        "item_id": "prod_203",
                        "item_name": "Artisan Ceramic Pour-Over Coffee Dripper",
                        "item_tags": ["handmade", "ceramic", "minimalist", "sustainable", "kitchen"],
                        "action": "purchase",
                        "score": 4.7,
                        "review_text": "Beautiful handmade glaze and plastic-free brewing.",
                        "timestamp": _days_ago_iso(18, reference),
                    },
                    {
                        "item_id": "prod_204",
                        "item_name": "Perfumed Plastic Storage Bins Pack",
                        "item_tags": ["single-use-plastic", "synthetic-fragrance", "disposable", "home"],
                        "action": "return",
                        "score": 1.0,
                        "review_text": "Strong artificial smell and flimsy plastic.",
                        "timestamp": _days_ago_iso(7, reference),
                    },
                ],
                "episodic_notes": [
                    (
                        "User has sensitive skin and explicitly asks for unscented organic fabrics "
                        "and recyclable plastic-free packaging.",
                        _days_ago_iso(5, reference),
                    ),
                    (
                        "User prefers supporting small handmade ceramic and bamboo craft brands.",
                        _days_ago_iso(15, reference),
                    ),
                ],
            },
            {
                "user_id": "ecom_cold_1",
                "display_name": "Nam (Cold-Start - Brand New Shopper)",
                "role": "cold_start",
                "demographics": {"age_group": "18-24", "region": "Da Nang"},
                "preferences": {},
                "constraints": [],
                "interactions": [],
                "episodic_notes": [],
            },
        ],
        "sample_queries": {
            "ecom_warm_1": "I need a portable travel keyboard under $180 for working in cafes.",
            "ecom_warm_2": "Looking for a housewarming gift for my sister, ideally natural kitchenware.",
            "ecom_cold_1": "Suggest a lightweight running shoe under $120 in waterproof fabric, no bright neon colors.",
        },
    }


def _build_movies_dataset(reference: datetime | None = None) -> dict[str, Any]:
    return {
        "domain": "movies",
        "description": "Movies & streaming domain (cinema, series, documentaries).",
        "users": [
            {
                "user_id": "movie_warm_1",
                "display_name": "An (Warm - Sci-Fi & Psychological Thriller Buff)",
                "role": "warm",
                "demographics": {"age_group": "25-34", "viewing_habit": "late_night_solo"},
                "preferences": {
                    "liked": ["sci-fi", "mind-bending", "neo-noir", "thriller"],
                    "disliked": ["slapstick", "rom-com", "musical"],
                },
                "constraints": ["no jump-scare horror", "runtime <= 150 minutes"],
                "interactions": [
                    {
                        "item_id": "mov_101",
                        "item_name": "Chrono Labyrinth",
                        "item_tags": ["sci-fi", "mind-bending", "thriller", "non-linear", "atmospheric"],
                        "action": "watch",
                        "score": 5.0,
                        "review_text": "Brilliant puzzle-box plot and haunting electronic soundtrack.",
                        "timestamp": _days_ago_iso(1, reference),
                    },
                    {
                        "item_id": "mov_102",
                        "item_name": "Neon Rain 2099",
                        "item_tags": ["cyberpunk", "sci-fi", "neo-noir", "dystopian", "atmospheric"],
                        "action": "watch",
                        "score": 4.8,
                        "review_text": "Gorgeous cinematography and thought-provoking AI themes.",
                        "timestamp": _days_ago_iso(5, reference),
                    },
                    {
                        "item_id": "mov_103",
                        "item_name": "The Silent Witness Protocol",
                        "item_tags": ["thriller", "mystery", "psychological", "neo-noir"],
                        "action": "watch",
                        "score": 4.5,
                        "review_text": "Tense pacing without relying on cheap jump scares.",
                        "timestamp": _days_ago_iso(12, reference),
                    },
                    {
                        "item_id": "mov_104",
                        "item_name": "Singing Wedding Disaster",
                        "item_tags": ["rom-com", "slapstick", "musical", "cheesy"],
                        "action": "rating",
                        "score": 1.2,
                        "review_text": "Predictable jokes and way too many musical numbers.",
                        "timestamp": _days_ago_iso(8, reference),
                    },
                    {
                        "item_id": "mov_105",
                        "item_name": "Galactic Heroes Assemble",
                        "item_tags": ["superhero", "action", "blockbuster"],
                        "action": "watch",
                        "score": 4.3,
                        "review_text": "Fun spectacle watched months ago.",
                        "timestamp": _days_ago_iso(190, reference),
                    },
                ],
                "episodic_notes": [
                    (
                        "User loves Christopher Nolan-style non-linear storytelling, cerebral sci-fi, "
                        "and moody synth soundtracks.",
                        _days_ago_iso(3, reference),
                    ),
                    (
                        "User dislikes loud jump-scare horror movies when watching alone late at night.",
                        _days_ago_iso(11, reference),
                    ),
                ],
            },
            {
                "user_id": "movie_warm_2",
                "display_name": "Huy (Warm - Cozy Animation & Slice-of-Life)",
                "role": "warm",
                "demographics": {"age_group": "18-24", "viewing_habit": "weekend_family"},
                "preferences": {
                    "liked": ["animation", "heartwarming", "slice-of-life", "fantasy"],
                    "disliked": ["gore", "slasher", "grimdark"],
                },
                "constraints": ["family-friendly rating (PG/PG-13)", "no extreme violence"],
                "interactions": [
                    {
                        "item_id": "mov_201",
                        "item_name": "The Baker's Flying Cat",
                        "item_tags": ["animation", "heartwarming", "fantasy", "family-friendly", "cozy"],
                        "action": "watch",
                        "score": 5.0,
                        "review_text": "Magical hand-drawn art and comforting story.",
                        "timestamp": _days_ago_iso(2, reference),
                    },
                    {
                        "item_id": "mov_202",
                        "item_name": "Summer Train to Kyoto",
                        "item_tags": ["slice-of-life", "heartwarming", "animation", "coming-of-age", "cozy"],
                        "action": "watch",
                        "score": 4.8,
                        "review_text": "Peaceful, nostalgic, and wonderful to watch with family.",
                        "timestamp": _days_ago_iso(9, reference),
                    },
                    {
                        "item_id": "mov_203",
                        "item_name": "Lanterns of the Valley",
                        "item_tags": ["fantasy", "adventure", "family-friendly", "heartwarming"],
                        "action": "watch",
                        "score": 4.6,
                        "review_text": "Great world-building suitable for all ages.",
                        "timestamp": _days_ago_iso(16, reference),
                    },
                    {
                        "item_id": "mov_204",
                        "item_name": "Blood Alley Chainsaw",
                        "item_tags": ["gore", "slasher", "grimdark", "horror"],
                        "action": "rating",
                        "score": 1.0,
                        "review_text": "Stopped after 10 minutes, far too violent and bleak.",
                        "timestamp": _days_ago_iso(6, reference),
                    },
                ],
                "episodic_notes": [
                    (
                        "User watches weekend movies with their younger sister and prefers gentle, "
                        "Studio Ghibli-inspired animated worlds.",
                        _days_ago_iso(4, reference),
                    ),
                ],
            },
            {
                "user_id": "movie_cold_1",
                "display_name": "Linh (Cold-Start - Brand New Viewer)",
                "role": "cold_start",
                "demographics": {"age_group": "25-34", "viewing_habit": "evening"},
                "preferences": {},
                "constraints": [],
                "interactions": [],
                "episodic_notes": [],
            },
        ],
        "sample_queries": {
            "movie_warm_1": "Recommend a smart mystery sci-fi movie for tonight, ideally under 2 hours with English subtitles.",
            "movie_warm_2": "Want a relaxing animated adventure to watch on Sunday afternoon with family.",
            "movie_cold_1": "Looking for an inspiring sports documentary under 100 minutes, nothing too sad.",
        },
    }


def get_domain_dataset(domain: str, reference: datetime | None = None) -> dict[str, Any]:
    """Return the raw mock dataset definition for 'ecommerce' or 'movies'."""
    key = domain.strip().lower()
    if key == "ecommerce":
        return _build_ecommerce_dataset(reference=reference)
    if key == "movies":
        return _build_movies_dataset(reference=reference)
    raise ValueError(f"Unsupported domain '{domain}'. Expected 'ecommerce' or 'movies'.")


def get_sample_users(domain: str) -> list[dict[str, str]]:
    """Return lightweight metadata about users in a dataset for CLI/demo menus."""
    dataset = get_domain_dataset(domain)
    queries = dataset["sample_queries"]
    return [
        {
            "user_id": u["user_id"],
            "display_name": u["display_name"],
            "role": u["role"],
            "sample_query": queries.get(u["user_id"], ""),
        }
        for u in dataset["users"]
    ]


def seed_domain_data(
    kb: UserKnowledgeBase,
    domain: str,
    *,
    reset: bool = True,
    reference: datetime | None = None,
) -> dict[str, Any]:
    """Populate `kb` (SQLite + ChromaDB) with mock data for the chosen domain."""
    dataset = get_domain_dataset(domain, reference=reference)
    if reset:
        kb.reset()

    seeded_users: list[str] = []
    interaction_total = 0
    note_total = 0

    for u in dataset["users"]:
        kb.upsert_user(
            user_id=u["user_id"],
            demographics=u["demographics"],
            preferences=u["preferences"],
            constraints=u["constraints"],
        )
        seeded_users.append(u["user_id"])

        for inter in u["interactions"]:
            kb.add_interaction(
                user_id=u["user_id"],
                item_id=inter["item_id"],
                item_name=inter["item_name"],
                item_tags=inter["item_tags"],
                action=inter["action"],
                score=inter["score"],
                review_text=inter["review_text"],
                timestamp=inter["timestamp"],
            )
            interaction_total += 1

        for note_text, note_ts in u["episodic_notes"]:
            kb.add_episodic_note(
                user_id=u["user_id"],
                note=note_text,
                timestamp=note_ts,
                metadata={"domain": dataset["domain"], "source": "seed_data"},
            )
            note_total += 1

    return {
        "domain": dataset["domain"],
        "users": seeded_users,
        "interactions_seeded": interaction_total,
        "episodic_notes_seeded": note_total,
    }


def seed_all_domains(
    kb: UserKnowledgeBase,
    *,
    reset: bool = True,
    reference: datetime | None = None,
) -> dict[str, Any]:
    """Seed both E-commerce and Movies datasets into the same Knowledge Base."""
    if reset:
        kb.reset()
    ecom_summary = seed_domain_data(kb, "ecommerce", reset=False, reference=reference)
    movies_summary = seed_domain_data(kb, "movies", reset=False, reference=reference)
    return {
        "ecommerce": ecom_summary,
        "movies": movies_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed mock user data into UserKnowledgeBase.")
    parser.add_argument(
        "--domain",
        choices=["ecommerce", "movies", "all"],
        default="all",
        help="Which mock domain dataset to seed.",
    )
    args = parser.parse_args()

    kb = get_default_kb()
    if args.domain == "all":
        summary = seed_all_domains(kb, reset=True)
    else:
        summary = seed_domain_data(kb, args.domain, reset=True)
    print("Seeded mock user data successfully:", summary)


if __name__ == "__main__":
    main()
