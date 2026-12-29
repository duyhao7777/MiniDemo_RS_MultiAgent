"""Two-tier User Knowledge Base (SQLite Semantic/Interaction Memory + ChromaDB Episodic Memory).

Tier 1 - SQLite:
    - `users`: user_id, demographics (JSON), preferences (JSON), constraints (JSON)
    - `interactions`: user_id, item_id, item_name, item_tags (JSON), action, score,
      review_text, timestamp

Tier 2 - ChromaDB:
    - Episodic memory storing qualitative notes & Feedback Agent observations with
      metadata (`user_id`, `timestamp`, ...) for semantic retrieval by `query`.
    - Uses ChromaDB's default embedding function by default, with a lightweight
      scikit-learn offline fallback if ChromaDB's ONNX model cannot be downloaded
      in an offline environment.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence
from uuid import uuid4

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from sklearn.feature_extraction.text import HashingVectorizer

from agents.user_agent.schemas import FeedbackEvent

DEFAULT_DB_PATH = Path("data/user_knowledge_base.db")
DEFAULT_CHROMA_PATH = Path("data/chroma_episodic_memory")
EPISODIC_COLLECTION_NAME = "user_episodic_memory"
DEFAULT_FEEDBACK_DEDUP_WINDOW_SECONDS = 300.0

_EPISODIC_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "need", "want", "looking",
        "recommend", "suggest", "ideally", "under", "below", "about", "something", "into",
        "user", "mentioned", "preferring", "returned", "because", "when", "their", "they",
        "budget", "price", "no", "not", "only", "tim", "cho", "toi", "mot", "duoi",
        "khong", "qua", "trieu", "vnd", "usd", "can", "mua", "xem", "co", "cua", "cho",
    }
)


def _normalize_for_overlap(text: str) -> set[str]:
    replaced = str(text).replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", replaced)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn").lower()
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", stripped)
        if len(tok) > 2 and tok not in _EPISODIC_STOPWORDS and not tok.isdigit()
    }


def _has_lexical_relevance(query: str, note: str) -> bool:
    """Return True if query and note share a meaningful content token or common 4-char stem."""
    q_tokens = _normalize_for_overlap(query)
    n_tokens = _normalize_for_overlap(note)
    if not q_tokens or not n_tokens:
        return False
    if q_tokens & n_tokens:
        return True
    # Match simple word stems (e.g. "working" <-> "work", "accessories" <-> "accessory")
    for qt in q_tokens:
        if len(qt) < 4:
            continue
        for nt in n_tokens:
            if len(nt) >= 4 and (qt.startswith(nt[:4]) and nt.startswith(qt[:4])):
                return True
    return False


def _parse_iso_utc(raw: str) -> Optional[datetime]:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).strip().replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


class LocalHashingEmbeddingFunction(EmbeddingFunction[Documents]):
    """Lightweight, zero-download offline embedding function using scikit-learn.

    Produces 384-dimensional L2-normalized vectors combining word and character
    n-grams so semantic/lexical similarity works reliably without network access.
    """

    def __init__(self, n_features: int = 384) -> None:
        self.n_features = int(n_features)
        self._word_vectorizer = HashingVectorizer(
            n_features=self.n_features,
            analyzer="word",
            ngram_range=(1, 2),
            norm="l2",
            alternate_sign=False,
        )
        self._char_vectorizer = HashingVectorizer(
            n_features=self.n_features,
            analyzer="char_wb",
            ngram_range=(3, 5),
            norm="l2",
            alternate_sign=False,
        )

    def __call__(self, input: Documents) -> Embeddings:
        texts = [str(doc) if doc is not None else "" for doc in input]
        word_vecs = self._word_vectorizer.transform(texts).toarray()
        char_vecs = self._char_vectorizer.transform(texts).toarray()
        combined = 0.7 * word_vecs + 0.3 * char_vecs
        norms = (combined**2).sum(axis=1, keepdims=True) ** 0.5
        norms[norms == 0.0] = 1.0
        normalized = combined / norms
        return normalized.astype("float32").tolist()

    @staticmethod
    def name() -> str:
        return "local_hashing_384"

    def get_config(self) -> dict[str, Any]:
        return {"n_features": self.n_features}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "LocalHashingEmbeddingFunction":
        return LocalHashingEmbeddingFunction(n_features=int(config.get("n_features", 384)))


_DEFAULT_EF_PROBE_RESULT: Optional[bool] = None


def _resolve_embedding_function(
    embedding_function: Optional[EmbeddingFunction[Documents]] = None,
) -> Optional[EmbeddingFunction[Documents]]:
    """Return the embedding function for ChromaDB.

    Uses ChromaDB's default embedding function (`DefaultEmbeddingFunction`) when
    available/online, and falls back to `LocalHashingEmbeddingFunction` only when
    ChromaDB's default ONNX model cannot be downloaded (e.g., offline sandbox).
    """
    global _DEFAULT_EF_PROBE_RESULT

    if embedding_function is not None:
        return embedding_function

    if _DEFAULT_EF_PROBE_RESULT is None:
        try:
            default_ef = DefaultEmbeddingFunction()
            # Probe once to verify ONNX weights are cached or downloadable.
            default_ef(["healthcheck"])
            _DEFAULT_EF_PROBE_RESULT = True
        except Exception:
            _DEFAULT_EF_PROBE_RESULT = False

    if _DEFAULT_EF_PROBE_RESULT:
        return DefaultEmbeddingFunction()
    return LocalHashingEmbeddingFunction()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_json_loads(raw: Optional[str], default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


class UserKnowledgeBase:
    """Manages persistent SQLite + ChromaDB user memory for the User Agent."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        chroma_path: Optional[str | Path] = DEFAULT_CHROMA_PATH,
        collection_name: str = EPISODIC_COLLECTION_NAME,
        embedding_function: Optional[EmbeddingFunction[Documents]] = None,
        use_ephemeral_chroma: bool = False,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.chroma_path = Path(chroma_path) if chroma_path is not None else None
        self.collection_name = collection_name
        self._use_ephemeral_chroma = use_ephemeral_chroma
        self._embedding_function = _resolve_embedding_function(embedding_function)

        self._init_sqlite()
        self._init_chroma()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_sqlite(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    demographics TEXT NOT NULL DEFAULT '{}',
                    preferences TEXT NOT NULL DEFAULT '{}',
                    constraints TEXT NOT NULL DEFAULT '[]'
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    item_name TEXT NOT NULL,
                    item_tags TEXT NOT NULL DEFAULT '[]',
                    action TEXT NOT NULL DEFAULT 'interact',
                    score REAL NOT NULL,
                    review_text TEXT NOT NULL DEFAULT '',
                    timestamp TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_interactions_user_time
                ON interactions (user_id, timestamp DESC)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback_events (
                    user_id TEXT NOT NULL,
                    event_id TEXT NOT NULL,
                    interaction_id INTEGER,
                    note_id TEXT NOT NULL DEFAULT '',
                    timestamp TEXT NOT NULL,
                    PRIMARY KEY (user_id, event_id)
                )
                """
            )
            conn.commit()

    def _init_chroma(self) -> None:
        if self._use_ephemeral_chroma or self.chroma_path is None:
            self._chroma_client = chromadb.Client()
        else:
            self.chroma_path.mkdir(parents=True, exist_ok=True)
            self._chroma_client = chromadb.PersistentClient(path=str(self.chroma_path))

        try:
            self._collection = self._chroma_client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=self._embedding_function,
            )
        except ValueError:
            # Handle embedding function config mismatch if switching between online/offline runs.
            self._chroma_client.delete_collection(name=self.collection_name)
            self._collection = self._chroma_client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=self._embedding_function,
            )

    def reset(self) -> None:
        """Clear all rows in SQLite and recreate the ChromaDB episodic collection."""
        with self._connect() as conn:
            conn.execute("DELETE FROM feedback_events")
            conn.execute("DELETE FROM interactions")
            conn.execute("DELETE FROM users")
            conn.commit()

        try:
            self._chroma_client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self._collection = self._chroma_client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self._embedding_function,
        )

    # ------------------------------------------------------------------
    # Tier 1: SQLite Semantic Memory & Interaction History
    # ------------------------------------------------------------------

    def upsert_user(
        self,
        user_id: str,
        demographics: Optional[dict[str, Any]] = None,
        preferences: Optional[dict[str, Any] | list[str]] = None,
        constraints: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Insert or update a user record in SQLite."""
        existing = self.get_user(user_id)
        merged_demographics = (
            demographics if demographics is not None else (existing["demographics"] if existing else {})
        )
        merged_preferences = (
            preferences if preferences is not None else (existing["preferences"] if existing else {})
        )
        merged_constraints = (
            constraints if constraints is not None else (existing["constraints"] if existing else [])
        )

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO users (user_id, demographics, preferences, constraints)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    demographics = excluded.demographics,
                    preferences = excluded.preferences,
                    constraints = excluded.constraints
                """,
                (
                    user_id,
                    json.dumps(merged_demographics, ensure_ascii=False),
                    json.dumps(merged_preferences, ensure_ascii=False),
                    json.dumps(merged_constraints, ensure_ascii=False),
                ),
            )
            conn.commit()

        return {
            "user_id": user_id,
            "demographics": merged_demographics,
            "preferences": merged_preferences,
            "constraints": merged_constraints,
        }

    def get_user(self, user_id: str) -> Optional[dict[str, Any]]:
        """Retrieve a user's static/semantic profile from SQLite."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT user_id, demographics, preferences, constraints FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()

        if row is None:
            return None

        return {
            "user_id": row["user_id"],
            "demographics": _safe_json_loads(row["demographics"], {}),
            "preferences": _safe_json_loads(row["preferences"], {}),
            "constraints": _safe_json_loads(row["constraints"], []),
        }

    def add_interaction(
        self,
        user_id: str,
        item_id: str,
        item_name: str,
        item_tags: Sequence[str],
        action: str,
        score: float,
        review_text: str = "",
        timestamp: Optional[str] = None,
    ) -> int:
        """Append a user-item interaction record to SQLite."""
        ts = timestamp or _utc_now_iso()
        tags_list = [str(tag).strip() for tag in item_tags if str(tag).strip()]

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO interactions (
                    user_id, item_id, item_name, item_tags, action, score, review_text, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    item_id,
                    item_name,
                    json.dumps(tags_list, ensure_ascii=False),
                    action,
                    float(score),
                    review_text or "",
                    ts,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def get_interactions(
        self,
        user_id: str,
        limit: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Fetch historical interactions for a user ordered from most recent to oldest."""
        query = """
            SELECT id, user_id, item_id, item_name, item_tags, action, score, review_text, timestamp
            FROM interactions
            WHERE user_id = ?
            ORDER BY timestamp DESC, id DESC
        """
        params: list[Any] = [user_id]
        if limit is not None:
            query += " LIMIT ?"
            params.append(int(limit))

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            {
                "id": row["id"],
                "user_id": row["user_id"],
                "item_id": row["item_id"],
                "item_name": row["item_name"],
                "item_tags": _safe_json_loads(row["item_tags"], []),
                "action": row["action"],
                "score": float(row["score"]),
                "review_text": row["review_text"],
                "timestamp": row["timestamp"],
            }
            for row in rows
        ]

    def count_interactions(self, user_id: str) -> int:
        """Return the number of recorded interactions for `user_id`."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM interactions WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    # ------------------------------------------------------------------
    # Tier 2: ChromaDB Episodic Memory
    # ------------------------------------------------------------------

    def add_episodic_note(
        self,
        user_id: str,
        note: str,
        timestamp: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        note_id: Optional[str] = None,
    ) -> str:
        """Store a qualitative episodic note in ChromaDB with user_id & timestamp metadata."""
        cleaned_note = str(note).strip()
        if not cleaned_note:
            return ""

        ts = timestamp or _utc_now_iso()
        doc_id = note_id or f"note-{user_id}-{uuid4().hex[:12]}"
        meta: dict[str, Any] = {
            "user_id": str(user_id),
            "timestamp": ts,
        }
        if metadata:
            for k, v in metadata.items():
                if isinstance(v, (str, int, float, bool)):
                    meta[k] = v

        self._collection.add(
            ids=[doc_id],
            documents=[cleaned_note],
            metadatas=[meta],
        )
        return doc_id

    def query_episodic_memory(
        self,
        user_id: str,
        query: str,
        top_k: int = 5,
        max_distance: Optional[float] = None,
    ) -> list[dict[str, Any]]:
        """Retrieve semantically relevant episodic notes for a specific user.

        Args:
            user_id: Target user identifier.
            query: Current query text used for semantic similarity lookup.
            top_k: Maximum number of notes to return.
            max_distance: Optional upper bound on ChromaDB distance (smaller is closer).
                When using the offline `LocalHashingEmbeddingFunction` and no explicit
                `max_distance` is given, a lexical/stem relevance check is also applied
                so unrelated cross-domain/cross-language notes are filtered out.
        """
        user_records = self._collection.get(where={"user_id": str(user_id)})
        existing_ids = user_records.get("ids") or []
        if not existing_ids:
            return []

        n_results = min(max(1, int(top_k)), len(existing_ids))
        cleaned_query = str(query).strip()

        if not cleaned_query:
            docs = user_records.get("documents") or []
            metas = user_records.get("metadatas") or []
            paired = [
                {
                    "id": doc_id,
                    "note": doc,
                    "metadata": meta or {},
                    "distance": None,
                }
                for doc_id, doc, meta in zip(existing_ids, docs, metas)
            ]
            paired.sort(key=lambda r: str(r["metadata"].get("timestamp", "")), reverse=True)
            return paired[:n_results]

        result = self._collection.query(
            query_texts=[cleaned_query],
            n_results=n_results,
            where={"user_id": str(user_id)},
            include=["documents", "metadatas", "distances"],
        )

        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        using_hashing_ef = isinstance(self._embedding_function, LocalHashingEmbeddingFunction)

        items: list[dict[str, Any]] = []
        for idx, doc_id in enumerate(ids):
            note_text = docs[idx] if idx < len(docs) else ""
            raw_dist = float(distances[idx]) if idx < len(distances) else None

            if max_distance is not None and raw_dist is not None and raw_dist > float(max_distance):
                continue
            if using_hashing_ef and max_distance is None and not _has_lexical_relevance(cleaned_query, note_text):
                continue

            items.append(
                {
                    "id": doc_id,
                    "note": note_text,
                    "metadata": metas[idx] if idx < len(metas) else {},
                    "distance": round(raw_dist, 4) if raw_dist is not None else None,
                }
            )
        return items

    # ------------------------------------------------------------------
    # Synchronized Feedback Recording (SQLite + ChromaDB)
    # ------------------------------------------------------------------

    def record_feedback(
        self,
        event: FeedbackEvent,
        timestamp: Optional[str] = None,
        dedup_window_seconds: float = DEFAULT_FEEDBACK_DEDUP_WINDOW_SECONDS,
    ) -> dict[str, Any]:
        """Atomically persist a FeedbackEvent across both SQLite and ChromaDB (idempotent).

        Deduplication rules:
            1. If `event.event_id` is provided and already recorded for `event.user_id`,
               skips inserting into both SQLite `interactions` and ChromaDB and returns
               `{"status": "deduplicated", "deduplicated": True, ...}`.
            2. Otherwise, if the latest `action='feedback'` row for `(user_id, item_id)`
               has identical `(score, feedback_text)` within `dedup_window_seconds`, skips
               inserting duplicates and returns `{"status": "deduplicated", "deduplicated": True, ...}`.
            3. Feedback with a different score or review text is always recorded normally.
        """
        ts = timestamp or _utc_now_iso()
        event_id = event.event_id.strip() if event.event_id and event.event_id.strip() else None

        # 1. Ensure user exists & inspect existing constraints
        user_record = self.get_user(event.user_id)
        if user_record is None:
            user_record = self.upsert_user(
                user_id=event.user_id,
                demographics={},
                preferences={},
                constraints=[],
            )
        constraints: list[str] = list(user_record.get("constraints", []))

        # 2. Check idempotency by explicit event_id
        if event_id is not None:
            with self._connect() as conn:
                existing_evt = conn.execute(
                    "SELECT interaction_id, note_id, timestamp FROM feedback_events WHERE user_id = ? AND event_id = ?",
                    (event.user_id, event_id),
                ).fetchone()
            if existing_evt is not None:
                return {
                    "status": "deduplicated",
                    "deduplicated": True,
                    "user_id": event.user_id,
                    "event_id": event_id,
                    "interaction_id": existing_evt["interaction_id"],
                    "note_id": existing_evt["note_id"],
                    "constraint_added": False,
                    "constraints": constraints,
                    "timestamp": existing_evt["timestamp"],
                }
        else:
            # 3. Check duplicate retry window on identical (user_id, item_id, action='feedback', score, feedback_text)
            with self._connect() as conn:
                latest_fb = conn.execute(
                    """
                    SELECT id, score, review_text, timestamp
                    FROM interactions
                    WHERE user_id = ? AND item_id = ? AND action = 'feedback'
                    ORDER BY timestamp DESC, id DESC
                    LIMIT 1
                    """,
                    (event.user_id, event.item_id),
                ).fetchone()
            if latest_fb is not None:
                same_score = abs(float(latest_fb["score"]) - float(event.score)) < 1e-9
                same_text = str(latest_fb["review_text"] or "").strip() == str(event.feedback_text or "").strip()
                prev_dt = _parse_iso_utc(str(latest_fb["timestamp"]))
                curr_dt = _parse_iso_utc(ts)
                within_window = (
                    prev_dt is not None
                    and curr_dt is not None
                    and abs((curr_dt - prev_dt).total_seconds()) <= float(dedup_window_seconds)
                )
                if same_score and same_text and within_window:
                    return {
                        "status": "deduplicated",
                        "deduplicated": True,
                        "user_id": event.user_id,
                        "event_id": None,
                        "interaction_id": int(latest_fb["id"]),
                        "note_id": "",
                        "constraint_added": False,
                        "constraints": constraints,
                        "timestamp": str(latest_fb["timestamp"]),
                    }

        # 4. Update hard constraints if a new one was discovered
        constraint_added = False
        if event.new_constraint and event.new_constraint.strip():
            cleaned_constraint = event.new_constraint.strip()
            existing_lower = {c.lower() for c in constraints}
            if cleaned_constraint.lower() not in existing_lower:
                constraints.append(cleaned_constraint)
                constraint_added = True
                self.upsert_user(
                    user_id=event.user_id,
                    demographics=user_record.get("demographics", {}),
                    preferences=user_record.get("preferences", {}),
                    constraints=constraints,
                )

        # 5. Record interaction in SQLite
        interaction_id = self.add_interaction(
            user_id=event.user_id,
            item_id=event.item_id,
            item_name=event.item_name,
            item_tags=event.item_tags,
            action="feedback",
            score=event.score,
            review_text=event.feedback_text,
            timestamp=ts,
        )

        # 6. Record episodic memory note in ChromaDB
        tags_str = ", ".join(event.item_tags) if event.item_tags else "none"
        note_parts = [
            f"Feedback on '{event.item_name}' (tags: {tags_str}, score: {event.score}/5.0)."
        ]
        if event.feedback_text.strip():
            note_parts.append(f"Note: {event.feedback_text.strip()}")
        if event.new_constraint and event.new_constraint.strip():
            note_parts.append(f"New constraint: {event.new_constraint.strip()}")

        episodic_note = " ".join(note_parts)
        note_id = self.add_episodic_note(
            user_id=event.user_id,
            note=episodic_note,
            timestamp=ts,
            metadata={
                "item_id": event.item_id,
                "item_name": event.item_name,
                "score": float(event.score),
                "source": "feedback_agent",
            },
        )

        # 7. Persist explicit event_id marker for future idempotent retries
        if event_id is not None:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO feedback_events (user_id, event_id, interaction_id, note_id, timestamp)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (event.user_id, event_id, interaction_id, note_id, ts),
                )
                conn.commit()

        return {
            "status": "recorded",
            "deduplicated": False,
            "user_id": event.user_id,
            "event_id": event_id,
            "interaction_id": interaction_id,
            "note_id": note_id,
            "constraint_added": constraint_added,
            "constraints": constraints,
            "timestamp": ts,
        }


# ----------------------------------------------------------------------
# Default Knowledge Base Singleton Helpers
# ----------------------------------------------------------------------

_DEFAULT_KB: Optional[UserKnowledgeBase] = None


def get_default_kb() -> UserKnowledgeBase:
    """Return the process-wide default UserKnowledgeBase instance."""
    global _DEFAULT_KB
    if _DEFAULT_KB is None:
        db_path = os.getenv("USER_KB_DB_PATH", str(DEFAULT_DB_PATH))
        chroma_path = os.getenv("USER_KB_CHROMA_PATH", str(DEFAULT_CHROMA_PATH))
        _DEFAULT_KB = UserKnowledgeBase(db_path=db_path, chroma_path=chroma_path)
    return _DEFAULT_KB


def set_default_kb(kb: Optional[UserKnowledgeBase]) -> None:
    """Override the process-wide default UserKnowledgeBase (useful for demos/tests)."""
    global _DEFAULT_KB
    _DEFAULT_KB = kb
