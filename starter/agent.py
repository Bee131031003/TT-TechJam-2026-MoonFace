from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

from starter.reranker import (
    Candidate,
    RankedCandidate,
    ScoringConfig,
    intent_from_message,
    rank_candidates,
)


TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "i", "in", "is", "it", "me", "my", "of", "on", "or", "please", "some",
    "that", "the", "this", "to", "want", "with", "would", "you", "looking",
}


def _text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return " ".join(f"{key} {item}" for key, item in value.items())
    if isinstance(value, list):
        return " ".join(str(item) for item in value)
    return str(value)

# Split the user message into words, remove one-character tokens and stopwords.
def _terms(text: str) -> list[str]:
    return [
        token.lower()
        for token in TOKEN_RE.findall(text)
        if len(token) > 1 and token.lower() not in STOPWORDS
    ]


class Agent:
    """BM25 candidate retrieval followed by deterministic local reranking."""

    def __init__(
        self,
        catalog_path: str | Path = "data/catalog.jsonl",
        scoring_config: ScoringConfig | None = None,
    ) -> None:
        self.catalog_path = Path(catalog_path)
        self.scoring_config = scoring_config or ScoringConfig()
        self.connection = sqlite3.connect(":memory:")
        self.catalog_by_asin: dict[str, dict] = {}
        self._sessions: dict[str, dict] = {}
        self._rankings: dict[str, list[RankedCandidate]] = {}
        self._build_index()

    def _build_index(self) -> None:
        cursor = self.connection.cursor()
        cursor.execute(
            "CREATE VIRTUAL TABLE products USING fts5("
            "parent_asin UNINDEXED, title, categories, features, details, store, description, "
            "tokenize='unicode61 remove_diacritics 2')"
        )
        batch: list[tuple[str, str, str, str, str, str, str]] = []
        with self.catalog_path.open(encoding="utf-8") as handle:
            for line in handle:
                product = json.loads(line)
                parent_asin = str(product["parent_asin"])
                self.catalog_by_asin[parent_asin] = product
                batch.append(
                    (
                        parent_asin,
                        _text(product.get("title")),
                        _text(product.get("categories")),
                        _text(product.get("features")),
                        _text(product.get("details")),
                        _text(product.get("store")),
                        _text(product.get("description")),
                    )
                )
                if len(batch) >= 1000:
                    cursor.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?)", batch)
                    batch.clear()
        if batch:
            cursor.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?)", batch)
        self.connection.commit()

    def reset(self, session_id: str, user_profile: dict) -> None:
        # The profile is anonymized and may be used for personalization.
        self._sessions[session_id] = dict(user_profile)
        self._rankings.pop(session_id, None)

    def _retrieve_bm25_candidates(self, user_message: str, limit: int) -> list[Candidate]:
        # dict.fromkeys removes duplicates while preserving the first 40 terms.
        unique_terms = list(dict.fromkeys(_terms(user_message)))[:40]
        expression = " OR ".join(f'"{term}"' for term in unique_terms)
        if not expression:
            return []
        rows = self.connection.execute(
            "SELECT parent_asin, "
            "bm25(products, 0.0, 6.0, 4.0, 2.5, 2.5, 1.5, 1.0) AS bm25_score "
            "FROM products WHERE products MATCH ? "
            "ORDER BY bm25_score LIMIT ?",
            (expression, limit),
        ).fetchall()
        return [
            Candidate(
                parent_asin=str(parent_asin),
                product=self.catalog_by_asin[str(parent_asin)],
                bm25_rank=rank,
                bm25_score=float(bm25_score),
            )
            for rank, (parent_asin, bm25_score) in enumerate(rows, start=1)
        ]

    def ranking_diagnostics(self, session_id: str) -> list[RankedCandidate]:
        """Return the complete most-recent ranking for offline inspection."""
        return list(self._rankings.get(session_id, []))

    def respond(
        self,
        session_id: str,
        user_message: str,
        turn: int,
        top_k: int,
    ) -> dict:
        if session_id not in self._sessions:
            raise RuntimeError("reset must be called before respond")
        candidate_pool_size = max(top_k, self.scoring_config.candidate_pool_size)
        candidates = self._retrieve_bm25_candidates(user_message, candidate_pool_size)
        intent = intent_from_message(user_message, self._sessions[session_id])
        ranked = rank_candidates(intent, candidates, self.scoring_config)
        self._rankings[session_id] = ranked
        recommendations = [
            {"parent_asin": item.candidate.parent_asin}
            for item in ranked[:top_k]
        ]
        return {
            "message": "Here are the closest matches I found.",
            "ask_attribute": None,
            "recommendations": recommendations,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0},
        }
