from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path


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


def _terms(text: str) -> list[str]:
    return [
        token.lower()
        for token in TOKEN_RE.findall(text)
        if len(token) > 1 and token.lower() not in STOPWORDS
    ]


@dataclass(frozen=True)
class ChannelHit:
    parent_asin: str
    rank: int
    score: float


@dataclass(frozen=True)
class RetrievalResult:
    parent_asin: str
    retrieval_rank: int
    rrf_score: float
    bm25_rank: int | None
    bm25_score: float | None
    dense_rank: int | None
    dense_score: float | None


class BM25Retriever:
    def __init__(self, catalog_path: str | Path) -> None:
        self.catalog_path = Path(catalog_path)
        self.connection = sqlite3.connect(":memory:")
        self.catalog_by_asin: dict[str, dict] = {}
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

    def retrieve(self, query: str, limit: int) -> list[ChannelHit]:
        unique_terms = list(dict.fromkeys(_terms(query)))[:40]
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
            ChannelHit(
                parent_asin=str(parent_asin),
                rank=rank,
                score=float(bm25_score),
            )
            for rank, (parent_asin, bm25_score) in enumerate(rows, start=1)
        ]


class HybridRetriever:
    def __init__(
        self,
        bm25: BM25Retriever,
        dense: object | None = None,
        bm25_depth: int = 50,
        dense_depth: int = 50,
        rrf_k: int = 60,
    ) -> None:
        if bm25_depth < 1 or dense_depth < 1:
            raise ValueError("retrieval depths must be at least one")
        if rrf_k < 0:
            raise ValueError("rrf_k must be non-negative")
        self.bm25 = bm25
        self.dense = dense
        self.bm25_depth = bm25_depth
        self.dense_depth = dense_depth
        self.rrf_k = rrf_k
        self.catalog_by_asin = bm25.catalog_by_asin

    def retrieve(self, query: str, limit: int = 50) -> list[RetrievalResult]:
        if limit <= 0:
            return []
        bm25_hits = self.bm25.retrieve(query, self.bm25_depth)
        return [
            RetrievalResult(
                parent_asin=hit.parent_asin,
                retrieval_rank=hit.rank,
                rrf_score=1 / (self.rrf_k + hit.rank),
                bm25_rank=hit.rank,
                bm25_score=hit.score,
                dense_rank=None,
                dense_score=None,
            )
            for hit in bm25_hits[:limit]
        ]
