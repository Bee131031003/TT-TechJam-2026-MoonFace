from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from starter.dense_artifact import DenseArtifact, load_dense_artifact
from starter.embedding import (
    EXPECTED_MODEL_IDENTITY,
    NORMALIZATION_TOLERANCE,
    LocalSentenceEncoder,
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


class DenseRetriever:
    def __init__(self, artifact: DenseArtifact, encoder: LocalSentenceEncoder) -> None:
        self.artifact = artifact
        self.encoder = encoder

    def retrieve(self, query: str, limit: int) -> list[ChannelHit]:
        if limit <= 0 or not query.strip():
            return []
        query_vector = np.asarray(self.encoder.encode_query(query), dtype=np.float32)
        expected_shape = (1, self.artifact.embeddings.shape[1])
        if query_vector.shape != expected_shape:
            raise ValueError(
                f"query embedding shape expected {expected_shape}; actual {query_vector.shape}"
            )
        if not np.isfinite(query_vector).all():
            raise ValueError("query embedding must contain only finite values")
        norm = float(np.linalg.norm(query_vector[0]))
        if not np.isclose(norm, 1.0, atol=NORMALIZATION_TOLERANCE, rtol=0.0):
            raise ValueError(
                "query embedding norm expected 1 within tolerance "
                f"{NORMALIZATION_TOLERANCE}; actual {norm}"
            )

        scores = self.artifact.embeddings @ query_vector[0]
        order = np.argsort(-scores, kind="stable")
        return [
            ChannelHit(
                parent_asin=self.artifact.parent_asins[row_index],
                rank=rank,
                score=float(scores[row_index]),
            )
            for rank, row_index in enumerate(order[:limit], start=1)
        ]


def fuse_rrf(
    bm25_hits: list[ChannelHit],
    dense_hits: list[ChannelHit],
    limit: int,
    rrf_k: int,
) -> list[RetrievalResult]:
    if rrf_k < 0:
        raise ValueError("rrf_k must be non-negative")
    if limit <= 0:
        return []

    def best_hits_by_asin(hits: list[ChannelHit]) -> dict[str, ChannelHit]:
        best_hits: dict[str, ChannelHit] = {}
        for hit in hits:
            current = best_hits.get(hit.parent_asin)
            if current is None or hit.rank < current.rank:
                best_hits[hit.parent_asin] = hit
        return best_hits

    bm25_by_asin = best_hits_by_asin(bm25_hits)
    dense_by_asin = best_hits_by_asin(dense_hits)

    ordered: list[
        tuple[float, int, str, int | None, float | None, int | None, float | None]
    ] = []
    for parent_asin in bm25_by_asin.keys() | dense_by_asin.keys():
        bm25_hit = bm25_by_asin.get(parent_asin)
        dense_hit = dense_by_asin.get(parent_asin)
        bm25_rank = bm25_hit.rank if bm25_hit is not None else None
        dense_rank = dense_hit.rank if dense_hit is not None else None
        rrf_score = sum(
            1.0 / (rrf_k + rank)
            for rank in (bm25_rank, dense_rank)
            if rank is not None
        )
        best_rank = min(rank for rank in (bm25_rank, dense_rank) if rank is not None)
        ordered.append(
            (
                rrf_score,
                best_rank,
                parent_asin,
                bm25_rank,
                bm25_hit.score if bm25_hit is not None else None,
                dense_rank,
                dense_hit.score if dense_hit is not None else None,
            )
        )

    ordered.sort(key=lambda item: (-item[0], item[1], item[2]))
    return [
        RetrievalResult(
            parent_asin=parent_asin,
            retrieval_rank=retrieval_rank,
            rrf_score=rrf_score,
            bm25_rank=bm25_rank,
            bm25_score=bm25_score,
            dense_rank=dense_rank,
            dense_score=dense_score,
        )
        for retrieval_rank, (
            rrf_score,
            _,
            parent_asin,
            bm25_rank,
            bm25_score,
            dense_rank,
            dense_score,
        ) in enumerate(ordered[:limit], start=1)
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

    @classmethod
    def from_local_artifact(
        cls,
        catalog_path: str | Path,
        artifact_dir: str | Path,
        model_dir: str | Path,
    ) -> HybridRetriever:
        artifact = load_dense_artifact(
            Path(catalog_path),
            Path(artifact_dir),
            EXPECTED_MODEL_IDENTITY,
        )
        encoder = LocalSentenceEncoder(Path(model_dir))
        bm25 = BM25Retriever(catalog_path)
        return cls(bm25, DenseRetriever(artifact, encoder))

    def retrieve(self, query: str, limit: int = 50) -> list[RetrievalResult]:
        if limit <= 0:
            return []
        bm25_hits = self.bm25.retrieve(query, self.bm25_depth)
        if self.dense is None:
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
        dense_hits = self.dense.retrieve(query, self.dense_depth)
        return fuse_rrf(bm25_hits, dense_hits, limit=limit, rrf_k=self.rrf_k)
