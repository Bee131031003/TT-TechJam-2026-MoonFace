from __future__ import annotations

import json
import re
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import MappingProxyType
from unittest.mock import patch

import numpy as np

from starter.dense_artifact import DenseArtifact, build_dense_artifact
from starter.embedding import EXPECTED_MODEL_IDENTITY
from starter.retrieval import (
    BM25Retriever,
    ChannelHit,
    DenseRetriever,
    HybridRetriever,
    fuse_rrf,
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


def legacy_bm25(catalog_path: Path, query: str, limit: int) -> list[tuple[str, float]]:
    """Characterize the pre-boundary SQLite FTS behavior without using Agent."""
    connection = sqlite3.connect(":memory:")
    try:
        cursor = connection.cursor()
        cursor.execute(
            "CREATE VIRTUAL TABLE products USING fts5("
            "parent_asin UNINDEXED, title, categories, features, details, store, description, "
            "tokenize='unicode61 remove_diacritics 2')"
        )
        batch: list[tuple[str, str, str, str, str, str, str]] = []
        with catalog_path.open(encoding="utf-8") as handle:
            for line in handle:
                product = json.loads(line)
                batch.append(
                    (
                        str(product["parent_asin"]),
                        _text(product.get("title")),
                        _text(product.get("categories")),
                        _text(product.get("features")),
                        _text(product.get("details")),
                        _text(product.get("store")),
                        _text(product.get("description")),
                    )
                )
        cursor.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?)", batch)
        connection.commit()
        unique_terms = list(dict.fromkeys(_terms(query)))[:40]
        expression = " OR ".join(f'"{term}"' for term in unique_terms)
        if not expression:
            return []
        return [
            (str(parent_asin), float(bm25_score))
            for parent_asin, bm25_score in connection.execute(
                "SELECT parent_asin, "
                "bm25(products, 0.0, 6.0, 4.0, 2.5, 2.5, 1.5, 1.0) AS bm25_score "
                "FROM products WHERE products MATCH ? "
                "ORDER BY bm25_score LIMIT ?",
                (expression, limit),
            ).fetchall()
        ]
    finally:
        connection.close()


def catalog_product(index: int) -> dict:
    return {
        "parent_asin": f"P{index:03d}",
        "title": (
            "Café silk shoe!!!" if index == 0
            else f"Everyday comfortable durable walking shoe signalword{index}"
        ),
        "categories": ["Clothing", "Shoes"],
        "features": ["comfortable walking shoe", f"signalword{index}"],
        "details": {"Department": "unisex", "finish": "durable"},
        "store": f"Store {index}",
        "description": ["Everyday footwear"],
    }


class TrackingMatrix(np.ndarray):
    def __new__(cls, values: list[list[float]]) -> TrackingMatrix:
        instance = np.asarray(values, dtype=np.float32).view(cls)
        instance.multiplied_shapes: list[tuple[int, ...]] = []
        instance.multiplied_dtypes: list[np.dtype] = []
        return instance

    def __array_finalize__(self, source: np.ndarray | None) -> None:
        if source is not None:
            self.multiplied_shapes = getattr(source, "multiplied_shapes", [])
            self.multiplied_dtypes = getattr(source, "multiplied_dtypes", [])

    def __matmul__(self, other: np.ndarray) -> np.ndarray:
        self.multiplied_shapes.append(self.shape)
        self.multiplied_dtypes.append(other.dtype)
        return np.ndarray.__matmul__(self, other)


class FakeQueryEncoder:
    def __init__(self, vector: np.ndarray) -> None:
        self.vector = vector
        self.queries: list[str] = []

    def encode_query(self, text: str) -> np.ndarray:
        self.queries.append(text)
        return self.vector


class FakeChannelRetriever:
    def __init__(self, hits: list[ChannelHit]) -> None:
        self.hits = hits
        self.calls: list[tuple[str, int]] = []
        self.catalog_by_asin: dict[str, dict] = {}

    def retrieve(self, query: str, limit: int) -> list[ChannelHit]:
        self.calls.append((query, limit))
        return self.hits[:limit]


class FakeDocumentEncoder:
    identity = EXPECTED_MODEL_IDENTITY

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), 384), dtype=np.float32)
        for index in range(len(texts)):
            vectors[index, index] = 1.0
        return vectors

    def token_counts(self, texts: list[str]) -> list[int]:
        return [len(text.split()) for text in texts]


def dense_artifact(
    embeddings: np.ndarray, parent_asins: tuple[str, ...]
) -> DenseArtifact:
    embeddings.setflags(write=False)
    return DenseArtifact(
        embeddings=embeddings,
        parent_asins=parent_asins,
        metadata=MappingProxyType({"embedding_dimension": embeddings.shape[1]}),
    )


class BM25ParityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.catalog_path = Path(self.directory.name) / "catalog.jsonl"
        self.catalog_path.write_text(
            "".join(json.dumps(catalog_product(index)) + "\n" for index in range(60)),
            encoding="utf-8",
        )
        self.retriever = BM25Retriever(self.catalog_path)

    def tearDown(self) -> None:
        self.retriever.connection.close()
        self.directory.cleanup()

    def test_matches_legacy_bm25_ranks_and_scores_for_legacy_query_forms(self) -> None:
        cases = (
            ("comfortable durable walking", 50),
            ("comfortable comfortable shoe shoe", 50),
            (" ".join(f"signalword{index}" for index in range(45)), 50),
            ("Café!!! silk—shoe", 50),
            ("a and the with", 50),
            ("comfortable shoe", 1),
            ("comfortable shoe", 50),
        )

        for query, limit in cases:
            with self.subTest(query=query, limit=limit):
                expected = legacy_bm25(self.catalog_path, query, limit)
                actual = self.retriever.retrieve(query, limit)

                self.assertEqual(
                    [(hit.parent_asin, hit.rank) for hit in actual],
                    [(asin, rank) for rank, (asin, _) in enumerate(expected, start=1)],
                )
                np.testing.assert_allclose(
                    [hit.score for hit in actual],
                    [score for _, score in expected],
                    rtol=0.0,
                    atol=0.0,
                )


class HybridRetrieverBM25OnlyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.catalog_path = Path(self.directory.name) / "catalog.jsonl"
        self.catalog_path.write_text(
            "".join(json.dumps(catalog_product(index)) + "\n" for index in range(60)),
            encoding="utf-8",
        )
        self.bm25 = BM25Retriever(self.catalog_path)

    def tearDown(self) -> None:
        self.bm25.connection.close()
        self.directory.cleanup()

    def test_bm25_only_results_preserve_channel_evidence(self) -> None:
        results = HybridRetriever(self.bm25, rrf_k=60).retrieve("comfortable shoe", limit=1)
        hit = self.bm25.retrieve("comfortable shoe", 50)[0]

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].parent_asin, hit.parent_asin)
        self.assertEqual(results[0].retrieval_rank, hit.rank)
        self.assertEqual(results[0].bm25_rank, hit.rank)
        self.assertEqual(results[0].bm25_score, hit.score)
        self.assertEqual(results[0].rrf_score, 1 / (60 + hit.rank))
        self.assertIsNone(results[0].dense_rank)
        self.assertIsNone(results[0].dense_score)

    def test_bm25_only_handles_empty_output_and_invalid_configuration(self) -> None:
        retriever = HybridRetriever(self.bm25)

        self.assertEqual(retriever.retrieve("a and the"), [])
        self.assertEqual(retriever.retrieve("comfortable shoe", limit=0), [])
        with self.assertRaises(ValueError):
            HybridRetriever(self.bm25, bm25_depth=0)
        with self.assertRaises(ValueError):
            HybridRetriever(self.bm25, dense_depth=0)
        with self.assertRaises(ValueError):
            HybridRetriever(self.bm25, rrf_k=-1)


class DenseRetrieverTest(unittest.TestCase):
    def setUp(self) -> None:
        self.embeddings = TrackingMatrix(
            [
                [0.6, 0.8],
                [0.6, -0.8],
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        )
        self.artifact = dense_artifact(
            self.embeddings,
            ("A", "B", "DENSE_ONLY", "Z"),
        )

    def test_scores_the_whole_artifact_once_and_preserves_raw_dot_scores(self) -> None:
        encoder = FakeQueryEncoder(np.asarray([[1.0, 0.0]], dtype=np.float32))

        hits = DenseRetriever(self.artifact, encoder).retrieve("semantic query", limit=3)

        self.assertEqual([hit.parent_asin for hit in hits], ["DENSE_ONLY", "A", "B"])
        self.assertEqual(encoder.queries, ["semantic query"])
        self.assertEqual(self.embeddings.multiplied_shapes, [(4, 2)])
        self.assertEqual([hit.rank for hit in hits], [1, 2, 3])
        self.assertEqual(
            [hit.score for hit in hits],
            [float(np.float32(1.0)), float(np.float32(0.6)), float(np.float32(0.6))],
        )

    def test_blank_query_returns_no_hits_without_encoding(self) -> None:
        encoder = FakeQueryEncoder(np.asarray([[1.0, 0.0]], dtype=np.float32))

        self.assertEqual(DenseRetriever(self.artifact, encoder).retrieve(" \t\n", limit=3), [])
        self.assertEqual(encoder.queries, [])

    def test_casts_float64_query_to_float32_before_matrix_multiplication(self) -> None:
        encoder = FakeQueryEncoder(np.asarray([[1.0, 0.0]], dtype=np.float64))

        DenseRetriever(self.artifact, encoder).retrieve("semantic query", limit=3)

        self.assertEqual(self.embeddings.multiplied_dtypes, [np.dtype(np.float32)])

    def test_rejects_non_unit_and_wrong_dimension_query_outputs(self) -> None:
        invalid_vectors = (
            np.asarray([[2.0, 0.0]], dtype=np.float32),
            np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
        )

        for vector in invalid_vectors:
            with self.subTest(shape=vector.shape, norm=float(np.linalg.norm(vector))):
                with self.assertRaises(ValueError):
                    DenseRetriever(self.artifact, FakeQueryEncoder(vector)).retrieve("query", limit=3)


class RRFTest(unittest.TestCase):
    def test_overlap_and_channel_only_hits_preserve_exact_evidence(self) -> None:
        bm25_hits = [
            ChannelHit("LEXICAL_ONLY", rank=1, score=-2.5),
            ChannelHit("OVERLAP", rank=2, score=-1.25),
        ]
        dense_hits = [
            ChannelHit("OVERLAP", rank=1, score=0.95),
            ChannelHit("DENSE_ONLY", rank=2, score=0.75),
        ]

        results = fuse_rrf(bm25_hits, dense_hits, limit=50, rrf_k=60)
        by_asin = {result.parent_asin: result for result in results}

        self.assertEqual(
            [result.parent_asin for result in results],
            ["OVERLAP", "LEXICAL_ONLY", "DENSE_ONLY"],
        )
        expected = 1.0 / (60 + 2) + 1.0 / (60 + 1)
        self.assertAlmostEqual(by_asin["OVERLAP"].rrf_score, expected)
        self.assertEqual(by_asin["OVERLAP"].bm25_score, -1.25)
        self.assertEqual(by_asin["OVERLAP"].dense_score, 0.95)
        self.assertEqual(by_asin["LEXICAL_ONLY"].dense_rank, None)
        self.assertEqual(by_asin["DENSE_ONLY"].bm25_rank, None)
        self.assertEqual([result.retrieval_rank for result in results], [1, 2, 3])

    def test_deduplicates_by_best_channel_rank_and_is_input_order_independent(self) -> None:
        bm25_hits = [
            ChannelHit("DUPLICATE", rank=3, score=-3.0),
            ChannelHit("A", rank=1, score=-1.0),
            ChannelHit("DUPLICATE", rank=2, score=-2.0),
        ]
        dense_hits = [
            ChannelHit("B", rank=1, score=0.9),
            ChannelHit("DUPLICATE", rank=4, score=0.7),
            ChannelHit("B", rank=2, score=0.8),
        ]

        forward = fuse_rrf(bm25_hits, dense_hits, limit=50, rrf_k=60)
        reversed_inputs = fuse_rrf(
            list(reversed(bm25_hits)),
            list(reversed(dense_hits)),
            limit=50,
            rrf_k=60,
        )

        self.assertEqual(forward, reversed_inputs)
        self.assertEqual([result.parent_asin for result in forward], ["DUPLICATE", "A", "B"])
        self.assertEqual(len(forward), 3)
        duplicate = forward[0]
        self.assertEqual((duplicate.bm25_rank, duplicate.bm25_score), (2, -2.0))
        self.assertEqual((duplicate.dense_rank, duplicate.dense_score), (4, 0.7))

    def test_equal_scores_use_best_rank_then_asin_before_the_single_limit(self) -> None:
        equal_rank_hits = [
            ChannelHit("C", rank=1, score=0.3),
            ChannelHit("A", rank=1, score=0.1),
            ChannelHit("B", rank=1, score=0.2),
        ]

        all_results = fuse_rrf([], equal_rank_hits, limit=50, rrf_k=60)
        first_result = fuse_rrf([], equal_rank_hits, limit=1, rrf_k=60)

        self.assertEqual([result.parent_asin for result in all_results], ["A", "B", "C"])
        self.assertEqual([result.retrieval_rank for result in all_results], [1, 2, 3])
        self.assertEqual([result.parent_asin for result in first_result], ["A"])
        self.assertEqual(first_result[0].retrieval_rank, 1)

    def test_hybrid_calls_independent_channels_at_configured_depths(self) -> None:
        bm25 = FakeChannelRetriever(
            [ChannelHit("A", rank=1, score=-1.0), ChannelHit("B", rank=2, score=-0.5)]
        )
        dense = FakeChannelRetriever(
            [
                ChannelHit("DENSE_ONLY", rank=1, score=1.0),
                ChannelHit("A", rank=2, score=0.6),
            ]
        )
        retriever = HybridRetriever(bm25, dense, bm25_depth=2, dense_depth=2, rrf_k=60)

        results = retriever.retrieve("semantic query", limit=1)

        self.assertEqual(bm25.calls, [("semantic query", 2)])
        self.assertEqual(dense.calls, [("semantic query", 2)])
        self.assertEqual([result.parent_asin for result in results], ["A"])

    def test_from_local_artifact_loads_validated_artifact_and_local_encoder(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            catalog_path = directory / "catalog.jsonl"
            artifact_dir = directory / "artifact"
            model_dir = directory / "model"
            catalog_path.write_text(
                json.dumps({"parent_asin": "A", "title": "first product"})
                + "\n"
                + json.dumps({"parent_asin": "B", "title": "second product"})
                + "\n",
                encoding="utf-8",
            )
            build_dense_artifact(
                catalog_path,
                artifact_dir,
                FakeDocumentEncoder(),
                expected_count=2,
                expected_dimension=384,
            )
            query = np.zeros((1, 384), dtype=np.float32)
            query[0, 1] = 1.0
            runtime_encoder = FakeQueryEncoder(query)

            with patch("starter.retrieval.LocalSentenceEncoder", return_value=runtime_encoder):
                retriever = HybridRetriever.from_local_artifact(
                    catalog_path,
                    artifact_dir,
                    model_dir,
                )
                try:
                    results = retriever.retrieve("semantic query", limit=2)

                    self.assertEqual([result.parent_asin for result in results], ["B", "A"])
                    self.assertEqual(runtime_encoder.queries, ["semantic query"])
                finally:
                    retriever.bm25.connection.close()
                    retriever.dense.artifact.embeddings._mmap.close()


if __name__ == "__main__":
    unittest.main()
