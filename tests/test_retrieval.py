from __future__ import annotations

import json
import re
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from starter.retrieval import BM25Retriever, HybridRetriever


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


if __name__ == "__main__":
    unittest.main()
