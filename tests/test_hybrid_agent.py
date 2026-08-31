from __future__ import annotations

import dataclasses
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import starter.agent as agent_module
from starter.agent import Agent
from starter.embedding import MODEL_CACHE_DIR
from starter.retrieval import BM25Retriever, HybridRetriever, RetrievalResult
from tests.test_retrieval import legacy_bm25


# Frozen from canonical JSON serialization of commit 1ff4c70 diagnostics.
# The approved compatibility field was inserted as retrieval_rank = bm25_rank.
LEGACY_CHARACTERIZATION = {
    "comfortable shoe": {
        "recommendations": [
            "P000", "P001", "P002", "P003", "P004",
            "P005", "P006", "P007", "P008", "P009",
        ],
        "diagnostics_sha256": "aa518afa1c5f565d2a9a45558533c87e34b2c633d3c644a96b85f9ed82b9d82a",
    },
    "shoe": {
        "recommendations": [
            "P000", "P001", "P002", "P003", "P004",
            "P005", "P006", "P007", "P008", "P009",
        ],
        "diagnostics_sha256": "f86e30050e072716f99ace230d689d95999f020b3e34d44b87f08a8e2f89fd39",
    },
    "a and the": {
        "recommendations": [],
        "diagnostics_sha256": "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
    },
}


def catalog_product(index: int) -> dict:
    return {
        "parent_asin": f"P{index:03d}",
        "title": f"Everyday shoe model {index}",
        "features": ["comfortable walking shoe"],
        "description": [],
        "price": 20.0 + index,
        "categories": ["Clothing", "Shoes"],
        "details": {"Department": "unisex"},
        "average_rating": 4.0,
        "rating_number": index + 1,
        "store": f"Store {index}",
    }


def diagnostics_sha256(items: list[object]) -> str:
    serialized = json.dumps(
        [dataclasses.asdict(item) for item in items],
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class FakeHybridRetriever:
    def __init__(
        self,
        catalog_by_asin: dict[str, dict],
        results: list[RetrievalResult],
    ) -> None:
        self.catalog_by_asin = catalog_by_asin
        self.results = results
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, query: str, limit: int = 50) -> list[RetrievalResult]:
        self.calls.append((query, limit))
        return self.results[:limit]


class HybridAgentTest(unittest.TestCase):
    def test_default_agent_loads_the_configured_local_hybrid_retriever(self) -> None:
        fake = FakeHybridRetriever({}, [])
        catalog_path = Path("catalog.jsonl")

        with patch.object(
            HybridRetriever,
            "from_local_artifact",
            return_value=fake,
        ) as factory:
            agent = Agent(catalog_path)

        self.assertIs(agent.retriever, fake)
        factory.assert_called_once_with(
            catalog_path=catalog_path,
            artifact_dir=Path("data/embeddings/multi-qa-minilm-l6-cos-v1-v1"),
            model_dir=MODEL_CACHE_DIR,
        )

    def test_candidate_adapter_preserves_product_identity_and_channel_evidence(self) -> None:
        product = catalog_product(0)
        catalog_by_asin = {"P000": product}
        retriever = FakeHybridRetriever(catalog_by_asin, [])
        agent = Agent("unused.jsonl", retriever=retriever)
        result = RetrievalResult(
            parent_asin="P000",
            retrieval_rank=1,
            rrf_score=0.04,
            bm25_rank=8,
            bm25_score=-3.25,
            dense_rank=2,
            dense_score=0.81,
        )

        candidate = agent._candidate_from_retrieval(result)

        self.assertEqual(candidate.parent_asin, "P000")
        self.assertIs(candidate.product, catalog_by_asin["P000"])
        self.assertEqual(candidate.retrieval_rank, 1)
        self.assertEqual(candidate.bm25_rank, 8)
        self.assertEqual(candidate.bm25_score, -3.25)
        self.assertEqual(candidate.dense_rank, 2)
        self.assertEqual(candidate.dense_score, 0.81)

    def test_agent_uses_intent_query_and_keeps_only_reranked_diagnostics(self) -> None:
        products = {
            "A": {**catalog_product(0), "parent_asin": "A"},
            "B": {**catalog_product(1), "parent_asin": "B"},
        }
        retriever = FakeHybridRetriever(
            products,
            [
                RetrievalResult("A", 1, 0.03, 4, -2.0, 1, 0.91),
                RetrievalResult("B", 2, 0.02, 1, -3.0, 7, 0.72),
            ],
        )
        agent = Agent("unused.jsonl", retriever=retriever)
        agent.reset("session", {"summary": "prefers comfort"})

        response = agent.respond(
            "session",
            "comfortable semantic shoe",
            turn=1,
            top_k=10,
        )

        self.assertEqual(retriever.calls, [("comfortable semantic shoe", 50)])
        self.assertEqual(len(agent.ranking_diagnostics("session")), 2)
        self.assertFalse(hasattr(agent, "_retrieval_results"))
        self.assertFalse(hasattr(agent, "_retrieval_diagnostics"))
        self.assertFalse(hasattr(agent, "last_retrieval_results"))
        self.assertEqual(
            set(response),
            {"message", "ask_attribute", "recommendations", "usage"},
        )

    def test_dense_disabled_matches_frozen_legacy_agent_characterization(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            catalog_path = Path(directory) / "catalog.jsonl"
            catalog_path.write_text(
                "".join(
                    json.dumps(catalog_product(index)) + "\n"
                    for index in range(60)
                ),
                encoding="utf-8",
            )
            bm25 = BM25Retriever(catalog_path)
            retriever = HybridRetriever(bm25, dense=None)
            agent = Agent(catalog_path, retriever=retriever)
            try:
                for query, frozen in LEGACY_CHARACTERIZATION.items():
                    with self.subTest(query=query):
                        expected_rows = legacy_bm25(catalog_path, query, 50)
                        expected_evidence = [
                            (parent_asin, rank, score)
                            for rank, (parent_asin, score) in enumerate(
                                expected_rows,
                                start=1,
                            )
                        ]
                        retrieval_results = retriever.retrieve(query, limit=50)
                        self.assertEqual(
                            [
                                (item.parent_asin, item.bm25_rank, item.bm25_score)
                                for item in retrieval_results
                            ],
                            expected_evidence,
                        )
                        self.assertTrue(
                            all(
                                item.retrieval_rank == item.bm25_rank
                                for item in retrieval_results
                            )
                        )

                        captured_candidates = []
                        real_rank_candidates = agent_module.rank_candidates

                        def capture_rank_candidates(intent, candidates, config):
                            captured_candidates.extend(candidates)
                            return real_rank_candidates(intent, candidates, config)

                        agent.reset("session", {"summary": "prefers comfort"})
                        with patch(
                            "starter.agent.rank_candidates",
                            side_effect=capture_rank_candidates,
                        ):
                            response = agent.respond(
                                "session",
                                query,
                                turn=1,
                                top_k=10,
                            )

                        self.assertEqual(
                            [candidate.parent_asin for candidate in captured_candidates],
                            [parent_asin for parent_asin, _, _ in expected_evidence],
                        )
                        self.assertTrue(
                            all(
                                candidate.retrieval_rank == candidate.bm25_rank
                                for candidate in captured_candidates
                            )
                        )
                        self.assertEqual(
                            [
                                item["parent_asin"]
                                for item in response["recommendations"]
                            ],
                            frozen["recommendations"],
                        )
                        self.assertEqual(
                            diagnostics_sha256(
                                agent.ranking_diagnostics("session")
                            ),
                            frozen["diagnostics_sha256"],
                        )
            finally:
                bm25.connection.close()


if __name__ == "__main__":
    unittest.main()
