from __future__ import annotations

import json
import io
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from starter.retrieval import ChannelHit, HybridRetriever


class FakeChannel:
    def __init__(self, hits: list[ChannelHit]) -> None:
        self.hits = hits
        self.calls: list[tuple[str, int]] = []
        self.catalog_by_asin: dict[str, dict] = {}

    def retrieve(self, query: str, limit: int) -> list[ChannelHit]:
        self.calls.append((query, limit))
        return self.hits[:limit]


class RetrievalDiagnosticsTest(unittest.TestCase):
    def test_aggregate_retrieval_uses_the_four_approved_metric_names(self) -> None:
        from scripts.retrieval_diagnostics import aggregate_retrieval

        records = [
            {
                "target_in_bm25": True,
                "target_in_dense": False,
                "target_in_union": True,
                "target_in_rrf": True,
            },
            {
                "target_in_bm25": False,
                "target_in_dense": True,
                "target_in_union": True,
                "target_in_rrf": True,
            },
            {
                "target_in_bm25": True,
                "target_in_dense": True,
                "target_in_union": True,
                "target_in_rrf": False,
            },
            {
                "target_in_bm25": False,
                "target_in_dense": False,
                "target_in_union": False,
                "target_in_rrf": False,
            },
        ]

        self.assertEqual(
            aggregate_retrieval(records),
            {
                "BM25 Candidate Recall@50": 0.5,
                "Dense Candidate Recall@50": 0.5,
                "UnionCoverage(BM25@50 ∪ Dense@50)": 0.75,
                "RRF Candidate Recall@50": 0.5,
                "query_count": 4,
            },
        )

    def test_capture_scores_channels_independently_and_cuts_rrf_to_50(self) -> None:
        from scripts.retrieval_diagnostics import capture_retrieval

        bm25 = FakeChannel([
            ChannelHit(f"B{index}", index + 1, float(-index))
            for index in range(50)
        ])
        dense = FakeChannel([
            *[
                ChannelHit(f"B{index}", rank, 1.0 - rank / 100.0)
                for rank, index in enumerate(range(25, 50), start=1)
            ],
            *[
                ChannelHit(f"D{index}", rank, 0.5 - index / 100.0)
                for index, rank in enumerate(range(26, 51))
            ],
        ])

        record = capture_retrieval(
            HybridRetriever(bm25, dense),
            "semantic shoe",
            "D24",
        )

        self.assertEqual(bm25.calls, [("semantic shoe", 50)])
        self.assertEqual(dense.calls, [("semantic shoe", 50)])
        self.assertEqual(record["union_size"], 75)
        self.assertTrue(record["target_in_union"])
        self.assertEqual(record["dense_target_rank"], 50)
        self.assertFalse(record["target_in_rrf"])
        self.assertIsNone(record["rrf_target_rank"])
        self.assertNotIn("Candidate Recall@100", record)
        for name in (
            "bm25_elapsed_seconds",
            "dense_elapsed_seconds",
            "fusion_elapsed_seconds",
            "total_elapsed_seconds",
        ):
            self.assertGreaterEqual(record[name], 0.0)

    def test_movement_summary_counts_direction_and_top_10_crossings(self) -> None:
        from scripts.retrieval_diagnostics import _movement_summary

        sessions = [{
            "turns": [
                {"eligible": True, "target_rank_before": 12, "target_rank_after_policy": 10},
                {"eligible": True, "target_rank_before": 10, "target_rank_after_policy": 11},
                {"eligible": True, "target_rank_before": 6, "target_rank_after_policy": 4},
                {"eligible": True, "target_rank_before": 5, "target_rank_after_policy": 5},
                {"eligible": False, "target_rank_before": 20, "target_rank_after_policy": 1},
                {"eligible": True, "target_rank_before": None, "target_rank_after_policy": None},
            ]
        }]

        self.assertEqual(_movement_summary(sessions), {
            "helpful_target_movements": 2,
            "harmful_target_movements": 1,
            "unchanged_target_ranks": 1,
            "promoted_into_top_10": 1,
            "demoted_out_of_top_10": 1,
        })

    def test_cli_writes_retrieval_official_rerank_latency_and_provenance(self) -> None:
        import scripts.retrieval_diagnostics as diagnostics

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            catalog_path = root / "catalog.jsonl"
            dataset_path = root / "public.jsonl"
            output_path = root / "diagnostics.json"
            product = {
                "parent_asin": "A",
                "title": "Running shoe",
                "categories": ["Shoes"],
            }
            sample = {
                "sample_id": "sample",
                "scenario_type": "buying",
                "user_profile": {},
                "ground_truth": {"parent_asin": "A"},
                "intent_card": {"hard_constraints": [], "soft_preferences": []},
                "behavior": {"scenario_type": "buying"},
            }
            catalog_path.write_text(json.dumps(product) + "\n", encoding="utf-8")
            dataset_path.write_text(json.dumps(sample) + "\n", encoding="utf-8")

            bm25 = FakeChannel([ChannelHit("A", 1, -1.0)])
            bm25.catalog_by_asin = {"A": product}
            dense = FakeChannel([ChannelHit("A", 1, 1.0)])
            dense.artifact = SimpleNamespace(metadata={
                "model_repository": "model",
                "model_revision": "revision",
                "tokenizer_repository": "tokenizer",
                "tokenizer_revision": "tokenizer-revision",
                "artifact_schema_version": 1,
                "embedding_dimension": 384,
                "vector_count": 1,
                "product_text_version": "product_text_v1",
                "model_max_tokens": 512,
                "normalization_policy": "float32_explicit_l2_v1",
                "normalization_tolerance": 1e-5,
                "dtype": "float32",
                "array_order": "C",
                "similarity_metric": "normalized_dot_product",
                "package_versions": {"numpy": "test"},
                "embeddings_sha256": "vectors-sha",
                "parent_asins_sha256": "asins-sha",
            })
            retriever = HybridRetriever(bm25, dense)

            with patch.object(
                diagnostics.HybridRetriever,
                "from_local_artifact",
                return_value=retriever,
            ):
                with redirect_stdout(io.StringIO()):
                    diagnostics.main([
                        "--catalog", str(catalog_path),
                        "--dataset", str(dataset_path),
                        "--artifact-dir", str(root / "artifact"),
                        "--model-dir", str(root / "model"),
                        "--output", str(output_path),
                    ])

            result = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(result["BM25 Candidate Recall@50"], 1.0)
        self.assertEqual(result["Dense Candidate Recall@50"], 1.0)
        self.assertEqual(result["UnionCoverage(BM25@50 ∪ Dense@50)"], 1.0)
        self.assertEqual(result["RRF Candidate Recall@50"], 1.0)
        self.assertEqual(result["official_metrics"]["hit_rate_at_10"], 1.0)
        self.assertEqual(result["official_metrics"]["scenario_metrics"]["buying"]["mrr"], 1.0)
        self.assertEqual(result["failure_attribution"], {
            "retrieval_failure_sessions": 0,
            "downstream_ranking_failure_sessions": 0,
        })
        self.assertEqual(result["rerank_diagnostics"]["counts"]["promoted_sessions"], 0)
        self.assertEqual(result["movement_diagnostics"], {
            "helpful_target_movements": 0,
            "harmful_target_movements": 0,
            "unchanged_target_ranks": 1,
            "promoted_into_top_10": 0,
            "demoted_out_of_top_10": 0,
        })
        self.assertIn("average_bm25_seconds", result["retrieval_latency"])
        self.assertEqual(result["model_artifact_identity"]["model_revision"], "revision")
        self.assertEqual(result["model_artifact_identity"]["package_versions"], {"numpy": "test"})
        self.assertEqual(result["provenance"]["baseline_commit"], "1ff4c70a9d6d2a7cb250a19ecf7a9eb5c63827f1")
        self.assertEqual(result["provenance"]["artifact_checksums"], {
            "embeddings_sha256": "vectors-sha",
            "parent_asins_sha256": "asins-sha",
        })


if __name__ == "__main__":
    unittest.main()
