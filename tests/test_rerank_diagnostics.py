from __future__ import annotations

import unittest

from scripts.rerank_diagnostics import (
    aggregate_diagnostics,
    candidate_diagnostic,
    collect_diagnostics,
    select_representative_sessions,
)
from starter.reranker import Candidate, RerankIntent, rank_candidates


def ranked_candidate(retrieval_rank: int | None, bm25_rank: int | None):
    return rank_candidates(
        RerankIntent(query="shoe"),
        [
            Candidate(
                parent_asin="A",
                product={"parent_asin": "A", "title": "shoe"},
                retrieval_rank=retrieval_rank,
                bm25_rank=bm25_rank,
            )
        ],
    )[0]


class SingleRankingAgent:
    def __init__(self, retrieval_rank: int | None, bm25_rank: int | None) -> None:
        self.ranked = [ranked_candidate(retrieval_rank, bm25_rank)]

    def reset(self, session_id: str, user_profile: dict) -> None:
        pass

    def respond(self, session_id: str, user_message: str, turn: int, top_k: int) -> dict:
        return {
            "message": "ok",
            "ask_attribute": None,
            "recommendations": [{"parent_asin": "A"}],
        }

    def ranking_diagnostics(self, session_id: str):
        return self.ranked


class OrderedAgent(SingleRankingAgent):
    def __init__(self, events: list[str]) -> None:
        super().__init__(1, 1)
        self.events = events

    def respond(self, session_id: str, user_message: str, turn: int, top_k: int) -> dict:
        self.events.append("respond")
        return super().respond(session_id, user_message, turn, top_k)


class RerankDiagnosticsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.sessions = [
            {
                "sample_id": "promoted",
                "turns": [{
                    "eligible": True,
                    "target_in_candidate_pool": True,
                    "target_rank_before": 17,
                    "target_rank_after_base_score": 5,
                    "target_rank_after_policy": 4,
                }],
            },
            {
                "sample_id": "damaged",
                "turns": [{
                    "eligible": True,
                    "target_in_candidate_pool": True,
                    "target_rank_before": 6,
                    "target_rank_after_base_score": 12,
                    "target_rank_after_policy": 14,
                }],
            },
            {
                "sample_id": "absent",
                "turns": [{
                    "eligible": True,
                    "target_in_candidate_pool": False,
                    "target_rank_before": None,
                    "target_rank_after_base_score": None,
                    "target_rank_after_policy": None,
                }],
            },
            {
                "sample_id": "still_outside",
                "turns": [{
                    "eligible": True,
                    "target_in_candidate_pool": True,
                    "target_rank_before": 20,
                    "target_rank_after_base_score": 15,
                    "target_rank_after_policy": 15,
                }],
            },
        ]

    def test_aggregate_metrics_are_derived_from_completed_rankings(self) -> None:
        result = aggregate_diagnostics(self.sessions)

        self.assertEqual(result["session_count"], 4)
        self.assertEqual(result["candidate_recall_at_50"], 0.75)
        self.assertEqual(result["conditional_rerank_success_at_10"], 0.333333)
        self.assertEqual(result["promotion_at_10"], 0.5)
        self.assertEqual(result["damage_rate"], 1.0)
        self.assertEqual(result["average_target_rank_movement_after_base"], 3.666667)
        self.assertEqual(result["average_target_rank_movement_after_policy"], 3.333333)

    def test_representatives_include_promotion_damage_and_absence(self) -> None:
        representatives = select_representative_sessions(self.sessions, limit=5)

        self.assertEqual(
            [item["diagnostic_case"] for item in representatives[:3]],
            ["promoted_into_top_10", "damaged_out_of_top_10", "absent_from_candidate_pool"],
        )
        self.assertEqual(
            [item["sample_id"] for item in representatives[:3]],
            ["promoted", "damaged", "absent"],
        )

    def test_candidate_diagnostic_includes_fused_retrieval_rank(self) -> None:
        result = candidate_diagnostic(ranked_candidate(retrieval_rank=3, bm25_rank=9))

        self.assertEqual(result["retrieval_rank"], 3)
        self.assertEqual(result["original_bm25_rank"], 9)

    def test_target_rank_before_prefers_retrieval_rank_and_falls_back_to_bm25(self) -> None:
        sample = {
            "sample_id": "sample",
            "scenario_type": "buying",
            "user_profile": {},
            "ground_truth": {"parent_asin": "A"},
            "intent_card": {"hard_constraints": [], "soft_preferences": []},
            "behavior": {"scenario_type": "buying"},
        }
        arguments = ([sample], {"A"}, {"A": ["Shoes"]}, {"A": {"parent_asin": "A"}})

        fused = collect_diagnostics(SingleRankingAgent(3, 9), *arguments)
        legacy = collect_diagnostics(SingleRankingAgent(None, 9), *arguments)

        self.assertEqual(fused[0]["turns"][0]["target_rank_before"], 3)
        self.assertEqual(legacy[0]["turns"][0]["target_rank_before"], 9)

    def test_optional_retrieval_capture_runs_before_response_and_is_attached_to_turn(self) -> None:
        events: list[str] = []
        sample = {
            "sample_id": "sample",
            "scenario_type": "buying",
            "user_profile": {},
            "ground_truth": {"parent_asin": "A"},
            "intent_card": {"hard_constraints": [], "soft_preferences": []},
            "behavior": {"scenario_type": "buying"},
        }

        def capture(query: str, target: str) -> dict:
            events.append("capture")
            return {"query": query, "target": target}

        sessions = collect_diagnostics(
            OrderedAgent(events),
            [sample],
            {"A"},
            {"A": ["Shoes"]},
            {"A": {"parent_asin": "A"}},
            retrieval_capture=capture,
        )

        self.assertEqual(events, ["capture", "respond"])
        self.assertEqual(sessions[0]["turns"][0]["retrieval"]["target"], "A")


if __name__ == "__main__":
    unittest.main()
