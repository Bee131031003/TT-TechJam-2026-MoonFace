from __future__ import annotations

import unittest

from scripts.rerank_diagnostics import aggregate_diagnostics, select_representative_sessions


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


if __name__ == "__main__":
    unittest.main()
