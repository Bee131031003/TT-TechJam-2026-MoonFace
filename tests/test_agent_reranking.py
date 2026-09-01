from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from starter.agent import Agent, extract_conversation_intent
from starter.retrieval import BM25Retriever, HybridRetriever
from tests.test_retrieval import legacy_bm25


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


class AgentRerankingIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.catalog_path = Path(self.directory.name) / "catalog.jsonl"
        rows = [catalog_product(index) for index in range(60)]
        self.catalog_path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )
        self.agent = Agent(
            self.catalog_path,
            retriever=HybridRetriever(BM25Retriever(self.catalog_path), dense=None),
        )
        self.agent.reset("session", {"summary": "prefers comfort"})

    def tearDown(self) -> None:
        self.agent.retriever.bm25.connection.close()
        self.directory.cleanup()

    def test_agent_retrieves_fifty_candidates_but_returns_only_top_k(self) -> None:
        response = self.agent.respond("session", "comfortable shoe", turn=1, top_k=10)
        diagnostics = self.agent.ranking_diagnostics("session")

        self.assertEqual(len(diagnostics), 50)
        self.assertEqual(len(response["recommendations"]), 10)
        self.assertEqual(
            [item["parent_asin"] for item in response["recommendations"]],
            [item.candidate.parent_asin for item in diagnostics[:10]],
        )

    def test_candidates_preserve_catalog_metadata_and_raw_bm25_values(self) -> None:
        self.agent.respond("session", "comfortable shoe", turn=1, top_k=10)

        first = self.agent.ranking_diagnostics("session")[0].candidate

        self.assertIn("title", first.product)
        self.assertIn("features", first.product)
        self.assertIsInstance(first.product["price"], float)
        self.assertIsNotNone(first.bm25_score)
        self.assertGreaterEqual(first.bm25_rank or 0, 1)

    def test_candidate_adapter_preserves_all_legacy_bm25_hits_and_scores(self) -> None:
        candidates = [
            self.agent._candidate_from_retrieval(result)
            for result in self.agent.retriever.retrieve(
                "comfortable shoe",
                limit=50,
            )
        ]
        expected = legacy_bm25(self.catalog_path, "comfortable shoe", 50)

        self.assertEqual(
            [(candidate.parent_asin, candidate.bm25_rank) for candidate in candidates],
            [(parent_asin, rank) for rank, (parent_asin, _) in enumerate(expected, start=1)],
        )
        self.assertEqual(len(candidates), 50)
        self.assertEqual(
            [candidate.bm25_score for candidate in candidates],
            [score for _, score in expected],
        )

    def test_top_k_does_not_reduce_internal_candidate_pool(self) -> None:
        response = self.agent.respond("session", "shoe", turn=1, top_k=3)

        self.assertEqual(len(response["recommendations"]), 3)
        self.assertEqual(len(self.agent.ranking_diagnostics("session")), 50)

    def test_empty_retrieval_clears_diagnostics(self) -> None:
        self.agent.reset("session_empty", {})
        response = self.agent.respond("session_empty", "a and the", turn=1, top_k=10)

        self.assertEqual(response["recommendations"], [])
        self.assertEqual(self.agent.ranking_diagnostics("session_empty"), [])

    def test_extracts_hard_constraints_and_exclusions_from_message(self) -> None:
        intent = extract_conversation_intent(
            "I need black leather shoes under $100 and avoid Nike.",
            {"category": None, "material": None, "color": None, "budget": None},
        )

        self.assertEqual(intent["hard_constraints"]["color"], ["black"])
        self.assertEqual(intent["hard_constraints"]["material"], ["leather"])
        self.assertEqual(intent["hard_constraints"]["budget"], 100.0)
        self.assertEqual(intent["excluded"]["brand"], ["nike"])

    def test_tracks_user_palette_and_boundary_preferences(self) -> None:
        response = self.agent.respond(
            "session",
            "I don't care about color or size, but I prefer white sneakers.",
            turn=1,
            top_k=5,
        )

        self.assertEqual(
            set(response),
            {"message", "ask_attribute", "recommendations", "usage"},
        )
        intent = self.agent.last_intent("session")
        self.assertIsNotNone(intent)
        state = intent["conversation_state"]
        self.assertEqual(state["hard_constraints"]["color"], [])
        self.assertEqual(state["soft_preferences"]["color"], ["white"])
        self.assertEqual(state["excluded"]["color"], [])
        self.assertIn("color", state["state"])
        self.assertIn("size", state["state"])

    def test_multi_turn_accumulation_preserves_cumulative_query_and_budget(self) -> None:
        self.agent.respond("session", "I want running shoes", turn=1, top_k=5)
        self.agent.respond("session", "preferably black", turn=2, top_k=5)
        self.agent.respond("session", "under $100", turn=3, top_k=5)

        state = self.agent.conversation_state("session")
        self.assertEqual(state["category"], "shoes")
        self.assertEqual(state["color"], "black")
        self.assertEqual(state["budget"], 100.0)

        intent = self.agent.last_intent("session")
        self.assertIsNotNone(intent)
        # Check cumulative query
        self.assertIn("running", self.agent._message_history["session"][0])
        self.assertIn("black", self.agent._message_history["session"][1])
        self.assertIn("100", self.agent._message_history["session"][2])

    def test_intent_override_replaces_obsolete_preference(self) -> None:
        self.agent.respond("session", "I want black running shoes", turn=1, top_k=5)
        state_t1 = self.agent.conversation_state("session")
        self.assertEqual(state_t1["color"], "black")

        self.agent.respond("session", "actually, ignore my earlier preference. instead, i want white sneakers", turn=2, top_k=5)
        state_t2 = self.agent.conversation_state("session")
        self.assertEqual(state_t2["color"], "white")

        # Verify active message history no longer contains obsolete black
        active_text = " ".join(self.agent._message_history["session"])
        self.assertIn("white", active_text)
        self.assertNotIn("black", active_text)

    def test_session_isolation_preserves_independent_state(self) -> None:
        self.agent.reset("session_a", {})
        self.agent.reset("session_b", {})

        self.agent.respond("session_a", "I want black boots", turn=1, top_k=5)
        self.agent.respond("session_b", "I want red dresses", turn=1, top_k=5)

        state_a = self.agent.conversation_state("session_a")
        state_b = self.agent.conversation_state("session_b")

        self.assertEqual(state_a["color"], "black")
        self.assertEqual(state_b["color"], "red")
        self.assertNotIn("red", " ".join(self.agent._message_history["session_a"]))
        self.assertNotIn("black", " ".join(self.agent._message_history["session_b"]))


if __name__ == "__main__":
    unittest.main()
