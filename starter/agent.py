from __future__ import annotations

from pathlib import Path

from starter.retrieval import BM25Retriever, HybridRetriever
from starter.reranker import (
    Candidate,
    RankedCandidate,
    ScoringConfig,
    intent_from_message,
    rank_candidates,
)


class Agent:
    """BM25 candidate retrieval followed by deterministic local reranking."""

    def __init__(
        self,
        catalog_path: str | Path = "data/catalog.jsonl",
        scoring_config: ScoringConfig | None = None,
    ) -> None:
        self.catalog_path = Path(catalog_path)
        self.scoring_config = scoring_config or ScoringConfig()
        self.retriever = HybridRetriever(BM25Retriever(self.catalog_path))
        self.catalog_by_asin = self.retriever.catalog_by_asin
        self._sessions: dict[str, dict] = {}
        self._rankings: dict[str, list[RankedCandidate]] = {}

    def reset(self, session_id: str, user_profile: dict) -> None:
        # The profile is anonymized and may be used for personalization.
        self._sessions[session_id] = dict(user_profile)
        self._rankings.pop(session_id, None)

    def _retrieve_bm25_candidates(self, user_message: str, limit: int) -> list[Candidate]:
        results = self.retriever.retrieve(user_message, limit)
        return [
            Candidate(
                parent_asin=result.parent_asin,
                product=self.retriever.catalog_by_asin[result.parent_asin],
                bm25_rank=result.bm25_rank,
                bm25_score=result.bm25_score,
            )
            for result in results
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
