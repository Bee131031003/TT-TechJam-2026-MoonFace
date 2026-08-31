from __future__ import annotations

from pathlib import Path

from starter.embedding import MODEL_CACHE_DIR
from starter.retrieval import HybridRetriever, RetrievalResult
from starter.reranker import (
    Candidate,
    RankedCandidate,
    ScoringConfig,
    intent_from_message,
    rank_candidates,
)


DEFAULT_ARTIFACT_DIR = Path("data/embeddings/multi-qa-minilm-l6-cos-v1-v1")


class Agent:
    """Hybrid candidate retrieval followed by deterministic local reranking."""

    def __init__(
        self,
        catalog_path: str | Path = "data/catalog.jsonl",
        scoring_config: ScoringConfig | None = None,
        retriever: HybridRetriever | None = None,
    ) -> None:
        self.catalog_path = Path(catalog_path)
        self.scoring_config = scoring_config or ScoringConfig()
        self.retriever = retriever or HybridRetriever.from_local_artifact(
            catalog_path=self.catalog_path,
            artifact_dir=DEFAULT_ARTIFACT_DIR,
            model_dir=MODEL_CACHE_DIR,
        )
        self.catalog_by_asin = self.retriever.catalog_by_asin
        self._sessions: dict[str, dict] = {}
        self._rankings: dict[str, list[RankedCandidate]] = {}

    def reset(self, session_id: str, user_profile: dict) -> None:
        # The profile is anonymized and may be used for personalization.
        self._sessions[session_id] = dict(user_profile)
        self._rankings.pop(session_id, None)

    def _candidate_from_retrieval(self, result: RetrievalResult) -> Candidate:
        return Candidate(
            parent_asin=result.parent_asin,
            product=self.catalog_by_asin[result.parent_asin],
            retrieval_rank=result.retrieval_rank,
            bm25_rank=result.bm25_rank,
            bm25_score=result.bm25_score,
            dense_rank=result.dense_rank,
            dense_score=result.dense_score,
        )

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
        intent = intent_from_message(user_message, self._sessions[session_id])
        retrieval_results = self.retriever.retrieve(intent.query, limit=50)
        candidates = [
            self._candidate_from_retrieval(item)
            for item in retrieval_results
        ]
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
