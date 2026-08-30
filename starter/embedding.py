from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

# Load embedding model once (lazy loading)
_MODEL = None


def _get_model() -> SentenceTransformer:
    """Lazy load the embedding model."""
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _MODEL


def _text(value: object) -> str:
    """Convert product field to text for embedding."""
    if value is None:
        return ""
    if isinstance(value, dict):
        return " ".join(f"{key} {item}" for key, item in value.items())
    if isinstance(value, list):
        return " ".join(str(item) for item in value)
    return str(value)


def encode_candidate(candidate: dict) -> np.ndarray:
    """
    Encode a single candidate's product data to a dense vector.
    
    Args:
        candidate: Dict with keys "product" containing product metadata
        
    Returns:
        np.ndarray: Embedding vector of shape (384,) for all-MiniLM-L6-v2
    """
    model = _get_model()
    product = candidate.get("product", {})
    
    # Combine searchable fields with weights
    text_parts = [
        _text(product.get("title")) * 3,        # Title is most important
        _text(product.get("categories")) * 2,   # Categories second
        _text(product.get("features")) * 2,
        _text(product.get("details")),
        _text(product.get("description")),
        _text(product.get("store")),
    ]
    
    combined_text = " ".join(text_parts).strip()
    if not combined_text:
        combined_text = candidate.get("parent_asin", "unknown")
    
    embedding = model.encode(combined_text, convert_to_numpy=True)
    return embedding


def encode_query(query: str) -> np.ndarray:
    """
    Encode a search query to a dense vector.
    
    Args:
        query: User search query string
        
    Returns:
        np.ndarray: Embedding vector of shape (384,)
    """
    model = _get_model()
    embedding = model.encode(query, convert_to_numpy=True)
    return embedding


def compute_cosine_similarity(query_embedding: np.ndarray, 
                             candidate_embedding: np.ndarray) -> float:
    """
    Compute cosine similarity between two embeddings.
    
    Args:
        query_embedding: Query embedding vector
        candidate_embedding: Candidate product embedding vector
        
    Returns:
        float: Cosine similarity score in range [-1, 1], typically [0, 1] for text
    """
    norm_query = np.linalg.norm(query_embedding)
    norm_candidate = np.linalg.norm(candidate_embedding)
    
    if norm_query < 1e-10 or norm_candidate < 1e-10:
        return 0.0
    
    similarity = np.dot(query_embedding, candidate_embedding) / (norm_query * norm_candidate)
    return float(similarity)


def rank_candidates_by_dense(
    candidates: list[dict],
    query: str,
    top_k: int = 50,
) -> list[dict]:
    """
    Rank candidates by dense semantic similarity to query.
    Populates dense_rank and dense_score fields in candidates.
    
    Args:
        candidates: List of candidate dicts with "product" and "parent_asin"
        query: Search query string
        top_k: Number of top candidates to rank (default 50)
        
    Returns:
        list[dict]: Candidates with populated dense_rank and dense_score,
                   sorted by dense_score descending
    """
    if not candidates:
        return []
    
    query_embedding = encode_query(query)
    
    # Compute scores for all candidates
    scored = []
    for candidate in candidates:
        candidate_embedding = encode_candidate(candidate)
        score = compute_cosine_similarity(query_embedding, candidate_embedding)
        scored.append((candidate, score))
    
    # Sort by score descending
    scored.sort(key=lambda x: x[1], reverse=True)
    
    # Assign ranks and scores, take top_k
    result = []
    for rank, (candidate, score) in enumerate(scored[:top_k], start=1):
        updated = candidate.copy()
        updated["dense_rank"] = rank
        updated["dense_score"] = score
        result.append(updated)
    
    return result


def batch_encode_candidates(candidates: list[dict]) -> list[np.ndarray]:
    """
    Efficiently encode multiple candidates using batch processing.
    Useful for pre-computing embeddings for the entire catalog.
    
    Args:
        candidates: List of candidate dicts
        
    Returns:
        list[np.ndarray]: List of embedding vectors
    """
    model = _get_model()
    
    texts = []
    for candidate in candidates:
        product = candidate.get("product", {})
        text_parts = [
            _text(product.get("title")) * 3,
            _text(product.get("categories")) * 2,
            _text(product.get("features")) * 2,
            _text(product.get("details")),
            _text(product.get("description")),
            _text(product.get("store")),
        ]
        combined_text = " ".join(text_parts).strip()
        if not combined_text:
            combined_text = candidate.get("parent_asin", "unknown")
        texts.append(combined_text)
    
    # Batch encode for efficiency
    embeddings = model.encode(texts, convert_to_numpy=True, batch_size=32)
    return embeddings


def batch_score_candidates(
    candidates: list[dict],
    query: str,
    candidate_embeddings: list[np.ndarray],
) -> list[dict]:
    """
    Score multiple candidates using pre-computed embeddings.
    Useful when embeddings are pre-cached.
    
    Args:
        candidates: List of candidate dicts
        query: Search query
        candidate_embeddings: Pre-computed embedding vectors for candidates
        
    Returns:
        list[dict]: Candidates with dense_score populated, sorted descending
    """
    if not candidates or not candidate_embeddings:
        return []
    
    query_embedding = encode_query(query)
    
    scored = []
    for candidate, emb in zip(candidates, candidate_embeddings):
        score = compute_cosine_similarity(query_embedding, emb)
        scored.append((candidate, score))
    
    scored.sort(key=lambda x: x[1], reverse=True)
    
    result = []
    for rank, (candidate, score) in enumerate(scored, start=1):
        updated = candidate.copy()
        updated["dense_rank"] = rank
        updated["dense_score"] = score
        result.append(updated)
    
    return result