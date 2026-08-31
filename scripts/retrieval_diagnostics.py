from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import subprocess
from time import perf_counter

import evaluator.local_evaluator as official_evaluator
from scripts.rerank_diagnostics import aggregate_diagnostics, collect_diagnostics
from starter.agent import Agent, DEFAULT_ARTIFACT_DIR
from starter.dense_artifact import sha256_file
from starter.embedding import MODEL_CACHE_DIR
from starter.retrieval import HybridRetriever, fuse_rrf


BASELINE_COMMIT = "1ff4c70a9d6d2a7cb250a19ecf7a9eb5c63827f1"


def capture_retrieval(
    retriever: HybridRetriever,
    query: str,
    target_asin: str,
) -> dict:
    total_start = perf_counter()

    start = perf_counter()
    bm25_hits = retriever.bm25.retrieve(query, limit=50)
    bm25_elapsed = perf_counter() - start

    start = perf_counter()
    dense_hits = (
        []
        if retriever.dense is None
        else retriever.dense.retrieve(query, limit=50)
    )
    dense_elapsed = perf_counter() - start

    start = perf_counter()
    fused = fuse_rrf(
        bm25_hits,
        dense_hits,
        limit=50,
        rrf_k=retriever.rrf_k,
    )
    fusion_elapsed = perf_counter() - start

    def target_rank(hits: list) -> int | None:
        match = next((hit for hit in hits if hit.parent_asin == target_asin), None)
        if match is None:
            return None
        rank = getattr(match, "retrieval_rank", None)
        return int(rank if rank is not None else match.rank)

    bm25_rank = target_rank(bm25_hits)
    dense_rank = target_rank(dense_hits)
    rrf_rank = target_rank(fused)
    union = {
        hit.parent_asin
        for hit in (*bm25_hits, *dense_hits)
    }
    return {
        "target_in_bm25": bm25_rank is not None,
        "bm25_target_rank": bm25_rank,
        "target_in_dense": dense_rank is not None,
        "dense_target_rank": dense_rank,
        "target_in_union": target_asin in union,
        "union_size": len(union),
        "target_in_rrf": rrf_rank is not None,
        "rrf_target_rank": rrf_rank,
        "bm25_elapsed_seconds": bm25_elapsed,
        "dense_elapsed_seconds": dense_elapsed,
        "fusion_elapsed_seconds": fusion_elapsed,
        "total_elapsed_seconds": perf_counter() - total_start,
    }


def aggregate_retrieval(records: list[dict]) -> dict:
    count = len(records)

    def ratio(field: str) -> float:
        return (
            0.0
            if count == 0
            else round(sum(bool(record[field]) for record in records) / count, 6)
        )

    return {
        "BM25 Candidate Recall@50": ratio("target_in_bm25"),
        "Dense Candidate Recall@50": ratio("target_in_dense"),
        "UnionCoverage(BM25@50 ∪ Dense@50)": ratio("target_in_union"),
        "RRF Candidate Recall@50": ratio("target_in_rrf"),
        "query_count": count,
    }


def _failure_attribution(sessions: list[dict]) -> dict[str, int]:
    retrieval_failures = 0
    downstream_failures = 0
    for session in sessions:
        turns = [turn for turn in session["turns"] if turn["eligible"]]
        retrieved = any(turn["retrieval"]["target_in_rrf"] for turn in turns)
        final_hit = any(
            turn["target_rank_after_policy"] is not None
            and turn["target_rank_after_policy"] <= 10
            for turn in turns
        )
        if not retrieved:
            retrieval_failures += 1
        elif not final_hit:
            downstream_failures += 1
    return {
        "retrieval_failure_sessions": retrieval_failures,
        "downstream_ranking_failure_sessions": downstream_failures,
    }


def _movement_summary(sessions: list[dict]) -> dict[str, int]:
    helpful = harmful = unchanged = promoted = demoted = 0
    for session in sessions:
        for turn in session["turns"]:
            before = turn["target_rank_before"]
            after = turn["target_rank_after_policy"]
            if not turn["eligible"] or before is None or after is None:
                continue
            helpful += after < before
            harmful += after > before
            unchanged += after == before
            promoted += before > 10 and after <= 10
            demoted += before <= 10 and after > 10
    return {
        "helpful_target_movements": helpful,
        "harmful_target_movements": harmful,
        "unchanged_target_ranks": unchanged,
        "promoted_into_top_10": promoted,
        "demoted_out_of_top_10": demoted,
    }


def _latency_summary(records: list[dict]) -> dict[str, float | int]:
    def average(field: str) -> float:
        return 0.0 if not records else statistics.fmean(record[field] for record in records)

    return {
        "query_count": len(records),
        "average_bm25_seconds": average("bm25_elapsed_seconds"),
        "average_dense_seconds": average("dense_elapsed_seconds"),
        "average_fusion_seconds": average("fusion_elapsed_seconds"),
        "average_total_seconds": average("total_elapsed_seconds"),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Hybrid retrieval diagnostics")
    parser.add_argument("--catalog", default="data/catalog.jsonl")
    parser.add_argument("--dataset", default="data/public_set.jsonl")
    parser.add_argument("--artifact-dir", default=str(DEFAULT_ARTIFACT_DIR))
    parser.add_argument("--model-dir", default=str(MODEL_CACHE_DIR))
    parser.add_argument("--output", default="retrieval_diagnostics.json")
    args = parser.parse_args(argv)

    catalog_path = Path(args.catalog)
    dataset_path = Path(args.dataset)
    retriever = HybridRetriever.from_local_artifact(
        catalog_path=catalog_path,
        artifact_dir=Path(args.artifact_dir),
        model_dir=Path(args.model_dir),
    )
    agent = Agent(catalog_path, retriever=retriever)
    samples = official_evaluator.load_jsonl(dataset_path)
    catalog_ids, categories, products = official_evaluator.catalog_index(catalog_path)
    sessions = collect_diagnostics(
        agent,
        samples,
        catalog_ids,
        categories,
        products,
        retrieval_capture=lambda query, target: capture_retrieval(
            retriever,
            query,
            target,
        ),
    )
    records = [
        turn["retrieval"]
        for session in sessions
        for turn in session["turns"]
        if turn["eligible"]
    ]
    official_result = official_evaluator.evaluate(
        agent,
        samples,
        catalog_ids,
        categories,
        products,
    )
    metadata = retriever.dense.artifact.metadata
    identity_fields = (
        "artifact_schema_version",
        "model_repository",
        "model_revision",
        "tokenizer_repository",
        "tokenizer_revision",
    )
    report = {
        **aggregate_retrieval(records),
        "official_metrics": {
            key: value
            for key, value in official_result.items()
            if key != "sessions"
        },
        "failure_attribution": _failure_attribution(sessions),
        "rerank_diagnostics": aggregate_diagnostics(sessions),
        "movement_diagnostics": _movement_summary(sessions),
        "retrieval_latency": _latency_summary(records),
        "model_artifact_identity": {
            field: metadata[field]
            for field in (
                *identity_fields,
                "embedding_dimension",
                "vector_count",
                "product_text_version",
                "model_max_tokens",
                "normalization_policy",
                "normalization_tolerance",
                "dtype",
                "array_order",
                "similarity_metric",
            )
        } | {
            "package_versions": dict(metadata["package_versions"]),
        },
        "provenance": {
            "baseline_commit": BASELINE_COMMIT,
            "experiment_commit": subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).resolve().parents[1],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip(),
            "catalog_sha256": sha256_file(catalog_path),
            "dataset_sha256": sha256_file(dataset_path),
            "evaluator_sha256": sha256_file(Path(official_evaluator.__file__)),
            "artifact_checksums": {
                "embeddings_sha256": metadata["embeddings_sha256"],
                "parent_asins_sha256": metadata["parent_asins_sha256"],
            },
        },
    }
    Path(args.output).write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
