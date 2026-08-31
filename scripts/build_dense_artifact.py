"""Command-line builder for the local dense embedding artifact."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from starter.dense_artifact import build_dense_artifact
from starter.embedding import MODEL_CACHE_DIR, LocalSentenceEncoder


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=Path("data/catalog.jsonl"))
    parser.add_argument("--model-dir", type=Path, default=MODEL_CACHE_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/embeddings/multi-qa-minilm-l6-cos-v1-v1"),
    )
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args(arguments)
    started = time.perf_counter()
    artifact = build_dense_artifact(
        args.catalog,
        args.output,
        LocalSentenceEncoder(args.model_dir),
        batch_size=args.batch_size,
    )
    print(
        json.dumps(
            {
                "catalog": str(args.catalog),
                "output": str(args.output),
                "embeddings_path": str(args.output / "embeddings.npy"),
                "parent_asins_path": str(args.output / "parent_asins.json"),
                "metadata_path": str(args.output / "metadata.json"),
                "vector_count": len(artifact.parent_asins),
                "embedding_dimension": int(artifact.embeddings.shape[1]),
                "truncation": artifact.metadata["truncation"],
                "elapsed_seconds": time.perf_counter() - started,
                "array_bytes": int(artifact.embeddings.nbytes),
            },
            sort_keys=True,
            default=dict,
        )
    )


if __name__ == "__main__":
    main()
