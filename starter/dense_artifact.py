"""Build and validate deterministic dense embedding artifacts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol
from types import MappingProxyType

import numpy as np

from starter.embedding import (
    MODEL_DIMENSION,
    MODEL_MAX_TOKENS,
    NORMALIZATION_POLICY,
    NORMALIZATION_TOLERANCE,
    PRODUCT_FIELDS,
    PRODUCT_TEXT_VERSION,
    normalize_embeddings,
    product_text_parts,
    product_text_v1,
)


class DocumentEncoder(Protocol):
    identity: Mapping[str, object]

    def encode_documents(self, texts: list[str]) -> np.ndarray: ...

    def token_counts(self, texts: list[str]) -> list[int]: ...


@dataclass(frozen=True)
class DenseArtifact:
    embeddings: np.ndarray
    parent_asins: tuple[str, ...]
    metadata: Mapping[str, Any]


_MODEL_IDENTITY_FIELDS = (
    "model_repository",
    "model_revision",
    "tokenizer_repository",
    "tokenizer_revision",
)


def _immutable_metadata(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _immutable_metadata(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_immutable_metadata(item) for item in value)
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_versions() -> dict[str, str | None]:
    names = ("numpy", "sentence-transformers", "transformers", "torch", "huggingface-hub")
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _load_products(catalog_path: Path) -> list[dict[str, object]]:
    products: list[dict[str, object]] = []
    asins: set[str] = set()
    with catalog_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                raise ValueError(f"catalog line {line_number} is blank")
            try:
                product = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"catalog line {line_number} is invalid JSON") from error
            if not isinstance(product, dict):
                raise ValueError(f"catalog line {line_number} must be a JSON object")
            asin = product.get("parent_asin")
            if not isinstance(asin, str) or not asin.strip():
                raise ValueError(f"catalog line {line_number} has missing or blank parent_asin")
            if asin in asins:
                raise ValueError(f"catalog has duplicate parent_asin: {asin!r}")
            asins.add(asin)
            products.append(product)
    return products


def _percentile(values: list[int], percentile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile)) if values else 0.0


def _truncation_summary(
    products: list[dict[str, object]], texts: list[str], encoder: DocumentEncoder
) -> dict[str, object]:
    token_counts = encoder.token_counts(texts)
    if len(token_counts) != len(products):
        raise ValueError("token_counts row count does not match catalog count")
    if any(not isinstance(count, (int, np.integer)) or isinstance(count, bool) for count in token_counts):
        raise ValueError("token_counts must return integer counts")
    field_counts: dict[str, int] = {field: 0 for field in PRODUCT_FIELDS}
    truncated_count = 0
    for product, count in zip(products, token_counts, strict=True):
        if count <= MODEL_MAX_TOKENS:
            continue
        truncated_count += 1
        parts = product_text_parts(product)
        cumulative_texts = ["\n".join(text for _, text in parts[:index]) for index in range(1, len(parts) + 1)]
        cumulative_counts = encoder.token_counts(cumulative_texts)
        if len(cumulative_counts) != len(parts):
            raise ValueError("token_counts row count does not match cumulative product text")
        affected = False
        for (field, _), cumulative_count in zip(parts, cumulative_counts, strict=True):
            if cumulative_count > MODEL_MAX_TOKENS:
                affected = True
            if affected:
                field_counts[field] += 1
    total = len(products)
    return {
        "count": truncated_count,
        "percentage": (100.0 * truncated_count / total) if total else 0.0,
        "p50": _percentile(token_counts, 50),
        "p90": _percentile(token_counts, 90),
        "p95": _percentile(token_counts, 95),
        "p99": _percentile(token_counts, 99),
        "maximum": max(token_counts, default=0),
        "affected_field_counts": field_counts,
        "model_max_tokens": MODEL_MAX_TOKENS,
    }


def build_dense_artifact(
    catalog_path: Path,
    output_dir: Path,
    encoder: DocumentEncoder,
    expected_count: int = 50_000,
    expected_dimension: int = MODEL_DIMENSION,
    batch_size: int = 256,
) -> DenseArtifact:
    """Encode a catalog into a deterministic, independently checksummed artifact."""
    catalog_path = Path(catalog_path)
    output_dir = Path(output_dir)
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive; actual {batch_size}")
    catalog_sha256 = sha256_file(catalog_path)
    products = _load_products(catalog_path)
    if len(products) != expected_count:
        raise ValueError(f"expected_count expected {expected_count}; actual {len(products)}")
    products.sort(key=lambda product: str(product["parent_asin"]))
    texts = [product_text_v1(product) for product in products]
    truncation_summary = _truncation_summary(products, texts, encoder)

    parent_asins: list[str] = []
    vector_batches: list[np.ndarray] = []
    for start in range(0, len(products), batch_size):
        batch = products[start : start + batch_size]
        batch_asins = [str(product["parent_asin"]) for product in batch]
        batch_texts = texts[start : start + batch_size]
        vectors = np.asarray(encoder.encode_documents(batch_texts))
        if vectors.ndim == 0 or vectors.shape[0] != len(batch_asins) or vectors.shape[0] != len(batch_texts):
            actual_rows = vectors.shape[0] if vectors.ndim else 0
            raise ValueError(
                f"encoder row count expected {len(batch_asins)}; actual {actual_rows}"
            )
        parent_asins.extend(batch_asins)
        vector_batches.append(vectors)

    embeddings = normalize_embeddings(np.concatenate(vector_batches, axis=0), expected_rows=expected_count)
    if embeddings.shape != (expected_count, expected_dimension):
        raise ValueError(
            f"embedding shape expected {(expected_count, expected_dimension)}; actual {embeddings.shape}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    embeddings_path = output_dir / "embeddings.npy"
    parent_asins_path = output_dir / "parent_asins.json"
    metadata_path = output_dir / "metadata.json"
    np.save(embeddings_path, embeddings, allow_pickle=False)
    parent_asins_path.write_text(json.dumps(parent_asins) + "\n", encoding="utf-8")
    metadata = {
        "artifact_schema_version": 1,
        "catalog_sha256": catalog_sha256,
        "catalog_count": len(products),
        **dict(encoder.identity),
        "embedding_dimension": int(embeddings.shape[1]),
        "vector_count": int(embeddings.shape[0]),
        "asin_count": len(parent_asins),
        "product_text_version": PRODUCT_TEXT_VERSION,
        "product_fields": list(PRODUCT_FIELDS),
        "model_max_tokens": MODEL_MAX_TOKENS,
        "normalization_policy": NORMALIZATION_POLICY,
        "normalization_tolerance": NORMALIZATION_TOLERANCE,
        "dtype": "float32",
        "array_order": "C",
        "similarity_metric": "normalized_dot_product",
        "build_command": "python -m scripts.build_dense_artifact",
        "embeddings_sha256": sha256_file(embeddings_path),
        "parent_asins_sha256": sha256_file(parent_asins_path),
        "python_version": platform.python_version(),
        "package_versions": package_versions(),
        "truncation": truncation_summary,
    }
    metadata_path.write_text(json.dumps(metadata, sort_keys=True) + "\n", encoding="utf-8")
    embeddings.setflags(write=False)
    return DenseArtifact(
        embeddings=embeddings,
        parent_asins=tuple(parent_asins),
        metadata=_immutable_metadata(metadata),
    )


def _required_integer(metadata: Mapping[str, Any], field: str) -> int:
    value = metadata.get(field)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{field} expected an integer; actual {value!r}")
    return value


def _require_metadata_value(metadata: Mapping[str, Any], field: str, expected: object) -> None:
    actual = metadata.get(field)
    if actual != expected:
        raise ValueError(f"{field} expected {expected!r}; actual {actual!r}")


def load_dense_artifact(
    catalog_path: Path,
    artifact_dir: Path,
    expected_model_identity: Mapping[str, object],
    expected_dimension: int = MODEL_DIMENSION,
) -> DenseArtifact:
    """Load an artifact only after every provenance and alignment check succeeds."""
    catalog_path = Path(catalog_path)
    artifact_dir = Path(artifact_dir)
    metadata_path = artifact_dir / "metadata.json"
    embeddings_path = artifact_dir / "embeddings.npy"
    parent_asins_path = artifact_dir / "parent_asins.json"
    for path in (metadata_path, embeddings_path, parent_asins_path):
        if not path.is_file():
            raise FileNotFoundError(f"artifact file is missing: {path}")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"metadata.json is invalid JSON: {error}") from error
    if not isinstance(metadata, dict):
        raise ValueError("metadata.json expected an object")
    if not isinstance(expected_model_identity, Mapping) or set(expected_model_identity) != set(
        _MODEL_IDENTITY_FIELDS
    ):
        raise ValueError(
            "expected_model_identity expected exactly "
            f"{list(_MODEL_IDENTITY_FIELDS)!r}; actual {expected_model_identity!r}"
        )
    schema_version = _required_integer(metadata, "artifact_schema_version")
    if schema_version != 1:
        raise ValueError(f"artifact_schema_version expected 1; actual {schema_version!r}")
    _require_metadata_value(metadata, "catalog_sha256", sha256_file(catalog_path))
    for field in _MODEL_IDENTITY_FIELDS:
        _require_metadata_value(metadata, field, expected_model_identity[field])
    _require_metadata_value(metadata, "product_text_version", PRODUCT_TEXT_VERSION)
    _require_metadata_value(metadata, "product_fields", list(PRODUCT_FIELDS))
    _require_metadata_value(metadata, "model_max_tokens", MODEL_MAX_TOKENS)
    _require_metadata_value(metadata, "normalization_policy", NORMALIZATION_POLICY)
    _require_metadata_value(metadata, "normalization_tolerance", NORMALIZATION_TOLERANCE)
    _require_metadata_value(metadata, "dtype", "float32")
    _require_metadata_value(metadata, "array_order", "C")
    _require_metadata_value(metadata, "similarity_metric", "normalized_dot_product")
    _require_metadata_value(metadata, "embeddings_sha256", sha256_file(embeddings_path))
    _require_metadata_value(metadata, "parent_asins_sha256", sha256_file(parent_asins_path))

    try:
        parent_asins = json.loads(parent_asins_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"parent_asins.json is invalid JSON: {error}") from error
    if not isinstance(parent_asins, list):
        raise ValueError(f"parent_asins.json expected a list; actual {type(parent_asins).__name__}")
    if any(not isinstance(asin, str) for asin in parent_asins):
        raise ValueError("parent_asins.json expected only string ASIN values")
    if len(set(parent_asins)) != len(parent_asins):
        raise ValueError("parent_asins.json has duplicate ASIN values")
    if parent_asins != sorted(parent_asins):
        raise ValueError("parent_asins.json ASIN values must be sorted")
    catalog_products = _load_products(catalog_path)
    catalog_asins = sorted(str(product["parent_asin"]) for product in catalog_products)
    if parent_asins != catalog_asins:
        first_difference_index = next(
            (
                index
                for index, (expected, actual) in enumerate(zip(catalog_asins, parent_asins))
                if expected != actual
            ),
            min(len(catalog_asins), len(parent_asins)),
        )
        expected_asin = (
            catalog_asins[first_difference_index]
            if first_difference_index < len(catalog_asins)
            else None
        )
        actual_asin = (
            parent_asins[first_difference_index]
            if first_difference_index < len(parent_asins)
            else None
        )
        raise ValueError(
            "parent_asins.json does not match current catalog IDs: "
            f"expected_count {len(catalog_asins)}; actual_count {len(parent_asins)}; "
            f"first_difference_index {first_difference_index}; "
            f"expected {expected_asin!r}; actual {actual_asin!r}"
        )

    embeddings = np.load(embeddings_path, mmap_mode="r", allow_pickle=False)
    if embeddings.dtype != np.dtype(np.float32):
        raise ValueError(f"embeddings.npy dtype expected float32; actual {embeddings.dtype}")
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings.npy expected two-dimensional array; actual {embeddings.ndim} dimensions")
    if not embeddings.flags.c_contiguous:
        raise ValueError("embeddings.npy array_order expected C-contiguous; actual non-C-contiguous")
    catalog_count = len(catalog_asins)
    for field, actual in (
        ("catalog_count", catalog_count),
        ("vector_count", int(embeddings.shape[0])),
        ("asin_count", len(parent_asins)),
        ("embedding_dimension", int(embeddings.shape[1])),
    ):
        expected = _required_integer(metadata, field)
        if expected != actual:
            raise ValueError(f"{field} expected {expected}; actual {actual}")
    if embeddings.shape[0] != len(parent_asins):
        raise ValueError(
            f"embeddings.npy row count expected ASIN count {len(parent_asins)}; actual {embeddings.shape[0]}"
        )
    if embeddings.shape[1] != expected_dimension:
        raise ValueError(
            f"embeddings.npy dimension expected {expected_dimension}; actual {embeddings.shape[1]}"
        )
    if not np.isfinite(embeddings).all():
        raise ValueError("embeddings.npy must contain only finite values")
    norms = np.linalg.norm(embeddings, axis=1)
    if np.any(norms == 0):
        raise ValueError("embeddings.npy has zero vectors")
    tolerance = metadata["normalization_tolerance"]
    if not np.allclose(norms, 1.0, atol=tolerance, rtol=0.0):
        raise ValueError(
            f"embeddings.npy row norms expected 1 within tolerance {tolerance}; actual range "
            f"{float(norms.min())}..{float(norms.max())}"
        )
    return DenseArtifact(
        embeddings=embeddings,
        parent_asins=tuple(parent_asins),
        metadata=_immutable_metadata(metadata),
    )
