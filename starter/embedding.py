import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np


MODEL_REPOSITORY = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
MODEL_REVISION = "b207367332321f8e44f96e224ef15bc607f4dbf0"
TOKENIZER_REPOSITORY = MODEL_REPOSITORY
TOKENIZER_REVISION = MODEL_REVISION
MODEL_DIMENSION = 384
MODEL_MAX_TOKENS = 512
NORMALIZATION_POLICY = "float32_explicit_l2_v1"
NORMALIZATION_TOLERANCE = 1e-5
PRODUCT_TEXT_VERSION = "product_text_v1"
PRODUCT_FIELDS = ("title", "categories", "store", "details", "features", "description")
MODEL_CACHE_DIR = Path(
    "data/models/multi-qa-minilm-l6-cos-v1/"
    "b207367332321f8e44f96e224ef15bc607f4dbf0"
)
EXPECTED_MODEL_IDENTITY = {
    "model_repository": MODEL_REPOSITORY,
    "model_revision": MODEL_REVISION,
    "tokenizer_repository": TOKENIZER_REPOSITORY,
    "tokenizer_revision": TOKENIZER_REVISION,
}


def _flatten_text(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        parts: list[str] = []
        for key in sorted(value, key=str):
            rendered_value = _flatten_text(value[key])
            if rendered_value:
                parts.extend(_flatten_text(key))
                parts.extend(rendered_value)
        return parts
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        parts: list[str] = []
        for item in value:
            parts.extend(_flatten_text(item))
        return parts
    text = " ".join(str(value).split())
    return [text] if text else []


def product_text_parts(product: Mapping[str, object]) -> list[tuple[str, str]]:
    parts = []
    for field in PRODUCT_FIELDS:
        rendered = " ".join(_flatten_text(product.get(field)))
        if rendered:
            parts.append((field, f"{field}: {rendered}"))
    return parts


def product_text_v1(product: Mapping[str, object]) -> str:
    return "\n".join(line for _, line in product_text_parts(product))


def normalize_embeddings(
    values: np.ndarray, expected_rows: int | None = None
) -> np.ndarray:
    result = np.asarray(values, dtype=np.float32)
    if result.ndim == 1:
        result = result.reshape(1, -1)
    if result.ndim != 2 or result.shape[1] == 0:
        raise ValueError("embeddings must be a nonempty two-dimensional array")
    if expected_rows is not None and result.shape[0] != expected_rows:
        raise ValueError("embedding row count does not match the expected count")
    if not np.isfinite(result).all():
        raise ValueError("embeddings must contain only finite values")

    norms = np.linalg.norm(result, axis=1)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("embeddings must have finite nonzero norms")
    result = np.ascontiguousarray(result / norms[:, np.newaxis], dtype=np.float32)
    normalized_norms = np.linalg.norm(result, axis=1)
    if not np.allclose(normalized_norms, 1.0, atol=NORMALIZATION_TOLERANCE, rtol=0.0):
        raise ValueError("embeddings could not be normalized within tolerance")
    return result


class LocalSentenceEncoder:
    def __init__(self, model_path: Path = MODEL_CACHE_DIR) -> None:
        model_path = Path(model_path)
        identity = json.loads((model_path / "model_manifest.json").read_text(encoding="utf-8"))
        if identity != EXPECTED_MODEL_IDENTITY:
            raise ValueError("model manifest does not match the required model identity")
        self.identity: dict[str, object] = identity

        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            str(model_path),
            local_files_only=True,
            trust_remote_code=False,
        )
        self.model.max_seq_length = MODEL_MAX_TOKENS

    def encode_query(self, text: str) -> np.ndarray:
        return normalize_embeddings(
            self.model.encode_query(text, convert_to_numpy=True), expected_rows=1
        )

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return normalize_embeddings(
            self.model.encode_document(texts, convert_to_numpy=True), expected_rows=len(texts)
        )

    def token_counts(self, texts: list[str]) -> list[int]:
        tokenized = self.model.tokenizer(
            texts,
            padding=False,
            truncation=False,
            add_special_tokens=True,
        )
        return [len(input_ids) for input_ids in tokenized["input_ids"]]
