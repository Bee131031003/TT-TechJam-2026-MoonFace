import json
import unittest

import numpy as np

from starter.embedding import (
    EXPECTED_MODEL_IDENTITY,
    MODEL_CACHE_DIR,
    MODEL_DIMENSION,
)


class RealEmbeddingModelTests(unittest.TestCase):
    def test_pinned_model_uses_equivalent_encoding_routes(self) -> None:
        from sentence_transformers import SentenceTransformer

        manifest = json.loads(
            (MODEL_CACHE_DIR / "model_manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest, EXPECTED_MODEL_IDENTITY)
        model = SentenceTransformer(
            str(MODEL_CACHE_DIR),
            local_files_only=True,
            trust_remote_code=False,
        )
        texts = ["comfortable blue running shoes", "a warm wool winter coat"]

        plain = np.asarray(
            model.encode(texts, convert_to_numpy=True), dtype=np.float32
        )
        queries = np.asarray(
            model.encode_query(texts, convert_to_numpy=True), dtype=np.float32
        )
        documents = np.asarray(
            model.encode_document(texts, convert_to_numpy=True), dtype=np.float32
        )

        self.assertEqual(plain.shape, (2, MODEL_DIMENSION))
        self.assertTrue(np.isfinite(plain).all())
        np.testing.assert_allclose(
            np.linalg.norm(plain, axis=1),
            np.ones(2, dtype=np.float32),
            rtol=0.0,
            atol=1e-5,
        )
        np.testing.assert_allclose(plain, queries, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(plain, documents, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
