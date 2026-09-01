import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import MappingProxyType
from unittest.mock import patch

import numpy as np

import scripts.build_dense_artifact as dense_artifact_script
from starter.embedding import (
    EXPECTED_MODEL_IDENTITY,
    MODEL_REPOSITORY,
    MODEL_REVISION,
    TOKENIZER_REPOSITORY,
    TOKENIZER_REVISION,
    product_text_v1,
)
from starter.dense_artifact import DenseArtifact, build_dense_artifact, load_dense_artifact


class FakeEncoder:
    identity = {
        "model_repository": MODEL_REPOSITORY,
        "model_revision": MODEL_REVISION,
        "tokenizer_repository": TOKENIZER_REPOSITORY,
        "tokenizer_revision": TOKENIZER_REVISION,
    }

    def __init__(self) -> None:
        self.document_batches: list[list[str]] = []

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        self.document_batches.append(list(texts))
        return np.asarray(
            [
                [len(text), sum(map(ord, text)) % 97 + 1, text.count(" ") + 1, 1.0]
                for text in texts
            ],
            dtype=np.float32,
        )

    def token_counts(self, texts: list[str]) -> list[int]:
        return [len(text.split()) for text in texts]


class DenseArtifactTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.catalog_path = self.root / "catalog.jsonl"
        self.artifact_dir = self.root / "artifact"
        self.products = [
            {"parent_asin": "C-3", "title": "third", "description": "third description"},
            {"parent_asin": "A-1", "title": "first", "features": ["light", "small"]},
            {"parent_asin": "B-2", "title": "second", "details": {"color": "blue"}},
        ]
        self._write_catalog(self.products)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _write_catalog(self, products: list[dict[str, object]]) -> None:
        self.catalog_path.write_text(
            "".join(json.dumps(product) + "\n" for product in products), encoding="utf-8"
        )

    def _build(self) -> FakeEncoder:
        encoder = FakeEncoder()
        build_dense_artifact(
            self.catalog_path,
            self.artifact_dir,
            encoder,
            expected_count=3,
            expected_dimension=4,
            batch_size=2,
        )
        return encoder

    def _load(self):
        return load_dense_artifact(
            self.catalog_path,
            self.artifact_dir,
            EXPECTED_MODEL_IDENTITY,
            expected_dimension=4,
        )

    def _metadata(self) -> dict[str, object]:
        return json.loads((self.artifact_dir / "metadata.json").read_text(encoding="utf-8"))

    def _write_metadata(self, metadata: dict[str, object]) -> None:
        (self.artifact_dir / "metadata.json").write_text(
            json.dumps(metadata, sort_keys=True) + "\n", encoding="utf-8"
        )

    def _sha256(self, path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _refresh_checksum(self, name: str) -> None:
        metadata = self._metadata()
        path = self.artifact_dir / name
        metadata[f"{path.stem}_sha256"] = self._sha256(path)
        self._write_metadata(metadata)

    def test_builds_sorted_aligned_artifact_with_independent_checksums(self) -> None:
        encoder = self._build()
        artifact = self._load()
        sorted_products = sorted(self.products, key=lambda product: product["parent_asin"])
        expected_texts = [product_text_v1(product) for product in sorted_products]

        self.assertEqual(artifact.parent_asins, ("A-1", "B-2", "C-3"))
        self.assertEqual(encoder.document_batches, [expected_texts[:2], expected_texts[2:]])
        expected_vectors = FakeEncoder().encode_documents(expected_texts)
        expected_vectors /= np.linalg.norm(expected_vectors, axis=1, keepdims=True)
        np.testing.assert_allclose(artifact.embeddings, expected_vectors)
        metadata = self._metadata()
        self.assertEqual(metadata["catalog_count"], 3)
        self.assertEqual(metadata["vector_count"], 3)
        self.assertEqual(metadata["asin_count"], 3)
        self.assertIn("embeddings_sha256", metadata)
        self.assertIn("parent_asins_sha256", metadata)
        self.assertFalse(any("row" in key and "sha" in key for key in metadata))

    def test_records_tokenizer_exact_truncation_metadata(self) -> None:
        self._write_catalog(
            [
                {
                    "parent_asin": "A-1",
                    "title": " ".join(["word"] * 510),
                    "categories": ["Shoes"],
                    "store": "Acme",
                },
                {"parent_asin": "B-2", "title": "second"},
                {"parent_asin": "C-3", "title": "third"},
            ]
        )

        self._build()

        truncation = self._metadata()["truncation"]
        self.assertEqual(truncation["count"], 1)
        self.assertAlmostEqual(truncation["percentage"], 100.0 / 3.0)
        self.assertEqual(truncation["p50"], 2.0)
        self.assertAlmostEqual(truncation["p90"], 412.4)
        self.assertAlmostEqual(truncation["p95"], 463.7)
        self.assertAlmostEqual(truncation["p99"], 504.74)
        self.assertEqual(truncation["maximum"], 515)
        self.assertEqual(
            truncation["affected_field_counts"],
            {
                "title": 0,
                "categories": 1,
                "store": 1,
                "details": 0,
                "features": 0,
                "description": 0,
            },
        )

    def test_rejects_invalid_build_inputs(self) -> None:
        for products, message in (
            ([{**self.products[0], "parent_asin": ""}], "parent_asin"),
            ([self.products[0], self.products[0], self.products[1]], "duplicate"),
        ):
            with self.subTest(message=message):
                self._write_catalog(products)
                with self.assertRaisesRegex(ValueError, message):
                    self._build()
        self._write_catalog(self.products)
        with self.assertRaisesRegex(ValueError, "expected_count"):
            build_dense_artifact(
                self.catalog_path, self.artifact_dir, FakeEncoder(), expected_count=4, expected_dimension=4
            )

    def test_load_rejects_metadata_and_catalog_corruption(self) -> None:
        self._build()
        cases = [
            ("model_revision", "wrong"),
            ("artifact_schema_version", "1"),
            ("product_text_version", "wrong"),
            ("product_fields", ["title"]),
            ("model_max_tokens", 7),
            ("normalization_policy", "wrong"),
            ("normalization_tolerance", 0.1),
        ]
        for field, value in cases:
            with self.subTest(field=field):
                metadata = self._metadata()
                metadata[field] = value
                self._write_metadata(metadata)
                with self.assertRaisesRegex(ValueError, field):
                    self._load()
                self._build()
        self.catalog_path.write_text(self.catalog_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "catalog_sha256"):
            self._load()

    def test_load_rejects_asin_content_and_checksum_corruption(self) -> None:
        self._build()
        asin_path = self.artifact_dir / "parent_asins.json"
        for asins, message in (
            (["B-2", "A-1", "C-3"], "sorted"),
            (["A-1", "B-2", "other"], "catalog"),
            (["A-1", "A-1", "C-3"], "duplicate"),
            (["A-1", 2, "C-3"], "string"),
        ):
            with self.subTest(message=message):
                asin_path.write_text(json.dumps(asins), encoding="utf-8")
                self._refresh_checksum("parent_asins.json")
                with self.assertRaisesRegex(ValueError, message):
                    self._load()
                self._build()
        metadata = self._metadata()
        metadata["parent_asins_sha256"] = "bad"
        self._write_metadata(metadata)
        with self.assertRaisesRegex(ValueError, "parent_asins_sha256"):
            self._load()

    def test_load_reports_first_asin_mismatch_without_dumping_id_lists(self) -> None:
        self._build()
        asin_path = self.artifact_dir / "parent_asins.json"
        asin_path.write_text(json.dumps(["A-1", "B-2", "D-4"]), encoding="utf-8")
        self._refresh_checksum("parent_asins.json")

        with self.assertRaises(ValueError) as raised:
            self._load()

        self.assertEqual(
            str(raised.exception),
            "parent_asins.json does not match current catalog IDs: "
            "expected_count 3; actual_count 3; first_difference_index 2; "
            "expected 'C-3'; actual 'D-4'",
        )

    def test_load_rejects_embedding_corruption_and_checksum(self) -> None:
        self._build()
        embeddings_path = self.artifact_dir / "embeddings.npy"
        cases = [
            (np.ones((3, 4), dtype=np.float64), "dtype"),
            (np.ones((3, 2, 2), dtype=np.float32), "two-dimensional"),
            (np.ones((3, 5), dtype=np.float32), "embedding_dimension"),
            (np.ones((2, 4), dtype=np.float32), "vector_count"),
            (np.full((3, 4), np.nan, dtype=np.float32), "finite"),
            (np.full((3, 4), np.inf, dtype=np.float32), "finite"),
            (np.zeros((3, 4), dtype=np.float32), "zero"),
            (np.full((3, 4), 0.6, dtype=np.float32), "norms"),
        ]
        for values, message in cases:
            with self.subTest(message=message):
                np.save(embeddings_path, values, allow_pickle=False)
                self._refresh_checksum("embeddings.npy")
                with self.assertRaisesRegex(ValueError, message):
                    self._load()
                self._build()
        metadata = self._metadata()
        metadata["embeddings_sha256"] = "bad"
        self._write_metadata(metadata)
        with self.assertRaisesRegex(ValueError, "embeddings_sha256"):
            self._load()

    def test_load_rejects_missing_artifact_files(self) -> None:
        self._build()
        for name in ("metadata.json", "embeddings.npy", "parent_asins.json"):
            with self.subTest(name=name):
                path = self.artifact_dir / name
                saved = path.read_bytes()
                path.unlink()
                with self.assertRaises(FileNotFoundError):
                    self._load()
                path.write_bytes(saved)

    def test_loaded_artifact_is_immutable(self) -> None:
        self._build()
        artifact = self._load()

        with self.assertRaises(TypeError):
            artifact.metadata["catalog_count"] = 7
        with self.assertRaises(ValueError):
            artifact.embeddings[0, 0] = 0.0
        del artifact

    def test_load_requires_complete_expected_model_identity(self) -> None:
        self._build()

        for identity in ({}, {"model_repository": MODEL_REPOSITORY}):
            with self.subTest(identity=identity):
                with self.assertRaisesRegex(ValueError, "expected_model_identity"):
                    load_dense_artifact(
                        self.catalog_path,
                        self.artifact_dir,
                        identity,
                        expected_dimension=4,
                    )


class BuildDenseArtifactCliTest(unittest.TestCase):
    def test_successful_build_serializes_frozen_truncation_metadata(self) -> None:
        embeddings = np.zeros((3, 4), dtype=np.float32)
        artifact = DenseArtifact(
            embeddings=embeddings,
            parent_asins=("A-1", "B-2", "C-3"),
            metadata=MappingProxyType(
                {
                    "truncation": MappingProxyType(
                        {
                            "count": 0,
                            "affected_field_counts": MappingProxyType({"title": 0}),
                        }
                    )
                }
            ),
        )
        output = io.StringIO()
        with (
            patch.object(dense_artifact_script, "LocalSentenceEncoder", return_value=FakeEncoder()),
            patch.object(dense_artifact_script, "build_dense_artifact", return_value=artifact),
            redirect_stdout(output),
        ):
            dense_artifact_script.main(
                ["--catalog", "tiny.jsonl", "--model-dir", "fake-model", "--output", "tiny-artifact"]
            )

        summary = json.loads(output.getvalue())
        self.assertEqual(summary["vector_count"], 3)
        self.assertEqual(summary["truncation"]["affected_field_counts"], {"title": 0})


if __name__ == "__main__":
    unittest.main()
