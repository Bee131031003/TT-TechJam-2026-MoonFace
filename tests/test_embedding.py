import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from starter.embedding import (
    EXPECTED_MODEL_IDENTITY,
    MODEL_MAX_TOKENS,
    LocalSentenceEncoder,
    normalize_embeddings,
    product_text_v1,
)


class EmbeddingBoundaryTest(unittest.TestCase):
    def test_product_text_v1_has_fixed_field_and_mapping_order(self) -> None:
        left = {
            "title": "  Trail   Shoe ",
            "categories": ["Shoes", "Outdoor"],
            "store": "Acme",
            "details": {"Size": "9", "Color": "Blue"},
            "features": ["Water resistant", "Lightweight"],
            "description": ["For wet trails"],
        }
        right = {**left, "details": {"Color": "Blue", "Size": "9"}}
        expected = (
            "title: Trail Shoe\n"
            "categories: Shoes Outdoor\n"
            "store: Acme\n"
            "details: Color Blue Size 9\n"
            "features: Water resistant Lightweight\n"
            "description: For wet trails"
        )
        self.assertEqual(product_text_v1(left), expected)
        self.assertEqual(product_text_v1(right), expected)

    def test_product_text_v1_omits_empty_fields(self) -> None:
        product = {
            "title": "Trail Shoe",
            "categories": ["", None, "   "],
            "store": "   ",
            "details": {"Color": ""},
            "features": [],
            "description": None,
        }

        self.assertEqual(product_text_v1(product), "title: Trail Shoe")

    def test_normalize_embeddings_returns_unit_float32_rows(self) -> None:
        result = normalize_embeddings(
            np.array([[3.0, 4.0], [0.0, 2.0]]), expected_rows=2
        )
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(result, axis=1), np.ones(2), atol=1e-5)

    def test_normalize_embeddings_rejects_bad_trust_boundary_values(self) -> None:
        for bad in (
            np.array([[0.0, 0.0]], dtype=np.float32),
            np.array([[np.nan, 1.0]], dtype=np.float32),
            np.array([[np.inf, 1.0]], dtype=np.float32),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    normalize_embeddings(bad)


class LocalSentenceEncoderTest(unittest.TestCase):
    def test_loads_validated_local_model_and_normalizes_encodings(self) -> None:
        class FakeSentenceTransformer:
            calls: list[tuple[str, bool, bool]] = []

            def __init__(
                self,
                model_path: str,
                *,
                local_files_only: bool,
                trust_remote_code: bool,
            ) -> None:
                self.calls.append((model_path, local_files_only, trust_remote_code))
                self.max_seq_length = None
                self.tokenizer = lambda texts, **kwargs: {
                    "input_ids": [list(range(513)) for _ in texts]
                }

            def encode_query(self, text: str, *, convert_to_numpy: bool) -> np.ndarray:
                assert text == "trail shoe"
                assert convert_to_numpy
                return np.array([3.0, 4.0])

            def encode_document(
                self, texts: list[str], *, convert_to_numpy: bool
            ) -> np.ndarray:
                assert texts == ["first", "second"]
                assert convert_to_numpy
                return np.array([[3.0, 4.0], [0.0, 2.0]])

        module = types.ModuleType("sentence_transformers")
        module.SentenceTransformer = FakeSentenceTransformer
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory)
            (model_path / "model_manifest.json").write_text(
                json.dumps(EXPECTED_MODEL_IDENTITY), encoding="utf-8"
            )
            with patch.dict(sys.modules, {"sentence_transformers": module}):
                encoder = LocalSentenceEncoder(model_path)

            self.assertEqual(encoder.identity, EXPECTED_MODEL_IDENTITY)
            self.assertEqual(
                FakeSentenceTransformer.calls,
                [(str(model_path), True, False)],
            )
            self.assertEqual(encoder.model.max_seq_length, MODEL_MAX_TOKENS)
            np.testing.assert_allclose(encoder.encode_query("trail shoe"), [[0.6, 0.8]])
            np.testing.assert_allclose(
                encoder.encode_documents(["first", "second"]),
                [[0.6, 0.8], [0.0, 1.0]],
            )
            self.assertEqual(encoder.token_counts(["first", "second"]), [513, 513])

    def test_rejects_mismatched_model_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory)
            manifest = {**EXPECTED_MODEL_IDENTITY, "model_revision": "wrong"}
            (model_path / "model_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                LocalSentenceEncoder(model_path)


class DownloadEmbeddingModelTest(unittest.TestCase):
    def test_direct_script_help_invocation_succeeds(self) -> None:
        result = subprocess.run(
            [sys.executable, "scripts/download_embedding_model.py", "--help"],
            cwd=Path(__file__).parents[1],
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--output", result.stdout)

    def test_downloads_the_pinned_model_to_the_requested_output(self) -> None:
        from scripts.download_embedding_model import main

        calls: list[dict[str, object]] = []

        def snapshot_download(**kwargs: object) -> None:
            calls.append(kwargs)
            Path(kwargs["local_dir"]).mkdir(parents=True, exist_ok=True)

        module = types.ModuleType("huggingface_hub")
        module.snapshot_download = snapshot_download
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "model"
            with patch.dict(sys.modules, {"huggingface_hub": module}):
                main(["--output", str(output)])

            self.assertEqual(
                calls,
                [
                    {
                        "repo_id": EXPECTED_MODEL_IDENTITY["model_repository"],
                        "revision": EXPECTED_MODEL_IDENTITY["model_revision"],
                        "local_dir": output,
                    }
                ],
            )
            self.assertEqual(
                (output / "model_manifest.json").read_text(encoding="utf-8"),
                json.dumps(EXPECTED_MODEL_IDENTITY, sort_keys=True) + "\n",
            )
