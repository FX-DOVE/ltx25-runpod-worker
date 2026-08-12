import unittest
from pathlib import Path, PurePosixPath

from scripts.download_models import MULTIPART_CHUNK_BYTES, _safe_prefix
from src.model_manifest import PRODUCTION_MODEL_FILES, ModelFile, validate_manifest


class ModelManifestTests(unittest.TestCase):
    def test_exact_six_file_nvfp4_manifest(self):
        validate_manifest()
        self.assertEqual(6, len(PRODUCTION_MODEL_FILES))
        paths = [entry.path for entry in PRODUCTION_MODEL_FILES]
        self.assertEqual(1, sum("transformer-nvfp4" in path for path in paths))
        self.assertFalse(any("transformer-bf16" in path for path in paths))

    def test_paths_are_safe_and_relative(self):
        for entry in PRODUCTION_MODEL_FILES:
            self.assertFalse(PurePosixPath(entry.path).is_absolute())
            self.assertNotIn("..", PurePosixPath(entry.path).parts)
            resolved = entry.local_path(Path("models"))
            self.assertEqual(
                entry.path.replace("/", "\\"),
                str(resolved.relative_to(Path("models").resolve())),
            )

    def test_rejects_traversal(self):
        with self.assertRaises(ValueError):
            ModelFile("../secret.safetensors")

    def test_prefix_rejects_traversal(self):
        with self.assertRaises(ValueError):
            _safe_prefix("models/../outside")

    def test_parts_stay_below_runpod_limit(self):
        self.assertLess(MULTIPART_CHUNK_BYTES, 500 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
