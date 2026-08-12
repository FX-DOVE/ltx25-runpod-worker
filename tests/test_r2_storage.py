import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from src.config import Settings
from src.r2_storage import R2Storage, StorageError, build_object_key


class R2StorageTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings.from_env(
            {
                "R2_ENDPOINT_URL": "https://account.r2.cloudflarestorage.com",
                "R2_BUCKET": "clips",
                "R2_ACCESS_KEY_ID": "access",
                "R2_SECRET_ACCESS_KEY": "secret",
                "R2_PUBLIC_BASE_URL": "https://media.example.com",
            }
        )

    def test_key_does_not_accept_path_traversal(self):
        key = build_object_key("../../bad id")
        self.assertNotIn("..", key)
        self.assertTrue(key.endswith(".mp4"))

    def test_upload_is_head_verified(self):
        client = Mock()
        client.head_object.return_value = {"ContentLength": 3}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "x.mp4"
            path.write_bytes(b"abc")
            stored = R2Storage(self.settings, client).upload_verified(path, "clips/x.mp4")
        self.assertEqual("https://media.example.com/clips/x.mp4", stored.url)
        client.upload_file.assert_called_once()

    def test_size_mismatch_fails(self):
        client = Mock()
        client.head_object.return_value = {"ContentLength": 2}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "x.mp4"
            path.write_bytes(b"abc")
            with self.assertRaises(StorageError):
                R2Storage(self.settings, client).upload_verified(path, "clips/x.mp4")


if __name__ == "__main__":
    unittest.main()
