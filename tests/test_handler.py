import unittest
from unittest.mock import Mock, patch

from src.config import Settings
from src.handler import configure, handler
from src.media_validation import MediaInfo
from src.r2_storage import StoredObject


class HandlerTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings.from_env(
            {
                "R2_ENDPOINT_URL": "https://account.r2.cloudflarestorage.com",
                "R2_BUCKET": "clips",
                "R2_ACCESS_KEY_ID": "access",
                "R2_SECRET_ACCESS_KEY": "secret",
            }
        )
        self.runtime = Mock()
        self.storage = Mock()
        self.storage.upload_verified.return_value = StoredObject(
            key="clips/a.mp4", url="https://signed.example/a"
        )
        configure(self.settings, self.runtime, self.storage)

    @patch("src.handler.validate_mp4")
    def test_success(self, validate):
        validate.return_value = MediaInfo(3, 1280, 704, 5.0, "h264", "aac")

        def write_output(_request, output_path, _image_path):
            output_path.write_bytes(b"abc")

        self.runtime.generate.side_effect = write_output
        result = handler(
            {
                "id": "job-1",
                "input": {"task": "t2v", "prompt": "A shot", "duration_seconds": 5, "seed": 1},
            }
        )
        self.assertEqual("completed", result["status"])
        self.assertTrue(result["audio"])
        self.assertEqual(1280, result["width"])

    def test_validation_error_is_sanitized(self):
        result = handler({"id": "job-2", "input": {"task": "t2v"}})
        self.assertEqual("INVALID_REQUEST", result["error"]["code"])
        self.runtime.generate.assert_not_called()

    def test_generation_exception_is_not_returned(self):
        from src.ltx_runtime import GenerationError

        self.runtime.generate.side_effect = GenerationError("secret internal path")
        result = handler(
            {
                "id": "job-3",
                "input": {"task": "t2v", "prompt": "A shot", "duration_seconds": 5},
            }
        )
        self.assertEqual("GENERATION_FAILED", result["error"]["code"])
        self.assertNotIn("secret", str(result))


if __name__ == "__main__":
    unittest.main()
