import unittest

from src.config import ConfigError, Settings


class SettingsTests(unittest.TestCase):
    def test_required_r2_values(self):
        with self.assertRaises(ConfigError):
            Settings.from_env({})

    def test_parses_safe_settings(self):
        settings = Settings.from_env(
            {
                "R2_ENDPOINT_URL": "https://account.r2.cloudflarestorage.com",
                "R2_BUCKET": "clips",
                "R2_ACCESS_KEY_ID": "access",
                "R2_SECRET_ACCESS_KEY": "secret",
            }
        )
        self.assertEqual("clips", settings.r2_bucket)
        self.assertEqual(20 * 1024 * 1024, settings.image_max_bytes)

    def test_rejects_insecure_endpoint(self):
        with self.assertRaises(ConfigError):
            Settings.from_env(
                {
                    "R2_ENDPOINT_URL": "http://example.com",
                    "R2_BUCKET": "clips",
                    "R2_ACCESS_KEY_ID": "access",
                    "R2_SECRET_ACCESS_KEY": "secret",
                }
            )


if __name__ == "__main__":
    unittest.main()
