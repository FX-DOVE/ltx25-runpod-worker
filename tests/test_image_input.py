import unittest

from src.image_input import ImageInputError, _is_public_ip, _validate_url_and_resolve


class ImageInputTests(unittest.TestCase):
    def test_private_and_special_ips_are_blocked(self):
        for address in ("127.0.0.1", "10.1.2.3", "169.254.1.1", "::1", "fc00::1"):
            self.assertFalse(_is_public_ip(address), address)

    def test_public_ips_are_allowed(self):
        self.assertTrue(_is_public_ip("8.8.8.8"))
        self.assertTrue(_is_public_ip("2606:4700:4700::1111"))

    def test_non_https_url_is_rejected_without_dns(self):
        with self.assertRaises(ImageInputError):
            _validate_url_and_resolve("http://example.com/a.png")

    def test_embedded_credentials_are_rejected(self):
        with self.assertRaises(ImageInputError):
            _validate_url_and_resolve("https://user:password@example.com/a.png")


if __name__ == "__main__":
    unittest.main()
