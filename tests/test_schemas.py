import unittest

from src.schemas import FRAME_COUNTS, RequestValidationError, parse_clip_request


class ClipRequestTests(unittest.TestCase):
    def test_t2v_maps_fixed_frames(self):
        for duration, frames in FRAME_COUNTS.items():
            request = parse_clip_request(
                {"task": "t2v", "prompt": "A shot", "duration_seconds": duration, "seed": 7}
            )
            self.assertEqual(frames, request.num_frames)
            self.assertEqual(1, frames % 8)

    def test_i2v_accepts_https_first_frame(self):
        request = parse_clip_request(
            {
                "task": "i2v",
                "prompt": "Move forward",
                "duration_seconds": 5,
                "image_url": "https://cdn.example.com/a.png",
                "image_strength": 0.7,
            }
        )
        self.assertEqual("i2v", request.task)
        self.assertEqual(0.7, request.image_strength)

    def test_unknown_field_is_rejected(self):
        with self.assertRaises(RequestValidationError):
            parse_clip_request(
                {"task": "t2v", "prompt": "x", "duration_seconds": 5, "width": 640}
            )

    def test_t2v_rejects_image_fields(self):
        with self.assertRaises(RequestValidationError):
            parse_clip_request(
                {
                    "task": "t2v",
                    "prompt": "x",
                    "duration_seconds": 5,
                    "image_url": "https://example.com/a.png",
                }
            )

    def test_i2v_requires_https(self):
        with self.assertRaises(RequestValidationError):
            parse_clip_request(
                {
                    "task": "i2v",
                    "prompt": "x",
                    "duration_seconds": 5,
                    "image_url": "http://example.com/a.png",
                }
            )


if __name__ == "__main__":
    unittest.main()
