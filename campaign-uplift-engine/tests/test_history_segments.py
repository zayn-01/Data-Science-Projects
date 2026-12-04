import unittest

from src.history_segments import (
    history_segment_for_value,
    history_segment_matches_value,
)


class HistorySegmentTests(unittest.TestCase):
    def test_exact_boundaries_use_the_next_spend_band(self):
        self.assertEqual(history_segment_for_value(100.0), "2) $100 - $200")
        self.assertEqual(history_segment_for_value(200.0), "3) $200 - $350")
        self.assertEqual(history_segment_for_value(1000.0), "7) $1,000 +")

    def test_rejects_negative_non_finite_and_inconsistent_values(self):
        self.assertFalse(history_segment_matches_value(-1.0, "1) $0 - $100"))
        self.assertFalse(history_segment_matches_value(float("inf"), "7) $1,000 +"))
        self.assertFalse(history_segment_matches_value(150.0, "1) $0 - $100"))

        with self.assertRaisesRegex(ValueError, "finite, non-negative"):
            history_segment_for_value(float("nan"))


if __name__ == "__main__":
    unittest.main()
