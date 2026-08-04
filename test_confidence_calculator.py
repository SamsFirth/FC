import unittest
from datetime import date, datetime

from confidence_calculator import (
    calculate_confidence,
    normalize_ranges,
    parse_compact_date,
    parse_validity_interval,
    run_interactive,
)


BASE = datetime(2026, 8, 4, 12, 0, 0).timestamp()


def fixed_clock():
    return BASE


class ConfidenceCalculationTests(unittest.TestCase):
    def test_parses_only_strict_eight_digit_dates(self):
        self.assertEqual(parse_compact_date("20250803"), date(2025, 8, 3))
        for invalid in ("2025-08-03", "２０２５０８０３", "20250230", ""):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_compact_date(invalid)

    def test_merges_overlapping_and_adjacent_ranges(self):
        self.assertEqual(
            normalize_ranges(
                [
                    (date(2025, 7, 1), date(2025, 12, 30)),
                    (date(2025, 1, 1), date(2025, 6, 30)),
                ]
            ),
            [(date(2025, 1, 1), date(2025, 12, 30))],
        )

    def test_merges_adjacent_ranges_before_validity_overlap(self):
        score = calculate_confidence(
            [["20250101", "20250630"], ["20250630", "20251230"]],
            "20250501",
            "20250803",
            "20250101",
            clock=fixed_clock,
        )
        self.assertEqual(score, 1.0)

    def test_publish_date_inside_query_scores_one_without_validity(self):
        self.assertEqual(
            calculate_confidence(
                [["20260101", "20261231"]],
                None,
                None,
                "20260801",
                clock=fixed_clock,
            ),
            1.0,
        )

    def test_latest_is_today(self):
        self.assertEqual(
            calculate_confidence([["最新"]], None, None, "20260804", clock=fixed_clock),
            1.0,
        )

    def test_empty_ranges_and_expired_validity_score_zero(self):
        self.assertEqual(
            calculate_confidence(
                [], "20250101", "20251231", "20250101", clock=fixed_clock
            ),
            0.0,
        )

    def test_empty_ranges_use_publish_recency_if_not_expired(self):
        self.assertEqual(
            calculate_confidence(
                [], "20260101", "20261231", "20260804", clock=fixed_clock
            ),
            1.0,
        )

    def test_missing_validity_dates_must_be_paired(self):
        with self.assertRaisesRegex(ValueError, "必须同时填写或同时留空"):
            parse_validity_interval("20260101", None)

    def test_future_publish_date_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "不能晚于当前日期"):
            calculate_confidence([], None, None, "20260805", clock=fixed_clock)

    def test_interactive_latest_skips_end_date(self):
        answers = iter(["1", "最新", "", "", "20260804"])
        output = []
        run_interactive(
            input_fn=lambda _: next(answers),
            output_fn=output.append,
            clock=fixed_clock,
        )
        self.assertIn("无需输入结束日期", output[0])
        self.assertEqual(output[-1], "1.0")


if __name__ == "__main__":
    unittest.main()
