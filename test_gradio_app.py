import gc
import unittest
import warnings
from types import SimpleNamespace

import gradio as gr

from gradio_app import (
    build_demo,
    calculate_from_rows,
    extraction_to_compact_ranges,
    parse_range_rows,
    run_full_pipeline,
    to_json_text,
)


def fake_extract(text, runtime):
    return [["2025-01-01 00:00:00", "2025-12-31 23:59:59"]]


class GradioAdapterTests(unittest.TestCase):
    def test_converts_normal_extraction_ranges(self):
        result = extraction_to_compact_ranges(
            [["2025-01-01 00:00:00", "2025-06-30 23:59:59"]]
        )
        self.assertEqual(result, [["20250101", "20250630"]])

    def test_converts_latest_and_empty(self):
        self.assertEqual(extraction_to_compact_ranges("最新"), [["最新"]])
        self.assertEqual(extraction_to_compact_ranges([]), [])

    def test_parses_latest_table_row(self):
        self.assertEqual(parse_range_rows([["最新", ""]]), [["最新"]])

    def test_rejects_incomplete_normal_row(self):
        with self.assertRaisesRegex(ValueError, "必须同时填写"):
            parse_range_rows([["20250101", ""]])

    def test_serializes_latest_for_gradio_json(self):
        processed = gr.JSON().postprocess(to_json_text("最新"))
        self.assertEqual(processed.root, "最新")


class GradioCallbackTests(unittest.TestCase):
    def test_calculates_confidence_from_rows(self):
        score = calculate_from_rows(
            [["20250101", "20251231"]],
            "20250501",
            "20250803",
            "20240101",
        )
        self.assertEqual(score, 1.0)

    def test_runs_full_pipeline(self):
        extracted, score = run_full_pipeline(
            "查询2025年文件",
            "20250501",
            "20250803",
            "20240101",
            SimpleNamespace(),
            extractor=fake_extract,
        )
        self.assertEqual(extracted[0][0], "2025-01-01 00:00:00")
        self.assertEqual(score, 1.0)

    def test_rejects_empty_pipeline_text(self):
        with self.assertRaisesRegex(ValueError, "查询文本不能为空"):
            run_full_pipeline(
                "  ",
                "",
                "",
                "20240101",
                SimpleNamespace(),
                extractor=fake_extract,
            )

    def test_builds_gradio_blocks(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ResourceWarning)
            demo = build_demo(SimpleNamespace())
            self.assertEqual(type(demo).__name__, "Blocks")
            demo.close(verbose=False)
            del demo
            gc.collect()


if __name__ == "__main__":
    unittest.main()
