import copy
import json
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from io import StringIO
from types import SimpleNamespace

from semantic_time_extractor import (
    CONFIG_PATH,
    RuleConfigError,
    load_rule_config,
    parse_rule_config,
    process_text,
    raw_rule_config,
    validate_semantic_payload,
)


class FakeClient:
    def __init__(self, payload):
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(payload, ensure_ascii=False)
                    )
                )
            ]
        )
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: response)
        )


class ExplodingClient:
    @property
    def chat(self):
        raise AssertionError("不应调用模型")


class InvalidJsonClient:
    def __init__(self):
        self.calls = 0

        def create(**kwargs):
            self.calls += 1
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="错误"))]
            )

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


class MultipleRelativeYearTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with redirect_stdout(StringIO()):
            import jionlp as jio

        cls.parser = jio.parse_time
        cls.config = load_rule_config(CONFIG_PATH)

    def test_keeps_each_configured_relative_year(self):
        payload = {
            "time_expressions": [
                {
                    "expression": "前年",
                    "semantic_type": "relative",
                    "direction": "past",
                    "policy_id": None,
                    "duration_text": "前年",
                    "include_today": False,
                    "action": None,
                },
                {
                    "expression": "去年",
                    "semantic_type": "relative",
                    "direction": "past",
                    "policy_id": None,
                    "duration_text": "去年",
                    "include_today": False,
                    "action": None,
                },
            ]
        }
        base = datetime(2026, 8, 4, 12, 0, 0).timestamp()

        result = process_text(
            "前年和去年都发布了什么",
            FakeClient(payload),
            "qwen-local",
            self.parser,
            self.config,
            clock=lambda: base,
        )

        self.assertEqual(
            result,
            [
                ["2024-01-01 00:00:00", "2024-12-31 23:59:59"],
                ["2025-01-01 00:00:00", "2025-12-31 23:59:59"],
            ],
        )

    def test_splits_compound_relative_year_candidate(self):
        payload = {
            "time_expressions": [
                {
                    "expression": "前年和去年",
                    "semantic_type": "relative",
                    "direction": "past",
                    "policy_id": None,
                    "duration_text": "前年和去年",
                    "include_today": True,
                    "action": None,
                }
            ]
        }
        base = datetime(2026, 8, 4, 12, 0, 0).timestamp()

        result = process_text(
            "前年和去年",
            FakeClient(payload),
            "qwen-local",
            self.parser,
            self.config,
            clock=lambda: base,
        )

        self.assertEqual(
            result,
            [
                ["2024-01-01 00:00:00", "2024-12-31 23:59:59"],
                ["2025-01-01 00:00:00", "2025-12-31 23:59:59"],
            ],
        )


class ExplicitAndNotTimeHardeningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with redirect_stdout(StringIO()):
            import jionlp as jio

        cls.parser = jio.parse_time
        cls.config = load_rule_config(CONFIG_PATH)
        cls.base = datetime(2026, 8, 4, 12, 0, 0).timestamp()

    def extract(self, text, time_expressions):
        return process_text(
            text,
            FakeClient({"time_expressions": time_expressions}),
            "qwen-local",
            self.parser,
            self.config,
            clock=lambda: self.base,
        )

    def test_splits_compound_explicit_year_candidate(self):
        result = self.extract(
            "2024年和2025年都发布了什么",
            [
                {
                    "expression": "2024年和2025年",
                    "semantic_type": "explicit",
                    "direction": "past",
                }
            ],
        )

        self.assertEqual(
            result,
            [
                ["2024-01-01 00:00:00", "2024-12-31 23:59:59"],
                ["2025-01-01 00:00:00", "2025-12-31 23:59:59"],
            ],
        )

    def test_splits_compound_explicit_quarter_candidate(self):
        result = self.extract(
            "今年第一季度和第三季度发布了什么",
            [
                {
                    "expression": "今年第一季度和第三季度",
                    "semantic_type": "explicit",
                    "direction": "past",
                }
            ],
        )

        self.assertEqual(
            result,
            [
                ["2026-01-01 00:00:00", "2026-03-31 23:59:59"],
                ["2026-07-01 00:00:00", "2026-09-30 23:59:59"],
            ],
        )

    def test_inherits_omitted_unit_in_compound_quarters(self):
        result = self.extract(
            "今年第一、第三季度发布了什么",
            [
                {
                    "expression": "今年第一、第三季度",
                    "semantic_type": "explicit",
                    "direction": "past",
                }
            ],
        )

        self.assertEqual(
            result,
            [
                ["2026-01-01 00:00:00", "2026-03-31 23:59:59"],
                ["2026-07-01 00:00:00", "2026-09-30 23:59:59"],
            ],
        )

    def test_inherits_omitted_unit_in_compound_years(self):
        result = self.extract(
            "2024、2025年发布了什么",
            [
                {
                    "expression": "2024、2025年",
                    "semantic_type": "explicit",
                    "direction": "past",
                }
            ],
        )

        self.assertEqual(
            result,
            [
                ["2024-01-01 00:00:00", "2024-12-31 23:59:59"],
                ["2025-01-01 00:00:00", "2025-12-31 23:59:59"],
            ],
        )

    def test_inherits_omitted_unit_in_compound_months(self):
        result = self.extract(
            "2024年1、3月发布了什么",
            [
                {
                    "expression": "2024年1、3月",
                    "semantic_type": "explicit",
                    "direction": "past",
                }
            ],
        )

        self.assertEqual(
            result,
            [
                ["2024-01-01 00:00:00", "2024-01-31 23:59:59"],
                ["2024-03-01 00:00:00", "2024-03-31 23:59:59"],
            ],
        )

    def test_recovers_compound_month_omitted_by_model(self):
        result = self.extract(
            "2024年1月和3月发布了哪些文件",
            [
                {
                    "expression": "2024年1月",
                    "semantic_type": "explicit",
                    "direction": "past",
                }
            ],
        )

        self.assertEqual(
            result,
            [
                ["2024-01-01 00:00:00", "2024-01-31 23:59:59"],
                ["2024-03-01 00:00:00", "2024-03-31 23:59:59"],
            ],
        )

    def test_splits_compound_business_transform_candidate(self):
        result = self.extract(
            "2024年和2025年的工作总结",
            [
                {
                    "expression": "2024年和2025年",
                    "semantic_type": "business_transform",
                    "direction": "past",
                    "policy_id": "summary",
                }
            ],
        )

        self.assertEqual(
            result,
            [
                ["2025-01-01 00:00:00", "2025-06-30 23:59:59"],
                ["2026-01-01 00:00:00", "2026-06-30 23:59:59"],
            ],
        )

    def test_business_policy_overrides_plain_explicit_model_candidates(self):
        result = self.extract(
            "2024年和2025年的工作总结",
            [
                {
                    "expression": "2024年",
                    "semantic_type": "explicit",
                    "direction": "past",
                },
                {
                    "expression": "2025年",
                    "semantic_type": "explicit",
                    "direction": "past",
                },
            ],
        )

        self.assertEqual(
            result,
            [
                ["2025-01-01 00:00:00", "2025-06-30 23:59:59"],
                ["2026-01-01 00:00:00", "2026-06-30 23:59:59"],
            ],
        )

    def test_keeps_between_expression_as_one_continuous_range(self):
        result = self.extract(
            "查询2024年和2025年之间发布的文件",
            [
                {
                    "expression": "2024年和2025年之间",
                    "semantic_type": "explicit",
                    "direction": "past",
                }
            ],
        )

        self.assertEqual(
            result,
            [["2024-01-01 00:00:00", "2025-12-31 23:59:59"]],
        )

    def test_not_time_only_blocks_the_matching_occurrence(self):
        text = "查询《通知20250803》以及截至20250803发布的文件"
        time_expressions = [
            {
                "expression": "20250803",
                "occurrence_index": 1,
                "semantic_type": "not_time",
                "direction": "unknown",
            },
            {
                "expression": "20250803",
                "occurrence_index": 2,
                "semantic_type": "explicit",
                "direction": "past",
            },
        ]

        candidates = validate_semantic_payload(
            text,
            {"time_expressions": time_expressions},
            self.config,
        )
        self.assertEqual(
            [candidate.occurrence_index for candidate in candidates],
            [1, 2],
        )

        result = self.extract(text, time_expressions)

        self.assertEqual(
            result,
            [["2025-08-03 00:00:00", "2025-08-03 23:59:59"]],
        )

    def test_repeated_ambiguous_expression_is_not_globally_blocked(self):
        result = self.extract(
            "查询《通知20250803》以及截至20250803发布的文件",
            [
                {
                    "expression": "20250803",
                    "semantic_type": "not_time",
                    "direction": "unknown",
                },
                {
                    "expression": "20250803",
                    "semantic_type": "explicit",
                    "direction": "past",
                },
            ],
        )

        self.assertEqual(
            result,
            [["2025-08-03 00:00:00", "2025-08-03 23:59:59"]],
        )

    def test_ambiguous_blocker_does_not_remove_unique_contextual_time(self):
        result = self.extract(
            "查询《通知20250803》以及截至20250803发布的文件",
            [
                {
                    "expression": "20250803",
                    "semantic_type": "not_time",
                    "direction": "unknown",
                },
                {
                    "expression": "截至20250803",
                    "semantic_type": "explicit",
                    "direction": "past",
                },
            ],
        )

        self.assertEqual(
            result,
            [["2025-08-03 00:00:00", "2025-08-03 23:59:59"]],
        )

    def test_single_filename_date_remains_blocked(self):
        result = self.extract(
            "查询《通知20250803》",
            [
                {
                    "expression": "20250803",
                    "semantic_type": "not_time",
                    "direction": "unknown",
                }
            ],
        )

        self.assertEqual(result, [])

    def test_recovers_body_date_when_model_marks_all_occurrences_not_time(self):
        result = self.extract(
            "查询《铁矿石通知20250803》和《焦煤通知20250803》，"
            "同时查找20250803发布的其他文件",
            [
                {
                    "expression": "20250803",
                    "semantic_type": "not_time",
                    "direction": "unknown",
                }
            ],
        )

        self.assertEqual(
            result,
            [["2025-08-03 00:00:00", "2025-08-03 23:59:59"]],
        )

    def test_larger_not_time_context_blocks_nested_year_recovery(self):
        result = self.extract(
            "查询《前年工作总结》",
            [
                {
                    "expression": "前年工作总结",
                    "semantic_type": "not_time",
                    "direction": "unknown",
                }
            ],
        )

        self.assertEqual(result, [])

    def test_book_title_blocks_relative_year_misclassified_by_model(self):
        result = self.extract(
            "查询《前年工作总结》",
            [
                {
                    "expression": "前年",
                    "semantic_type": "relative",
                    "direction": "past",
                    "duration_text": "前年",
                    "include_today": False,
                }
            ],
        )

        self.assertEqual(result, [])

    def test_business_trigger_inside_title_does_not_transform_body_time(self):
        result = self.extract(
            "查询《前年工作总结》以及去年发布的文件",
            [
                {
                    "expression": "前年",
                    "semantic_type": "relative",
                    "direction": "past",
                    "duration_text": "前年",
                    "include_today": False,
                },
                {
                    "expression": "去年",
                    "semantic_type": "relative",
                    "direction": "past",
                    "duration_text": "去年",
                    "include_today": False,
                },
            ],
        )

        self.assertEqual(
            result,
            [["2025-01-01 00:00:00", "2025-12-31 23:59:59"]],
        )


class CoreBehaviorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with redirect_stdout(StringIO()):
            import jionlp as jio

        cls.parser = jio.parse_time
        cls.config = load_rule_config(CONFIG_PATH)
        cls.base = datetime(2026, 8, 4, 12, 0, 0).timestamp()

    def extract(self, text, time_expressions):
        return process_text(
            text,
            FakeClient({"time_expressions": time_expressions}),
            "qwen-local",
            self.parser,
            self.config,
            clock=lambda: self.base,
        )

    def test_latest_short_circuits_model(self):
        result = process_text(
            "最新的铁矿石制度",
            ExplodingClient(),
            "qwen-local",
            self.parser,
            self.config,
            clock=lambda: self.base,
        )
        self.assertEqual(result, "最新")

    def test_current_document_policy_returns_latest(self):
        result = self.extract(
            "现在的铁矿石制度",
            [
                {
                    "expression": "现在的",
                    "semantic_type": "policy",
                    "direction": "current",
                    "policy_id": "current_effective_document",
                }
            ],
        )
        self.assertEqual(result, "最新")

    def test_explicit_past_three_months(self):
        result = self.extract(
            "过去三个月发布了什么",
            [
                {
                    "expression": "过去三个月",
                    "semantic_type": "relative",
                    "direction": "past",
                    "duration_text": "过去三个月",
                    "include_today": True,
                }
            ],
        )
        self.assertEqual(
            result,
            [["2026-05-04 00:00:00", "2026-08-04 23:59:59"]],
        )

    def test_future_fuzzy_days_use_configured_span(self):
        result = self.extract(
            "这几天准备发布什么",
            [
                {
                    "expression": "这几天",
                    "semantic_type": "policy",
                    "direction": "future",
                    "policy_id": "these_days",
                }
            ],
        )
        self.assertEqual(
            result,
            [["2026-08-04 00:00:00", "2026-08-10 23:59:59"]],
        )

    def test_q_quarter_alias(self):
        result = self.extract(
            "今年Q4",
            [
                {
                    "expression": "今年Q4",
                    "semantic_type": "explicit",
                    "direction": "future",
                }
            ],
        )
        self.assertEqual(
            result,
            [["2026-10-01 00:00:00", "2026-12-31 23:59:59"]],
        )

    def test_invalid_json_retries_then_returns_empty(self):
        client = InvalidJsonClient()
        with self.assertLogs(level="WARNING"):
            result = process_text(
                "过去三个月",
                client,
                "qwen-local",
                self.parser,
                self.config,
                clock=lambda: self.base,
            )
        self.assertEqual(result, [])
        self.assertEqual(client.calls, 2)


class RuleConfigValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = raw_rule_config(CONFIG_PATH)

    def test_rejects_duplicate_unit_aliases(self):
        raw = copy.deepcopy(self.raw)
        raw["relative_time"]["unit_aliases"]["day"].append("天")
        with self.assertRaisesRegex(RuleConfigError, "不可为空或重复"):
            parse_rule_config(raw)

    def test_rejects_duplicate_business_triggers(self):
        raw = copy.deepcopy(self.raw)
        triggers = raw["business_policies"][0]["triggers"]
        triggers.append(triggers[0])
        with self.assertRaisesRegex(RuleConfigError, "不可为空或重复"):
            parse_rule_config(raw)

    def test_rejects_duplicate_direction_guidance(self):
        raw = copy.deepcopy(self.raw)
        clues = raw["direction_guidance"]["future_action_clues"]
        clues.append(clues[0])
        with self.assertRaisesRegex(RuleConfigError, "不可为空或重复"):
            parse_rule_config(raw)


if __name__ == "__main__":
    unittest.main()
