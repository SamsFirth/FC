#!/usr/bin/env python3
"""使用 Qwen 提取时间表达，并使用 JioNLP 标准化时间范围。"""

from __future__ import annotations

import calendar
import json
import logging
import math
import os
import re
import time
import unicodedata
from contextlib import redirect_stdout
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from io import StringIO
from typing import Any, Callable, NotRequired, Sequence, TypedDict


LOGGER = logging.getLogger(__name__)


SYSTEM_PROMPT = """你是中文时间表达抽取器。
只提取用户原文中实际出现的时间表达。
保留原文，不改写、不补全、不计算日期。
属于同一范围的起止表达应合并为原文中的完整范围。
文件标题中的年份、半年度、季度和月份也属于时间表达。
例如“2025年上半年工作总结”应提取“2025年上半年”，不要包含“工作总结”。
判断每个表达的时间方向：
- 回顾过去或持续到今天的表达使用 past；
- 描述未来的表达使用 future；
- 明确表示当前自然周期的表达使用 current；
- 无法从上下文判断时使用 unknown。
对“这几天、近日、近期、最近、最近一阵子、这段日子、这段时期、近段时期”等可双向表达，
“准备、将、预计、拟、打算”等未来动作表示 future，
即使句末出现“什么、哪些”；“发布了、已有、发生了”等已完成动作表示 past。
“过去、前、未来、今后、往后、后面、后续、接下来、接下去”等表达自身带有明确方向时，
以时间表达自身方向为准。
direction 只能是 past、future、current、unknown。
只返回 JSON：
{"time_expressions": [{"expression": "原文表达", "direction": "past"}]}。
没有时间表达时返回 {"time_expressions": []}。"""

COLLOQUIAL_OCCURRENCE_DIRECTION_PROMPT = """你是中文查询中的时间方向分类器。
输入 candidates 中每项代表原文里的一次具体出现。
context 使用【目标】和【/目标】标出本次需要判断的表达。

direction 只能是：
- past：目标时间范围位于过去，或截至今天；没有未来动作线索时，“最近/近期/这几天有什么、有哪些、有没有……”默认是 past；
- future：目标时间范围面向未来，例如“这几天准备”“近期将”“未来几天”“往后三天”；
- current：只表示当前状态或当前自然周期，无法确定向前或向后范围；
- not_time：目标词语不是时间含义，例如“距离最近”，或者属于公司、
  产品、地点等专有名词，例如“未来科技公司”中的“未来”。

先判断目标是否确实表示时间；专有名词中的目标必须判断为 not_time。
再判断目标时间本身的方向。带“过去、前”等明确过去前缀的表达不能仅因句中出现“计划”就改为 future。
对“这几天、近日、近期、最近、最近一阵子、这段日子、这段时期、近段时期”等可双向表达，
“准备、将、预计、拟、打算”等未来动作线索
优先于疑问词“什么、哪些、有没有”。例如“这几天准备发布什么”必须判断为 future。
确实作为时间使用时，带“未来、今后、往后、后面、后续、接下来、接下去、
从现在起、从现在开始、从今往后”等明确未来前缀的表达应判断为 future。

必须逐一返回每个候选的原 id，不得新增、改写或遗漏。
只返回 JSON：
{"classifications":[{"id":"c0","direction":"past"}]}。"""

def positive_float_env(name: str, default: float) -> float:
    """读取正有限浮点环境变量，非法值回退到默认值。"""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if not math.isfinite(value) or value <= 0:
        return default
    return value


BASE_URL = os.getenv("QWEN_BASE_URL", "http://127.0.0.1:8000/v1")
API_KEY = os.getenv("QWEN_API_KEY", "local-test-key")
MODEL = os.getenv("QWEN_MODEL", "qwen-local")
TIMEOUT = positive_float_env("QWEN_TIMEOUT", 60.0)
DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"

RELATIVE_WEEK_RANGE_PATTERN = re.compile(
    r"(?P<prefix>[上下这本](?:星期|周))"
    r"(?P<start_day>[一二三四五六日天])"
    r"(?P<separator>\s*(?:到|至|[-—－~～]+)\s*)"
    r"(?:星期|周)?"
    r"(?P<end_day>[一二三四五六日天])"
)
DELAYED_RANGE_PATTERN = re.compile(
    r"(?P<future>未来)?\s*"
    r"(?P<number>\d+|[零一二两三四五六七八九十百千]+)\s*"
    r"(?P<measure>个)?"
    r"(?P<unit>小时|天|日|周|星期|月|年)"
    r"(?P<suffix>以后|之后|后)"
)
STRUCTURED_WEEK_RANGE_PATTERN = re.compile(
    r"(?P<prefix>[上下这本](?:周|星期))"
    r"(?P<start>[一二三四五六日天])\s*"
    r"(?:到|至|[-—－~～]+)\s*"
    r"(?:周|星期)?(?P<end>[一二三四五六日天])"
)
STRUCTURED_MONTH_RANGE_PATTERN = re.compile(
    r"(?:(?P<year>\d{4})年|"
    r"(?P<relative_year>今年|去年|前年|明年|后年))?"
    r"(?P<start_month>\d{1,2}|[一二三四五六七八九十]+)月\s*"
    r"(?:到|至|[-—－~～]+)\s*"
    r"(?P<end_month>\d{1,2}|[一二三四五六七八九十]+)月"
)
STRUCTURED_RANGE_PATTERNS = (
    DELAYED_RANGE_PATTERN,
    STRUCTURED_WEEK_RANGE_PATTERN,
    STRUCTURED_MONTH_RANGE_PATTERN,
)
PARAMETERIZED_RANGE_PATTERN = re.compile(
    r"^(?:(?P<recent_prefix>最近|近)(?:的)?|"
    r"(?P<past_prefix>过去)(?:的)?|"
    r"(?P<this_prefix>这)|(?P<previous_prefix>前)|"
    r"(?P<future_prefix>未来|今后|往后|后面|后续)(?:的)?|"
    r"(?P<next_prefix>接下来|接下去|从现在起|从现在开始|从今往后)"
    r"(?:的)?)\s*"
    r"(?P<number>\d+|[零一二两三四五六七八九十百千]+|几|数|若干)?\s*"
    r"(?P<measure>个)?(?P<unit>小时|天|日|周|星期|月|季度|半年|年)"
    r"(?P<range_suffix>以内|之内|内|里)?$"
)
PARAMETERIZED_RANGE_SHELL_PATTERN = re.compile(
    r"(?:(?:最近|近|过去|未来|今后|往后|后面|后续|"
    r"接下来|接下去|从现在起|从现在开始|从今往后)(?:的)?|这|前)\s*"
    r"(?:[+-]?(?:\d[\d,./]*(?:[eE][+-]?\d+)?)|"
    r"[零〇一二两三四五六七八九十百千万亿"
    r"点半几数若干多余来约上下左右成俩]+)\s*"
    r"(?:个)?(?:多|余|来|左右|上下)?"
    r"(?:小时|星期|季度|半年|天|日|周|月|年)"
    r"(?:以内|之内|内|里)?"
    r"(?:前|后)?"
)
INVALID_PARAMETERIZED_SUFFIXES = ("之前", "之后")
INVALID_UNIT_CONTINUATIONS = {
    "周": ("年", "岁"),
    "星期": ("年", "岁"),
}
YEAR_ANCHOR_PATTERN = re.compile(
    r"(?:\d{4}\s*年|今年|去年|前年|明年|后年)"
)
DIRECT_MODIFIER_GAP_PATTERN = re.compile(r"^\s*(?:的)?\s*$")
EXPLICIT_RELATIVE_CYCLE_PATTERN = re.compile(
    r"(?:今年|去年|前年|明年|后年|"
    r"上(?:周|星期|个月|月|个星期)|"
    r"下(?:周|星期|个月|月|个星期)|"
    r"这(?:周|星期|个月)|本(?:周|星期|月)|"
    r"昨天|今天|明天|前天|后天|"
    r"(?:今|昨|明)(?:晚|早|晨|夜))"
)
BARE_ANNUAL_CYCLE_PATTERN = re.compile(
    r"(?:\d{1,2}|[一二三四五六七八九十]{1,3})月|"
    r"[上下]半年|第?[一二三四1234]季度"
)
BARE_MONTHLY_CYCLE_PATTERN = re.compile(
    r"(?:\d{1,2}|[一二三四五六七八九十]{1,3})(?:日|号)"
)
BARE_WEEKLY_CYCLE_PATTERN = re.compile(
    r"(?:周|星期)[一二三四五六日天]"
)
BARE_DAILY_CYCLE_PATTERN = re.compile(
    r"(?:凌晨|早上|上午|中午|下午|晚上|夜里)?\s*"
    r"(?:\d{1,2}|[一二三四五六七八九十]{1,3})(?:点|时)"
)

ALLOWED_DIRECTIONS = {"past", "future", "current", "unknown"}
WEEKDAY_INDEX = {
    "一": 0,
    "二": 1,
    "三": 2,
    "四": 3,
    "五": 4,
    "六": 5,
    "日": 6,
    "天": 6,
}
RELATIVE_YEAR_OFFSETS = {
    "前年": -2,
    "去年": -1,
    "今年": 0,
    "明年": 1,
    "后年": 2,
}


class TimeCandidate(TypedDict):
    """Qwen 抽取出的原文时间表达及其语境方向。"""

    expression: str
    direction: str
    source_start: NotRequired[int]
    source_end: NotRequired[int]


FinalOutput = str | list[list[str]]


@dataclass(frozen=True)
class ColloquialRangeRule:
    """口语时间表达对应的确定性双向范围规则。"""

    unit: str
    amount: int
    past_include_today: bool | None = None
    future_include_today: bool | None = None

    def include_today_for(self, direction: str) -> bool | None:
        """返回指定方向的边界策略；None 表示不支持该方向。"""
        if direction == "past":
            return self.past_include_today
        if direction == "future":
            return self.future_include_today
        return None

@dataclass(frozen=True)
class ColloquialOccurrence:
    """本地发现的一次口语时间表达及其原文位置。"""

    expression: str
    start: int
    end: int


@dataclass(frozen=True)
class DocumentSemantic:
    """原文中的文档类别关键词及其分句位置。"""

    category: str
    keyword: str
    start: int
    end: int
    clause_start: int
    clause_end: int


@dataclass(frozen=True)
class PositionedResult:
    """一个解析结果在原文中的单次出现位置。"""

    result: dict[str, Any]
    start: int | None
    end: int | None


SUMMARY_KEYWORDS = (
    "工作总结",
    "年度工作总结",
    "年终总结",
    "年度总结",
    "总结报告",
    "年度总结报告",
    "述职报告",
    "年度述职报告",
    "工作年报",
    "年度工作报告",
    "年报",
    "年度报告",
    "决算报告",
    "年度决算",
    "决算说明",
    "年度财务报告",
    "年度审计报告",
    "年度绩效报告",
    "年度考核总结",
)

BUDGET_KEYWORDS = (
    "预算报告",
    "年度预算报告",
    "预算草案",
    "预算方案",
    "预算说明",
    "预算编制报告",
    "年度预算",
    "预算计划",
    "财务预算",
    "经营预算",
    "投资预算",
    "资金预算",
    "采购预算",
)

PLAN_KEYWORDS = (
    "年度工作计划",
    "年度经营计划",
    "年度投资计划",
    "年度采购计划",
    "年度实施方案",
    "年度工作要点",
    "年度目标任务",
)

CLAUSE_SEPARATOR_PATTERN = re.compile(
    r"(?:\r\n|[\r\n\u2028\u2029，。！？；,!?;])"
)
EVENT_ANCHOR_SUFFIX_PATTERN = re.compile(
    r"(?:结束|完成|开始|启动|发生|发布|到达|离开|召开|"
    r"签署|签订|提交|批准|生效|到期|截止|开工|竣工)$"
)


_FIXED_RULE_GROUPS = (
    (
        ColloquialRangeRule("month", 3, True, False),
        (
            "最近",
            "近期",
            "近来",
            "近段时间",
            "近段时期",
            "最近一段时间",
        ),
    ),
    (
        ColloquialRangeRule("month", 3, True),
        (
            "过去一段时间",
            "过去一段时期",
            "前面一段时间",
            "前面一段时期",
        ),
    ),
    (
        ColloquialRangeRule(
            "month",
            3,
            future_include_today=False,
        ),
        (
            "未来",
            "今后",
            "未来一段时间",
            "今后一段时间",
            "往后一段时间",
            "后面一段时间",
            "后续一段时间",
            "未来一段时期",
            "今后一段时期",
            "往后一段时期",
            "后续一段时期",
            "近期内",
            "近期之内",
            "短期内",
        ),
    ),
    (
        ColloquialRangeRule(
            "month",
            3,
            future_include_today=True,
        ),
        (
            "接下来",
            "接下去",
            "接下来一段时间",
            "接下去一段时间",
            "接下来一段时期",
            "接下去一段时期",
        ),
    ),
    (
        ColloquialRangeRule("month", 1, True, False),
        ("最近一阵子",),
    ),
    (
        ColloquialRangeRule("month", 1, True),
        ("过去一阵子",),
    ),
    (
        ColloquialRangeRule(
            "month",
            1,
            future_include_today=False,
        ),
        (
            "未来一阵子",
            "今后一阵子",
            "往后一阵子",
            "未来一段日子",
        ),
    ),
    (
        ColloquialRangeRule(
            "month",
            1,
            future_include_today=True,
        ),
        (
            "接下来一阵子",
            "接下去一阵子",
            "接下来这段时间",
            "接下来的日子",
        ),
    ),
    (
        ColloquialRangeRule("month", 1, True, True),
        (
            "这阵子",
            "这阵儿",
            "这段时间",
            "这段日子",
            "这段时期",
            "最近这段时间",
        ),
    ),
    (
        ColloquialRangeRule("month", 1, False),
        ("前阵子", "前一阵子", "前段时间"),
    ),
    (
        ColloquialRangeRule("day", 7, True, True),
        (
            "这些天",
            "这些日子",
        ),
    ),
    (
        ColloquialRangeRule("day", 7, True, False),
        (
            "近日",
            "近些日子",
        ),
    ),
    (
        ColloquialRangeRule("day", 7, False),
        ("前些天", "前些日子"),
    ),
    (
        ColloquialRangeRule("year", 3, True),
        (
            "近年来",
            "这些年",
            "这些年来",
            "近些年",
        ),
    ),
    (
        ColloquialRangeRule("year", 3, False),
        ("前些年",),
    ),
)

FIXED_COLLOQUIAL_RULES = {
    alias: rule
    for rule, aliases in _FIXED_RULE_GROUPS
    for alias in aliases
}
CONTEXT_VALIDATED_FIXED_ALIASES = {"未来"}


def clause_bounds(text: str, position: int) -> tuple[int, int]:
    """返回指定位置所在分句的半开区间。"""
    left_matches = list(
        CLAUSE_SEPARATOR_PATTERN.finditer(text, 0, position)
    )
    clause_start = left_matches[-1].end() if left_matches else 0
    right_match = CLAUSE_SEPARATOR_PATTERN.search(text, position)
    clause_end = right_match.start() if right_match else len(text)
    return clause_start, clause_end


def detect_document_semantics(text: str) -> list[DocumentSemantic]:
    """识别文档语义关键词，并在同类别内保留最长匹配。"""
    groups = (
        ("summary", SUMMARY_KEYWORDS),
        ("budget", BUDGET_KEYWORDS),
        ("plan", PLAN_KEYWORDS),
    )
    candidates: list[DocumentSemantic] = []
    for category, keywords in groups:
        for keyword in sorted(keywords, key=len, reverse=True):
            for match in re.finditer(re.escape(keyword), text):
                start, end = match.span()
                clause_start, clause_end = clause_bounds(text, start)
                candidates.append(
                    DocumentSemantic(
                        category=category,
                        keyword=keyword,
                        start=start,
                        end=end,
                        clause_start=clause_start,
                        clause_end=clause_end,
                    )
                )

    kept: list[DocumentSemantic] = []
    for candidate in sorted(
        candidates,
        key=lambda item: (-(item.end - item.start), item.start),
    ):
        overlaps_longer = any(
            other.category == candidate.category
            and candidate.start < other.end
            and other.start < candidate.end
            for other in kept
        )
        if not overlaps_longer:
            kept.append(candidate)
    return sorted(kept, key=lambda item: (item.start, item.end))

CHINESE_DIGITS = {
    "零": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
CHINESE_UNITS = {"十": 10, "百": 100, "千": 1000}
PARAMETER_UNIT_MAP = {
    "小时": "hour",
    "天": "day",
    "日": "day",
    "周": "week",
    "星期": "week",
    "月": "month",
    "季度": "quarter",
    "半年": "half_year",
    "年": "year",
}
FUZZY_UNIT_DEFAULTS = {
    "day": 7,
    "week": 4,
    "month": 3,
    "quarter": 2,
    "half_year": 1,
    "year": 3,
}
PARAMETER_UNIT_LIMITS = {
    "hour": 87600,
    "day": 36500,
    "week": 5200,
    "month": 1200,
    "quarter": 400,
    "half_year": 200,
    "year": 100,
}


class QwenOutputError(ValueError):
    """Qwen 响应无法转换为约定的候选结构。"""


def parse_json_object(content: str) -> dict[str, Any]:
    """从模型文本中读取一个 JSON 对象。"""
    cleaned = content.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Qwen 返回内容中没有可解析的 JSON 对象")
        try:
            payload = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError("Qwen 返回了非法 JSON") from exc

    if not isinstance(payload, dict):
        raise ValueError("Qwen 返回的 JSON 顶层必须是对象")
    return payload


def parse_candidate_payload(content: str) -> list[TimeCandidate]:
    """从 Qwen 响应中读取原始时间表达数组。"""
    payload = parse_json_object(content)

    expressions = payload.get("time_expressions")
    if not isinstance(expressions, list):
        raise ValueError("time_expressions 必须是数组")

    candidates: list[TimeCandidate] = []
    for item in expressions:
        if isinstance(item, str):
            candidates.append(
                {"expression": item, "direction": "unknown"}
            )
            continue
        if not isinstance(item, dict):
            raise ValueError(
                "time_expressions 的元素必须是字符串或对象"
            )

        expression = item.get("expression")
        direction = item.get("direction")
        if not isinstance(expression, str):
            raise ValueError("expression 必须是字符串")
        if (
            not isinstance(direction, str)
            or direction not in ALLOWED_DIRECTIONS
        ):
            raise ValueError(
                "direction 必须是 past、future、current 或 unknown"
            )
        candidates.append(
            {"expression": expression, "direction": direction}
        )
    return candidates


def parse_occurrence_direction_payload(
    content: str,
    occurrences: list[ColloquialOccurrence],
) -> dict[int, str]:
    """校验按原文出现位置返回的口语时间方向。"""
    payload = parse_json_object(content)
    items = payload.get("classifications")
    if not isinstance(items, list):
        raise ValueError("classifications 必须是数组")

    requested_ids = {
        f"c{index}": index
        for index in range(len(occurrences))
    }

    decisions: dict[int, str] = {}
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("classifications 的元素必须是对象")
        candidate_id = item.get("id")
        decision_index = (
            requested_ids.get(candidate_id)
            if isinstance(candidate_id, str)
            else None
        )
        if decision_index is None:
            raise ValueError("补判结果缺少有效的候选 id")

        direction = item.get("direction")
        if direction not in {
            "past",
            "future",
            "current",
            "not_time",
        }:
            raise ValueError(
                "补判 direction 必须是 past、future、current 或 not_time"
            )
        if decision_index in decisions:
            raise ValueError("补判结果包含重复的候选 id")
        decisions[decision_index] = direction
    if len(decisions) != len(occurrences):
        raise ValueError("补判结果遗漏候选 id")
    return decisions


def candidate_parts(
    candidate: str | TimeCandidate,
) -> tuple[str, str]:
    """将新旧候选格式统一为表达文本和方向。"""
    if isinstance(candidate, str):
        return candidate, "unknown"
    return candidate["expression"], candidate["direction"]


def validate_candidates(
    text: str,
    candidates: Sequence[str | TimeCandidate],
) -> list[TimeCandidate]:
    """保留原文中的非重复候选，并优先保留完整时间范围。"""
    cleaned: list[TimeCandidate] = []
    seen: set[tuple[str, str]] = set()
    for item in candidates:
        raw_expression, direction = candidate_parts(item)
        expression = raw_expression.strip()
        candidate_key = (expression, direction)
        if (
            expression
            and expression in text
            and candidate_key not in seen
        ):
            cleaned.append(
                {"expression": expression, "direction": direction}
            )
            seen.add(candidate_key)

    def find_spans(expression: str) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        search_start = 0
        while True:
            start = text.find(expression, search_start)
            if start < 0:
                return spans
            spans.append((start, start + len(expression)))
            search_start = start + 1

    span_cache = {
        candidate["expression"]: find_spans(candidate["expression"])
        for candidate in cleaned
    }

    def is_fully_covered_by_longer(
        candidate: TimeCandidate,
        other: TimeCandidate,
    ) -> bool:
        expression = candidate["expression"]
        other_expression = other["expression"]
        if (
            expression == other_expression
            or expression not in other_expression
        ):
            return False

        return all(
            any(
                other_start <= start and end <= other_end
                for other_start, other_end in span_cache[other_expression]
            )
            for start, end in span_cache[expression]
        )

    return [
        candidate
        for candidate in cleaned
        if not any(
            is_fully_covered_by_longer(candidate, other)
            for other in cleaned
        )
    ]


def extract_time_expressions(
    text: str,
    client: Any,
    model: str,
) -> list[TimeCandidate]:
    """调用 Qwen 提取原文中的时间表达。"""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        temperature=0.1,
        max_tokens=512,
        response_format={"type": "json_object"},
        extra_body={
            "top_k": 20,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    try:
        content = response.choices[0].message.content or ""
        candidates = parse_candidate_payload(content)
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        raise QwenOutputError(str(exc)) from exc
    return validate_candidates(text, candidates)


def classify_colloquial_occurrence_directions(
    text: str,
    occurrences: list[ColloquialOccurrence],
    client: Any,
    model: str,
) -> dict[int, str]:
    """按原文出现位置批量判断口语候选的时间方向。"""
    candidates = []
    for index, occurrence in enumerate(occurrences):
        clause_start, clause_end = clause_bounds(
            text,
            occurrence.start,
        )
        context = (
            text[clause_start:occurrence.start]
            + "【目标】"
            + occurrence.expression
            + "【/目标】"
            + text[occurrence.end:clause_end]
        )
        candidates.append(
            {
                "id": f"c{index}",
                "expression": occurrence.expression,
                "context": context,
            }
        )

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": COLLOQUIAL_OCCURRENCE_DIRECTION_PROMPT,
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {"text": text, "candidates": candidates},
                        ensure_ascii=False,
                    ),
                },
            ],
            temperature=0.1,
            max_tokens=256,
            response_format={"type": "json_object"},
            extra_body={
                "top_k": 20,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        content = response.choices[0].message.content or ""
        return parse_occurrence_direction_payload(
            content,
            occurrences,
        )
    except QwenOutputError:
        raise
    except Exception as exc:
        raise QwenOutputError(str(exc)) from exc


def normalize_expression_for_parser(expression: str) -> str:
    """补全 JioNLP 无法继承的相对周前缀。"""

    def replace_week_range(match: re.Match[str]) -> str:
        prefix = match.group("prefix")
        return (
            f"{prefix}{match.group('start_day')}"
            f"{match.group('separator')}"
            f"{prefix}{match.group('end_day')}"
        )

    return RELATIVE_WEEK_RANGE_PATTERN.sub(replace_week_range, expression)


def parse_positive_integer(raw: str) -> int:
    """解析阿拉伯数字或常见中文正整数。"""
    cleaned = raw.strip()
    if cleaned.isdigit():
        value = int(cleaned)
    else:
        total = 0
        current: int | None = None
        current_after_zero = False
        zero_pending = False
        last_unit = 10000
        for char in cleaned:
            if char == "零":
                if total == 0 or current is not None or zero_pending:
                    raise ValueError(f"无法解析数量：{raw}")
                zero_pending = True
                continue

            if char in CHINESE_DIGITS:
                if current is not None:
                    raise ValueError(f"无法解析数量：{raw}")
                current = CHINESE_DIGITS[char]
                current_after_zero = zero_pending
                zero_pending = False
                continue

            multiplier = CHINESE_UNITS.get(char)
            if multiplier is None:
                raise ValueError(f"无法解析数量：{raw}")
            if multiplier >= last_unit or zero_pending:
                raise ValueError(f"无法解析数量：{raw}")
            if current is None:
                if multiplier == 10 and total == 0:
                    current = 1
                else:
                    raise ValueError(f"无法解析数量：{raw}")
            total += current * multiplier
            current = None
            current_after_zero = False
            last_unit = multiplier

        if zero_pending:
            raise ValueError(f"无法解析数量：{raw}")
        if current is not None:
            if total > 0 and last_unit > 10 and not current_after_zero:
                raise ValueError(f"无法解析数量：{raw}")
            total += current
        value = total

    if value <= 0:
        raise ValueError("时间数量必须为正整数")
    return value


def match_parameterized_range_rule(
    expression: str,
) -> ColloquialRangeRule | None:
    """完整匹配带方向前缀、数量和时间单位的口语范围。"""
    match = PARAMETERIZED_RANGE_PATTERN.fullmatch(expression.strip())
    if match is None:
        return None

    unit = PARAMETER_UNIT_MAP[match.group("unit")]
    if (
        match.group("this_prefix") is not None
        and unit == "year"
        and match.group("measure") is not None
    ):
        return None
    raw_number = match.group("number")
    if raw_number in {"几", "数", "若干"}:
        amount = FUZZY_UNIT_DEFAULTS.get(unit)
        if amount is None:
            return None
    elif raw_number is None:
        if unit != "half_year":
            return None
        amount = 1
    else:
        try:
            amount = parse_positive_integer(raw_number)
        except ValueError:
            return None

    if amount > PARAMETER_UNIT_LIMITS[unit]:
        return None

    if match.group("recent_prefix") is not None:
        return ColloquialRangeRule(unit, amount, True, False)
    if match.group("past_prefix") is not None:
        return ColloquialRangeRule(unit, amount, True)
    if match.group("this_prefix") is not None:
        return ColloquialRangeRule(unit, amount, True, True)
    if match.group("previous_prefix") is not None:
        return ColloquialRangeRule(unit, amount, False)
    if match.group("future_prefix") is not None:
        return ColloquialRangeRule(
            unit,
            amount,
            future_include_today=False,
        )
    if match.group("next_prefix") is not None:
        return ColloquialRangeRule(
            unit,
            amount,
            future_include_today=True,
        )
    return None


def match_colloquial_range_rule(
    expression: str,
) -> ColloquialRangeRule | None:
    """优先匹配固定业务口径，再匹配参数化双向表达。"""
    cleaned = expression.strip()
    return (
        FIXED_COLLOQUIAL_RULES.get(cleaned)
        or match_parameterized_range_rule(cleaned)
    )


def has_valid_parameterized_boundaries(
    text: str,
    end: int,
    expression: str,
) -> bool:
    """拒绝更长非范围表达中被截取出的参数化时间前缀。"""
    suffix = text[end:].lstrip()
    if suffix.startswith(INVALID_PARAMETERIZED_SUFFIXES):
        return False
    if expression.endswith(("以内", "之内")) and suffix.startswith("外"):
        return False
    return not any(
        expression.endswith(unit)
        and suffix.startswith(continuations)
        for unit, continuations in INVALID_UNIT_CONTINUATIONS.items()
    )


def find_colloquial_occurrences(
    text: str,
) -> list[ColloquialOccurrence]:
    """从完整原文中发现已配置口语表达的每次出现。"""
    spans: list[tuple[int, int, str]] = []
    parameter_matches = list(
        PARAMETERIZED_RANGE_SHELL_PATTERN.finditer(text)
    )
    parameter_spans = [match.span() for match in parameter_matches]
    for alias in FIXED_COLLOQUIAL_RULES:
        for match in re.finditer(re.escape(alias), text):
            start, end = match.span()
            covered_by_parameter = any(
                parameter_start <= start and end <= parameter_end
                for parameter_start, parameter_end in parameter_spans
            )
            if not covered_by_parameter:
                spans.append((start, end, alias))
    for match in parameter_matches:
        expression = match.group(0)
        if (
            match_colloquial_range_rule(expression) is not None
            and has_valid_parameterized_boundaries(
                text,
                match.end(),
                expression,
            )
        ):
            spans.append((match.start(), match.end(), expression))

    kept: list[tuple[int, int, str]] = []
    for candidate in sorted(
        spans,
        key=lambda item: (-(item[1] - item[0]), item[0]),
    ):
        start, end, _expression = candidate
        if not any(
            start < kept_end and kept_start < end
            for kept_start, kept_end, _ in kept
        ):
            kept.append(candidate)
    return [
        ColloquialOccurrence(expression, start, end)
        for start, end, expression in sorted(kept)
    ]


def find_structured_occurrences(
    text: str,
) -> list[ColloquialOccurrence]:
    """发现延后表达和周期范围表达。"""
    occurrences: list[ColloquialOccurrence] = []
    for pattern in STRUCTURED_RANGE_PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span()
            if (
                pattern is DELAYED_RANGE_PATTERN
                and has_event_anchor_before(text, start)
            ):
                continue
            occurrences.append(
                ColloquialOccurrence(match.group(0), start, end)
            )
    return sorted(
        occurrences,
        key=lambda item: (item.start, item.end),
    )


def has_event_anchor_before(text: str, start: int) -> bool:
    """判断延后表达是否紧跟在文中事件锚点之后。"""
    clause_start, _clause_end = clause_bounds(text, start)
    prefix = text[clause_start:start].rstrip()
    return prefix.endswith("后") or bool(
        EVENT_ANCHOR_SUFFIX_PATTERN.search(prefix)
    )


def is_event_anchored_delayed_candidate(
    text: str,
    candidate: str | TimeCandidate,
    expression: str,
) -> bool:
    """防止 Qwen 返回事件锚点表达中的延后子串。"""
    if DELAYED_RANGE_PATTERN.fullmatch(expression.strip()) is None:
        return False
    source_start = (
        candidate.get("source_start")
        if isinstance(candidate, dict)
        else None
    )
    starts = (
        [source_start]
        if isinstance(source_start, int)
        else [
            match.start()
            for match in re.finditer(re.escape(expression), text)
        ]
    )
    return bool(starts) and all(
        has_event_anchor_before(text, start)
        for start in starts
    )


def standalone_expression(text: str) -> str:
    """移除输入外围标点，用于识别独立口语表达。"""
    cleaned = text.strip()
    while cleaned and unicodedata.category(cleaned[0]).startswith("P"):
        cleaned = cleaned[1:].lstrip()
    while cleaned and unicodedata.category(cleaned[-1]).startswith("P"):
        cleaned = cleaned[:-1].rstrip()
    return cleaned


def is_non_temporal_colloquial_occurrence(
    text: str,
    occurrence: ColloquialOccurrence,
) -> bool:
    """识别“距离最近”“离我最近”等空间距离用法。"""
    if occurrence.expression != "最近":
        return False
    prefix = text[max(0, occurrence.start - 16):occurrence.start]
    return bool(
        re.search(
            r"(?:距离\s*|离[^，。！？；]{1,12})$",
            prefix,
        )
    )


def colloquial_rule_directions(
    rule: ColloquialRangeRule,
) -> tuple[str, ...]:
    """返回口语规则自身允许的方向。"""
    directions: list[str] = []
    if rule.past_include_today is not None:
        directions.append("past")
    if rule.future_include_today is not None:
        directions.append("future")
    return tuple(directions)


def unique_initial_direction(
    directions: list[str],
    supported: tuple[str, ...],
) -> str | None:
    """返回首轮唯一且被规则支持的明确方向。"""
    explicit = {
        direction
        for direction in directions
        if direction in supported
    }
    if len(explicit) == 1:
        return next(iter(explicit))
    return None


def resolve_colloquial_candidates(
    text: str,
    candidates: list[TimeCandidate],
    local_occurrences: list[ColloquialOccurrence],
    client: Any,
    model: str,
) -> list[TimeCandidate]:
    """按本地最长匹配重建口语候选，并补判每次出现的方向。"""
    qwen_directions: dict[str, list[str]] = {}
    final_candidates: list[TimeCandidate] = []
    seen_candidates: set[tuple[str, str]] = set()
    for candidate in candidates:
        expression = candidate["expression"]
        if match_colloquial_range_rule(expression) is not None:
            qwen_directions.setdefault(expression, []).append(
                candidate["direction"]
            )
            continue
        key = (expression, candidate["direction"])
        if key not in seen_candidates:
            final_candidates.append(candidate)
            seen_candidates.add(key)

    def append_candidate(expression: str, direction: str) -> None:
        key = (expression, direction)
        if key not in seen_candidates:
            final_candidates.append(
                {"expression": expression, "direction": direction}
            )
            seen_candidates.add(key)

    standalone = standalone_expression(text)
    uncertain: list[ColloquialOccurrence] = []
    for occurrence in local_occurrences:
        if is_non_temporal_colloquial_occurrence(text, occurrence):
            continue
        expression = occurrence.expression
        rule = match_colloquial_range_rule(expression)
        if rule is None:
            continue
        supported = colloquial_rule_directions(rule)
        needs_context_validation = (
            expression in CONTEXT_VALIDATED_FIXED_ALIASES
            and standalone != expression
        )
        if len(supported) == 1 and not needs_context_validation:
            append_candidate(expression, supported[0])
            continue
        if standalone == expression:
            append_candidate(
                expression,
                supported[0] if len(supported) == 1 else "past",
            )
            continue
        uncertain.append(occurrence)

    if not uncertain:
        return final_candidates
    try:
        decisions = classify_colloquial_occurrence_directions(
            text,
            uncertain,
            client,
            model,
        )
    except QwenOutputError:
        for occurrence in uncertain:
            expression = occurrence.expression
            if (
                expression in CONTEXT_VALIDATED_FIXED_ALIASES
                and standalone != expression
            ):
                continue
            rule = match_colloquial_range_rule(expression)
            if rule is None:
                continue
            supported = colloquial_rule_directions(rule)
            direction = unique_initial_direction(
                qwen_directions.get(expression, []),
                supported,
            )
            if direction is not None:
                append_candidate(expression, direction)
        return final_candidates

    for index, occurrence in enumerate(uncertain):
        direction = decisions.get(index)
        rule = match_colloquial_range_rule(occurrence.expression)
        if rule is None:
            continue
        supported = colloquial_rule_directions(rule)
        initial_directions = qwen_directions.get(
            occurrence.expression,
            [],
        )
        if direction == "current":
            initial = unique_initial_direction(
                initial_directions,
                supported,
            )
            if initial is not None:
                direction = initial
            elif (
                len(supported) > 1
                and not {
                    item
                    for item in initial_directions
                    if item in {"past", "future"}
                }
            ):
                direction = "past"
        if direction in supported:
            append_candidate(occurrence.expression, direction)
    return final_candidates


def resolve_repeated_standard_occurrences(
    text: str,
    candidates: list[TimeCandidate],
    client: Any,
    model: str,
) -> list[TimeCandidate]:
    """为方向冲突的重复标准表达补充每次出现的位置和方向。"""
    directions_by_expression: dict[str, set[str]] = {}
    for candidate in candidates:
        expression = candidate["expression"]
        if match_colloquial_range_rule(expression) is None:
            directions_by_expression.setdefault(expression, set()).add(
                candidate["direction"]
            )

    target_expressions = {
        expression
        for expression in directions_by_expression
        if len(list(re.finditer(re.escape(expression), text))) > 1
    }
    if not target_expressions:
        return candidates

    occurrences = sorted(
        (
            ColloquialOccurrence(
                expression,
                match.start(),
                match.end(),
            )
            for expression in target_expressions
            for match in re.finditer(re.escape(expression), text)
        ),
        key=lambda item: (item.start, item.end),
    )
    try:
        decisions = classify_colloquial_occurrence_directions(
            text,
            occurrences,
            client,
            model,
        )
    except QwenOutputError:
        return candidates

    resolved = [
        candidate
        for candidate in candidates
        if candidate["expression"] not in target_expressions
    ]
    for index, occurrence in enumerate(occurrences):
        direction = decisions[index]
        if direction == "not_time":
            continue
        resolved.append(
            {
                "expression": occurrence.expression,
                "direction": direction,
                "source_start": occurrence.start,
                "source_end": occurrence.end,
            }
        )
    return resolved


def shift_calendar_months(value: date, months: int) -> date:
    """按自然月平移，并将不存在的日期收敛到目标月末。"""
    month_index = value.year * 12 + value.month - 1 + months
    year, zero_based_month = divmod(month_index, 12)
    month = zero_based_month + 1
    day = min(value.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def shift_relative_datetime(
    value: datetime,
    unit: str,
    amount: int,
) -> datetime:
    """按小时、自然日或自然月平移时间。"""
    if unit == "hour":
        return value + timedelta(hours=amount)
    if unit == "day":
        return value + timedelta(days=amount)
    if unit == "week":
        return value + timedelta(weeks=amount)

    month_factor = {"month": 1, "year": 12}.get(unit)
    if month_factor is None:
        raise ValueError(f"不支持的延后单位：{unit}")
    shifted = shift_calendar_months(
        value.date(),
        amount * month_factor,
    )
    return datetime.combine(shifted, value.time())


def format_natural_day_range(
    start_date: date,
    end_date: date | None = None,
) -> tuple[str, str]:
    """将一个或一段自然日格式化为闭区间。"""
    actual_end = start_date if end_date is None else end_date
    return (
        f"{start_date:%Y-%m-%d} 00:00:00",
        f"{actual_end:%Y-%m-%d} 23:59:59",
    )


def calendar_month_range(
    start_year: int,
    start_month: int,
    end_month: int,
) -> tuple[date, date]:
    """构造月份范围，结束月份较小时自动跨年。"""
    end_year = start_year + int(end_month < start_month)
    return (
        date(start_year, start_month, 1),
        date(
            end_year,
            end_month,
            calendar.monthrange(end_year, end_month)[1],
        ),
    )


def select_bare_month_range(
    base_date: date,
    start_month: int,
    end_month: int,
    direction: str,
) -> tuple[date, date]:
    """结合方向选择无年份月份范围的最近年份。"""
    past_year = base_date.year - int(start_month > base_date.month)
    past_range = calendar_month_range(
        past_year,
        start_month,
        end_month,
    )

    future_year = base_date.year - 1
    future_range = calendar_month_range(
        future_year,
        start_month,
        end_month,
    )
    if future_range[1] < base_date:
        future_range = calendar_month_range(
            base_date.year,
            start_month,
            end_month,
        )

    if direction == "past":
        return past_range
    if direction == "future":
        return future_range
    return min(
        (past_range, future_range),
        key=lambda item: max(
            (item[0] - base_date).days,
            (base_date - item[1]).days,
            0,
        ),
    )


def build_past_range(
    base_time: datetime,
    unit: str,
    amount: int,
    include_today: bool = True,
) -> tuple[str, str]:
    """根据同一基准时间构造过去时间范围。"""
    if amount <= 0:
        raise ValueError("时间数量必须为正整数")

    if unit == "hour":
        start_time = base_time - timedelta(hours=amount)
        return (
            start_time.strftime("%Y-%m-%d %H:%M:%S"),
            base_time.strftime("%Y-%m-%d %H:%M:%S"),
        )

    base_date = base_time.date()
    end_date = (
        base_date if include_today else base_date - timedelta(days=1)
    )

    if unit in {"day", "week"}:
        days = amount if unit == "day" else amount * 7
        start_offset = days - 1 if include_today else days
        start_date = base_date - timedelta(days=start_offset)
    else:
        month_factors = {
            "month": 1,
            "quarter": 3,
            "half_year": 6,
            "year": 12,
        }
        factor = month_factors.get(unit)
        if factor is None:
            raise ValueError(f"不支持的时间单位：{unit}")
        start_date = shift_calendar_months(
            base_date,
            -(amount * factor),
        )

    return (
        f"{start_date:%Y-%m-%d} 00:00:00",
        f"{end_date:%Y-%m-%d} 23:59:59",
    )


def build_future_range(
    base_time: datetime,
    unit: str,
    amount: int,
    include_today: bool = False,
) -> tuple[str, str]:
    """根据同一基准时间构造未来时间范围。"""
    if amount <= 0:
        raise ValueError("时间数量必须为正整数")

    if unit == "hour":
        end_time = base_time + timedelta(hours=amount)
        return (
            base_time.strftime("%Y-%m-%d %H:%M:%S"),
            end_time.strftime("%Y-%m-%d %H:%M:%S"),
        )

    base_date = base_time.date()
    start_date = (
        base_date if include_today else base_date + timedelta(days=1)
    )

    if unit in {"day", "week"}:
        days = amount if unit == "day" else amount * 7
        end_offset = days - 1 if include_today else days
        end_date = base_date + timedelta(days=end_offset)
    else:
        month_factors = {
            "month": 1,
            "quarter": 3,
            "half_year": 6,
            "year": 12,
        }
        factor = month_factors.get(unit)
        if factor is None:
            raise ValueError(f"不支持的时间单位：{unit}")
        end_date = shift_calendar_months(
            base_date,
            amount * factor,
        )

    return (
        f"{start_date:%Y-%m-%d} 00:00:00",
        f"{end_date:%Y-%m-%d} 23:59:59",
    )


def parse_structured_range(
    expression: str,
    direction: str,
    base_time: datetime,
) -> tuple[str, str] | None:
    """解析无需 JioNLP 的确定性结构时间范围。"""
    cleaned = expression.strip()
    match = DELAYED_RANGE_PATTERN.fullmatch(cleaned)

    if match is not None:
        try:
            amount = parse_positive_integer(match.group("number"))
        except ValueError:
            return None
        unit = PARAMETER_UNIT_MAP[match.group("unit")]
        if amount > PARAMETER_UNIT_LIMITS[unit]:
            return None

        suffix = match.group("suffix")
        if match.group("future") is not None:
            if suffix == "后":
                return None
            _window_start, window_end = build_future_range(
                base_time,
                unit,
                amount,
                include_today=False,
            )
            target = datetime.strptime(window_end, DATETIME_FORMAT)
            if unit != "hour":
                target = datetime.combine(
                    target.date() + timedelta(days=1),
                    datetime.min.time(),
                )
        else:
            target = shift_relative_datetime(base_time, unit, amount)

        if suffix == "后":
            if unit == "hour":
                timestamp = target.strftime(DATETIME_FORMAT)
                return timestamp, timestamp
            return format_natural_day_range(target.date())

        if unit == "hour":
            end = (
                shift_relative_datetime(target, "month", 3)
                - timedelta(seconds=1)
            )
            return (
                target.strftime(DATETIME_FORMAT),
                end.strftime(DATETIME_FORMAT),
            )

        end_date = (
            shift_calendar_months(target.date(), 3)
            - timedelta(days=1)
        )
        return format_natural_day_range(target.date(), end_date)

    week_match = STRUCTURED_WEEK_RANGE_PATTERN.fullmatch(cleaned)
    if week_match is not None:
        start_index = WEEKDAY_INDEX[week_match.group("start")]
        end_index = WEEKDAY_INDEX[week_match.group("end")]
        if end_index >= start_index:
            return None
        week_offset = {
            "上": -1,
            "这": 0,
            "本": 0,
            "下": 1,
        }[week_match.group("prefix")[0]]
        monday = (
            base_time.date()
            - timedelta(days=base_time.weekday())
            + timedelta(weeks=week_offset)
        )
        return format_natural_day_range(
            monday + timedelta(days=start_index),
            monday + timedelta(days=end_index + 7),
        )

    month_match = STRUCTURED_MONTH_RANGE_PATTERN.fullmatch(cleaned)
    if month_match is None:
        return None
    try:
        start_month = parse_positive_integer(
            month_match.group("start_month")
        )
        end_month = parse_positive_integer(
            month_match.group("end_month")
        )
    except ValueError:
        return None
    if (
        not 1 <= start_month <= 12
        or not 1 <= end_month <= 12
        or end_month >= start_month
    ):
        return None

    explicit_year = month_match.group("year")
    relative_year = month_match.group("relative_year")
    if explicit_year is not None:
        start_date, end_date = calendar_month_range(
            int(explicit_year),
            start_month,
            end_month,
        )
    elif relative_year is not None:
        start_date, end_date = calendar_month_range(
            base_time.year + RELATIVE_YEAR_OFFSETS[relative_year],
            start_month,
            end_month,
        )
    else:
        start_date, end_date = select_bare_month_range(
            base_time.date(),
            start_month,
            end_month,
            direction,
        )
    return format_natural_day_range(
        start_date,
        end_date,
    )


def half_year_range(year: int, half: int) -> tuple[str, str]:
    """构造指定年份上半年或下半年的完整时间范围。"""
    if half == 1:
        return (
            f"{year:04d}-01-01 00:00:00",
            f"{year:04d}-06-30 23:59:59",
        )
    if half == 2:
        return (
            f"{year:04d}-07-01 00:00:00",
            f"{year:04d}-12-31 23:59:59",
        )
    raise ValueError("半年度编号必须为 1 或 2")


def parse_finite_boundary(value: str) -> datetime:
    """将有限时间边界解析为本地日期时间。"""
    if value in {"-inf", "inf"}:
        raise ValueError("开放时间边界不能转换为半年度")
    try:
        return datetime.strptime(value, DATETIME_FORMAT)
    except ValueError as exc:
        raise ValueError("时间边界格式无效") from exc


def next_half_year(end: str) -> tuple[str, str]:
    """返回给定结束时间之后的第一个完整半年度。"""
    end_time = parse_finite_boundary(end)
    if end_time.month <= 6:
        return half_year_range(end_time.year, 2)
    return half_year_range(end_time.year + 1, 1)


def previous_half_year(start: str) -> tuple[str, str]:
    """返回给定开始时间之前的第一个完整半年度。"""
    start_time = parse_finite_boundary(start)
    if start_time.month <= 6:
        return half_year_range(start_time.year - 1, 2)
    return half_year_range(start_time.year, 1)


def has_year_anchor(expression: str) -> bool:
    """判断表达中是否包含可用于文档周期推断的年份锚点。"""
    return YEAR_ANCHOR_PATTERN.search(expression) is not None


def expression_spans(
    source_text: str,
    expression: str,
) -> list[tuple[int, int]]:
    """返回表达在原文中的全部出现位置。"""
    return [
        match.span()
        for match in re.finditer(re.escape(expression), source_text)
    ]


def position_parsed_results(
    source_text: str,
    parsed_results: list[dict[str, Any]],
) -> list[PositionedResult]:
    """将每个解析结果展开为按原文位置排序的表达实例。"""
    positioned: list[PositionedResult] = []
    for result in parsed_results:
        expression = result.get("expression")
        source_start = result.get("source_start")
        source_end = result.get("source_end")
        if (
            isinstance(expression, str)
            and isinstance(source_start, int)
            and isinstance(source_end, int)
            and 0 <= source_start < source_end <= len(source_text)
            and source_text[source_start:source_end] == expression
        ):
            positioned.append(
                PositionedResult(result, source_start, source_end)
            )
            continue
        spans = (
            expression_spans(source_text, expression)
            if isinstance(expression, str)
            else []
        )
        if spans:
            positioned.extend(
                PositionedResult(result, start, end)
                for start, end in spans
            )
        else:
            positioned.append(PositionedResult(result, None, None))

    def covered_by_longer(
        item: PositionedResult,
        other: PositionedResult,
    ) -> bool:
        if (
            item.start is None
            or item.end is None
            or other.start is None
            or other.end is None
        ):
            return False
        expression = item.result.get("expression")
        other_expression = other.result.get("expression")
        if (
            not isinstance(expression, str)
            or not isinstance(other_expression, str)
            or len(other_expression) <= len(expression)
        ):
            return False
        return other.start <= item.start and item.end <= other.end

    positioned = [
        item
        for item in positioned
        if not any(
            covered_by_longer(item, other)
            for other in positioned
        )
    ]
    return sorted(
        positioned,
        key=lambda item: (
            item.start is None,
            item.start if item.start is not None else len(source_text),
            -(
                (item.end - item.start)
                if item.start is not None and item.end is not None
                else 0
            ),
        ),
    )


def select_semantic_result(
    source_text: str,
    semantic: DocumentSemantic,
    positioned_results: list[PositionedResult],
) -> int | None:
    """选择与文档关键词关联最紧密的有限年份时间结果。"""
    ranked: list[tuple[int, int, int]] = []
    for result_index, positioned in enumerate(positioned_results):
        result = positioned.result
        expression = result.get("expression")
        if not isinstance(expression, str) or not has_year_anchor(expression):
            continue

        start = result.get("start")
        end = result.get("end")
        if not isinstance(start, str) or not isinstance(end, str):
            continue
        if start in {"-inf", "inf"} or end in {"-inf", "inf"}:
            continue

        span_start = positioned.start
        span_end = positioned.end
        if span_start is None or span_end is None:
            continue
        if not (
            semantic.clause_start <= span_start
            and span_end <= semantic.clause_end
        ):
            continue
        overlap_text = (
            source_text[semantic.start:span_end]
            if span_start < semantic.start < span_end
            else ""
        )
        overlaps_year_marker = overlap_text in {"年", "年度"}
        if span_end > semantic.start and not overlaps_year_marker:
            continue

        gap = (
            ""
            if overlaps_year_marker
            else source_text[span_end:semantic.start]
        )
        directly_precedes = (
            overlaps_year_marker
            or DIRECT_MODIFIER_GAP_PATTERN.fullmatch(gap) is not None
        )

        priority = 0 if directly_precedes else 1
        distance = 0 if overlaps_year_marker else semantic.start - span_end
        ranked.append((priority, distance, result_index))

    if not ranked:
        return None
    return min(ranked)[2]


def transform_semantic_ranges(
    source_text: str,
    parsed_results: list[dict[str, Any]],
    semantics: list[DocumentSemantic],
) -> list[dict[str, Any]]:
    """将文档统计周期替换为推断出的相邻完整半年度。"""
    positioned_results = position_parsed_results(
        source_text,
        parsed_results,
    )
    bindings: dict[int, list[DocumentSemantic]] = {}
    for semantic in semantics:
        result_index = select_semantic_result(
            source_text,
            semantic,
            positioned_results,
        )
        if result_index is not None:
            bindings.setdefault(result_index, []).append(semantic)

    transformed: list[dict[str, Any]] = []
    for result_index, positioned in enumerate(positioned_results):
        result = positioned.result
        bound_semantics = bindings.get(result_index)
        if not bound_semantics:
            transformed.append(result)
            continue

        converted = False
        for semantic in sorted(
            bound_semantics,
            key=lambda item: item.start,
        ):
            try:
                if semantic.category == "summary":
                    start, end = next_half_year(result["end"])
                elif semantic.category in {"budget", "plan"}:
                    start, end = previous_half_year(result["start"])
                else:
                    continue
            except (KeyError, TypeError, ValueError):
                continue
            updated = dict(result)
            updated["start"] = start
            updated["end"] = end
            transformed.append(updated)
            converted = True
        if not converted:
            transformed.append(result)
    return transformed


def validate_time_range(time_range: Any) -> tuple[str, str]:
    """校验 JioNLP 返回的时间范围并拒绝逆序结果。"""
    if (
        not isinstance(time_range, list)
        or len(time_range) != 2
        or not all(isinstance(item, str) for item in time_range)
    ):
        raise ValueError("JioNLP 未返回有效的起止时间")

    start, end = time_range
    if start == "inf" or end == "-inf":
        raise ValueError("JioNLP 返回了方向错误的开放时间边界")

    start_time: datetime | None = None
    end_time: datetime | None = None
    if start != "-inf":
        try:
            start_time = datetime.strptime(start, DATETIME_FORMAT)
        except ValueError as exc:
            raise ValueError("JioNLP 返回了格式异常的开始时间") from exc
    if end != "inf":
        try:
            end_time = datetime.strptime(end, DATETIME_FORMAT)
        except ValueError as exc:
            raise ValueError("JioNLP 返回了格式异常的结束时间") from exc
    if (
        start_time is not None
        and end_time is not None
        and start_time > end_time
    ):
        raise ValueError("JioNLP 返回的开始时间晚于结束时间")
    return start, end


def parse_jionlp_result(
    expression: str,
    time_base: float,
    parser: Callable[..., dict[str, Any]],
) -> tuple[str, str, str, str]:
    """调用 JioNLP 并校验其元数据和时间边界。"""
    parsed = parser(expression, time_base=time_base)
    if not isinstance(parsed, dict):
        raise ValueError("JioNLP 未返回有效的解析对象")
    parsed_type = parsed.get("type", "unknown")
    parsed_definition = parsed.get("definition", "unknown")
    if not isinstance(parsed_type, str) or not isinstance(
        parsed_definition,
        str,
    ):
        raise ValueError(
            "JioNLP 返回的 type 和 definition 必须是字符串"
        )
    start, end = validate_time_range(parsed.get("time"))
    return parsed_type, parsed_definition, start, end


def directional_cycle_search_spec(
    expression: str,
) -> tuple[str, int, int] | None:
    """返回裸周期的平移类型、单次跨度和最大搜索次数。"""
    if (
        YEAR_ANCHOR_PATTERN.search(expression)
        or EXPLICIT_RELATIVE_CYCLE_PATTERN.search(expression)
    ):
        return None
    if BARE_ANNUAL_CYCLE_PATTERN.search(expression):
        return "month", 12, 8
    if BARE_MONTHLY_CYCLE_PATTERN.search(expression):
        return "month", 1, 12
    if BARE_WEEKLY_CYCLE_PATTERN.search(expression):
        return "day", 7, 2
    if BARE_DAILY_CYCLE_PATTERN.search(expression):
        return "day", 1, 2
    return None


def parse_directional_cycle(
    expression: str,
    direction: str,
    base_time: datetime,
    parser: Callable[..., dict[str, Any]],
) -> tuple[str, str, str, str]:
    """解析裸周期，并沿目标方向有界搜索最近的合法周期。"""
    search_spec = (
        directional_cycle_search_spec(expression)
        if direction in {"past", "future"}
        else None
    )
    if search_spec is None:
        return parse_jionlp_result(
            expression,
            base_time.timestamp(),
            parser,
        )

    shift_kind, shift_amount, max_shifts = search_spec
    sign = -1 if direction == "past" else 1
    last_error: Exception | None = None
    for shift_count in range(max_shifts + 1):
        if shift_kind == "month":
            shifted_date = shift_calendar_months(
                base_time.date(),
                sign * shift_amount * shift_count,
            )
            attempt_base = datetime.combine(
                shifted_date,
                base_time.time(),
            )
        else:
            attempt_base = base_time + timedelta(
                days=sign * shift_amount * shift_count,
            )

        try:
            parsed = parse_jionlp_result(
                expression,
                attempt_base.timestamp(),
                parser,
            )
        except Exception as exc:
            last_error = exc
            continue

        _parsed_type, _definition, start, end = parsed
        if start in {"-inf", "inf"} or end in {"-inf", "inf"}:
            return parsed
        start_time = datetime.strptime(start, DATETIME_FORMAT)
        end_time = datetime.strptime(end, DATETIME_FORMAT)
        wrong_side = (
            start_time > base_time
            if direction == "past"
            else end_time < base_time
        )
        if not wrong_side:
            return parsed
        last_error = ValueError("裸周期未落在要求的时间方向")

    if last_error is not None:
        raise last_error
    raise ValueError("裸周期搜索未产生有效结果")


def attach_candidate_source(
    result: dict[str, Any],
    candidate: str | TimeCandidate,
) -> None:
    """将候选在原文中的位置附加到解析结果。"""
    if not isinstance(candidate, dict):
        return
    source_start = candidate.get("source_start")
    source_end = candidate.get("source_end")
    if isinstance(source_start, int) and isinstance(source_end, int):
        result["source_start"] = source_start
        result["source_end"] = source_end


def parse_expressions(
    expressions: Sequence[str | TimeCandidate],
    base_timestamp: float,
    parser: Callable[..., dict[str, Any]],
    source_text: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """逐个解析候选表达，并隔离单项失败。"""
    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    base_datetime = datetime.fromtimestamp(base_timestamp)

    for candidate in expressions:
        expression, direction = candidate_parts(candidate)
        colloquial_rule = match_colloquial_range_rule(expression)
        standalone_text = (
            None
            if source_text is None
            else standalone_expression(source_text)
        )
        effective_direction = direction
        if (
            colloquial_rule is not None
            and direction == "unknown"
            and standalone_text == expression.strip()
        ):
            effective_direction = (
                "past"
                if colloquial_rule.past_include_today is not None
                else "future"
            )
        include_today = (
            None
            if colloquial_rule is None
            else colloquial_rule.include_today_for(effective_direction)
        )
        result: dict[str, Any]

        if (
            source_text is not None
            and is_event_anchored_delayed_candidate(
                source_text,
                candidate,
                expression,
            )
        ):
            continue

        try:
            structured_range = parse_structured_range(
                expression,
                direction,
                base_datetime,
            )
        except Exception as exc:
            LOGGER.debug(
                "结构时间规则解析失败：%s",
                expression,
                exc_info=True,
            )
            errors.append(
                {
                    "expression": expression,
                    "stage": "structured_rule",
                    "message": str(exc),
                }
            )
            continue

        if structured_range is not None:
            start, end = structured_range
            result = {
                "expression": expression,
                "type": "time_span",
                "definition": "accurate",
                "start": start,
                "end": end,
            }
            attach_candidate_source(result, candidate)
            results.append(result)
            continue

        if (
            colloquial_rule is not None
            and include_today is None
        ):
            continue

        if (
            colloquial_rule is not None
            and include_today is not None
        ):
            try:
                builder = (
                    build_past_range
                    if effective_direction == "past"
                    else build_future_range
                )
                start, end = builder(
                    base_datetime,
                    unit=colloquial_rule.unit,
                    amount=colloquial_rule.amount,
                    include_today=include_today,
                )
                result = {
                    "expression": expression,
                    "type": "time_span",
                    "definition": "blur",
                    "start": start,
                    "end": end,
                }
                attach_candidate_source(result, candidate)
                results.append(result)
            except Exception as exc:
                LOGGER.debug(
                    "口语时间规则解析失败：%s",
                    expression,
                    exc_info=True,
                )
                errors.append(
                    {
                        "expression": expression,
                        "stage": "colloquial_rule",
                        "message": str(exc),
                    }
                )
            continue

        try:
            parser_expression = normalize_expression_for_parser(expression)
            parsed_type, parsed_definition, start, end = (
                parse_directional_cycle(
                    parser_expression,
                    direction,
                    base_datetime,
                    parser,
                )
            )
            result = {
                "expression": expression,
                "type": parsed_type,
                "definition": parsed_definition,
                "start": start,
                "end": end,
            }
            attach_candidate_source(result, candidate)
            results.append(result)
        except Exception as exc:
            LOGGER.debug(
                "JioNLP 时间解析失败：%s",
                expression,
                exc_info=True,
            )
            errors.append(
                {
                    "expression": expression,
                    "stage": "jionlp",
                    "message": str(exc),
                }
            )

    unique_results: list[dict[str, Any]] = []
    seen_result_keys: set[tuple[Any, ...]] = set()
    for result in results:
        result_key = (
            result.get("expression"),
            result.get("type"),
            result.get("definition"),
            result.get("start"),
            result.get("end"),
            result.get("source_start"),
            result.get("source_end"),
        )
        if result_key not in seen_result_keys:
            unique_results.append(result)
            seen_result_keys.add(result_key)

    return unique_results, errors


def project_time_ranges(
    results: list[dict[str, Any]],
) -> list[list[str]]:
    """只保留起止时间，并按完整时间范围去重。"""
    projected: list[list[str]] = []
    seen: set[tuple[str, str]] = set()
    for result in results:
        start = result.get("start")
        end = result.get("end")
        if not isinstance(start, str) or not isinstance(end, str):
            continue
        key = (start, end)
        if key not in seen:
            projected.append([start, end])
            seen.add(key)
    return projected


def process_text(
    text: str,
    client: Any,
    model: str,
    parser: Callable[..., dict[str, Any]],
    clock: Callable[[], float] = time.time,
) -> FinalOutput:
    """处理一轮输入，只返回“最新”或去重后的时间段。"""
    if "最新" in text:
        return "最新"

    base_timestamp = clock()
    semantics = detect_document_semantics(text)
    local_occurrences = find_colloquial_occurrences(text)
    structured_occurrences = find_structured_occurrences(text)

    try:
        expressions = extract_time_expressions(text, client, model)
    except Exception:
        LOGGER.debug("Qwen 时间表达提取失败", exc_info=True)
        expressions = []

    expressions = resolve_colloquial_candidates(
        text,
        expressions,
        local_occurrences,
        client,
        model,
    )
    structured_candidates: list[TimeCandidate] = [
        {
            "expression": occurrence.expression,
            "direction": "unknown",
        }
        for occurrence in structured_occurrences
    ]
    expressions = validate_candidates(
        text,
        [*expressions, *structured_candidates],
    )
    expressions = resolve_repeated_standard_occurrences(
        text,
        expressions,
        client,
        model,
    )
    results, _errors = parse_expressions(
        expressions,
        base_timestamp,
        parser,
        source_text=text,
    )
    transformed = transform_semantic_ranges(
        text,
        results,
        semantics,
    )
    return project_time_ranges(transformed)


def run_interactive(
    client: Any,
    parser: Callable[..., dict[str, Any]],
    model: str = MODEL,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], Any] = print,
    clock: Callable[[], float] = time.time,
) -> None:
    """循环读取文本，输出每轮解析结果。"""
    while True:
        try:
            text = input_fn("请输入文本（输入 exit 退出）：").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not text or text.lower() in {"exit", "quit"}:
            break

        output = process_text(
            text,
            client,
            model,
            parser,
            clock=clock,
        )
        if isinstance(output, str):
            output_fn(output)
        else:
            output_fn(json.dumps(output, ensure_ascii=False, indent=2))


def main() -> None:
    """创建运行时依赖并启动交互循环。"""
    try:
        with redirect_stdout(StringIO()):
            import jionlp as jio
        from openai import OpenAI
    except ImportError as exc:
        print("[]")
        raise SystemExit(1) from exc

    client = OpenAI(
        base_url=BASE_URL,
        api_key=API_KEY,
        timeout=TIMEOUT,
    )
    run_interactive(client, jio.parse_time)


if __name__ == "__main__":
    main()
