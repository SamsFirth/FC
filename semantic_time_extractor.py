#!/usr/bin/env python3
"""使用 Qwen 标准化时间语义，再由 Python 和 JioNLP 计算时间范围。"""

from __future__ import annotations

import os
import calendar
import json
import logging
import math
import re
import time
from collections.abc import Mapping
from contextlib import redirect_stdout
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from io import StringIO
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml  # type: ignore[import-untyped]


def positive_float_env(name: str, default: float) -> float:
    """读取严格为正的浮点环境变量，非法值使用默认值。"""
    try:
        value = float(os.getenv(name, str(default)))
    except ValueError:
        return default
    return value if math.isfinite(value) and value > 0 else default


DEFAULT_CONFIG_PATH = Path(__file__).with_name("semantic_time_rules.yaml")
CONFIG_PATH = Path(os.getenv("SEMANTIC_TIME_RULES_CONFIG", str(DEFAULT_CONFIG_PATH)))
BASE_URL = os.getenv("QWEN_BASE_URL", "http://127.0.0.1:8000/v1")
API_KEY = os.getenv("QWEN_API_KEY", "EMPTY")
MODEL_NAME = os.getenv("QWEN_MODEL", "qwen-local")
QWEN_TIMEOUT = positive_float_env("QWEN_TIMEOUT", 30.0)
ALLOWED_OPERATIONS = frozenset({"current_day", "relative_duration", "literal_latest"})
ALLOWED_ACTIONS = frozenset({"next_complete_half_year", "previous_complete_half_year"})
SEMANTIC_TYPES = frozenset(
    {"explicit", "relative", "policy", "business_transform", "not_time"}
)
TIME_DIRECTIONS = frozenset({"past", "future", "current", "unknown"})
DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"
CALENDAR_MONTH_FACTORS = {
    "month": 1,
    "quarter": 3,
    "half_year": 6,
    "year": 12,
}


class RuleConfigError(ValueError):
    """语义时间规则配置不合法。"""


@dataclass(frozen=True)
class CorePolicy:
    id: str
    description: str
    operation: str
    unit: str | None
    amount: int | None
    past_include_today: bool | None
    future_include_today: bool | None
    priority: int


@dataclass(frozen=True)
class BusinessPolicy:
    id: str
    instruction: str
    action: str
    priority: int
    triggers: tuple[str, ...]


@dataclass(frozen=True)
class SemanticRuleConfig:
    version: int
    core_policies: Mapping[str, CorePolicy]
    business_policies: Mapping[str, BusinessPolicy]
    ignored_time_contexts: tuple[Mapping[str, str], ...]
    allowed_units: frozenset[str]
    unit_aliases: Mapping[str, tuple[str, ...]]
    fuzzy_amounts: Mapping[str, int]
    limits: Mapping[str, int]
    relative_year_offsets: Mapping[str, int]
    delayed_open_window_months: int
    direction_guidance: Mapping[str, tuple[str, ...] | str]
    examples: tuple[Mapping[str, Any], ...]
    max_prompt_chars: int
    max_examples: int


@dataclass(frozen=True)
class SemanticCandidate:
    expression: str
    semantic_type: str
    direction: str
    policy_id: str | None = None
    duration_text: str | None = None
    include_today: bool | None = None
    action: str | None = None
    occurrence_index: int | None = None
    parse_expression: str | None = None


def _mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RuleConfigError(f"{field} 必须是对象")
    return value


def _list(value: Any, field: str) -> list[Any]:
    if not isinstance(value, list):
        raise RuleConfigError(f"{field} 必须是数组")
    return value


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RuleConfigError(f"{field} 必须是非空字符串")
    return value.strip()


def _unique_texts(value: Any, field: str) -> tuple[str, ...]:
    """读取不可为空或重复的非空字符串数组。"""
    items = tuple(_text(item, f"{field} 中的值") for item in _list(value, field))
    if not items or len(set(items)) != len(items):
        raise RuleConfigError(f"{field} 不可为空或重复")
    return items


def _positive_int(value: Any, field: str) -> int:
    if type(value) is not int or value <= 0:
        raise RuleConfigError(f"{field} 必须是严格正整数")
    return value


def _optional_bool(rule: Mapping[str, Any], field: str) -> bool | None:
    if field not in rule:
        return None
    value = rule[field]
    if type(value) is not bool:
        raise RuleConfigError(f"{field} 必须是布尔值")
    return value


def raw_rule_config(path: Path) -> dict[str, Any]:
    """读取 YAML，不执行语义校验。"""
    if not path.is_file():
        raise RuleConfigError(f"配置文件不存在或不是普通文件：{path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise RuleConfigError(f"读取配置失败：{exc}") from exc
    return _mapping(raw, "配置文件顶层")


def _positive_mapping(
    value: Any,
    field: str,
    allowed_keys: frozenset[str],
    *,
    require_all: bool,
) -> Mapping[str, int]:
    raw = _mapping(value, field)
    keys = set(raw)
    if not keys.issubset(allowed_keys) or (require_all and keys != set(allowed_keys)):
        raise RuleConfigError(f"{field} 包含非法或缺失单位")
    return MappingProxyType(
        {key: _positive_int(item, f"{field}.{key}") for key, item in raw.items()}
    )


def parse_rule_config(raw: Mapping[str, Any]) -> SemanticRuleConfig:
    """完整校验配置并转换成不可变对象。"""
    version = raw.get("version")
    if type(version) is not int or version != 1:
        raise RuleConfigError(f"不支持的配置版本：{version!r}")

    relative = _mapping(raw.get("relative_time"), "relative_time")
    units = _list(relative.get("allowed_units"), "relative_time.allowed_units")
    allowed_units = frozenset(
        _text(unit, "relative_time.allowed_units 中的单位") for unit in units
    )
    expected_units = frozenset(
        {"hour", "day", "week", "month", "quarter", "half_year", "year"}
    )
    if allowed_units != expected_units or len(units) != len(allowed_units):
        raise RuleConfigError("allowed_units 必须完整且不可重复")
    raw_unit_aliases = _mapping(
        relative.get("unit_aliases"), "relative_time.unit_aliases"
    )
    if set(raw_unit_aliases) != set(allowed_units):
        raise RuleConfigError("relative_time.unit_aliases 必须覆盖全部单位")
    unit_aliases: dict[str, tuple[str, ...]] = {}
    alias_owners: dict[str, str] = {}
    for unit in units:
        aliases = _unique_texts(raw_unit_aliases.get(unit), f"unit_aliases.{unit}")
        for alias in aliases:
            owner = alias_owners.get(alias)
            if owner is not None:
                raise RuleConfigError(
                    f"时间单位别名冲突：{alias!r} 同时属于 {owner} 和 {unit}"
                )
            alias_owners[alias] = unit
        unit_aliases[unit] = aliases
    fuzzy_amounts = _positive_mapping(
        relative.get("fuzzy_amounts"),
        "relative_time.fuzzy_amounts",
        allowed_units - {"hour"},
        require_all=True,
    )
    limits = _positive_mapping(
        relative.get("limits"),
        "relative_time.limits",
        allowed_units,
        require_all=True,
    )
    for fuzzy_unit, fuzzy_amount in fuzzy_amounts.items():
        if fuzzy_amount > limits[fuzzy_unit]:
            raise RuleConfigError(
                f"relative_time.fuzzy_amounts.{fuzzy_unit} 超过对应 limits"
            )
    delayed_months = _positive_int(
        relative.get("delayed_open_window_months"),
        "relative_time.delayed_open_window_months",
    )
    raw_offsets = _mapping(
        relative.get("relative_year_offsets"),
        "relative_time.relative_year_offsets",
    )
    offsets: dict[str, int] = {}
    for alias, offset in raw_offsets.items():
        normalized_alias = _text(alias, "relative_year_offsets 的别名")
        if type(offset) is not int:
            raise RuleConfigError(f"relative_year_offsets.{alias} 必须是整数")
        offsets[normalized_alias] = offset
    if not offsets:
        raise RuleConfigError("relative_year_offsets 不可为空")

    raw_core = _mapping(raw.get("core_policies"), "core_policies")
    core: dict[str, CorePolicy] = {}
    for raw_id, value in raw_core.items():
        policy_id = _text(raw_id, "核心政策 ID")
        rule = _mapping(value, f"核心政策 {policy_id}")
        operation = _text(rule.get("operation"), f"核心政策 {policy_id} 的 operation")
        if operation not in ALLOWED_OPERATIONS:
            raise RuleConfigError(
                f"核心政策 {policy_id} 的 operation 非法：{operation}"
            )
        unit = rule.get("unit")
        amount = rule.get("amount")
        past = _optional_bool(rule, "past_include_today")
        future = _optional_bool(rule, "future_include_today")
        if operation == "relative_duration":
            unit = _text(unit, f"核心政策 {policy_id} 的 unit")
            if unit not in allowed_units:
                raise RuleConfigError(f"核心政策 {policy_id} 的 unit 非法：{unit}")
            amount = _positive_int(amount, f"核心政策 {policy_id} 的 amount")
            if amount > limits[unit]:
                raise RuleConfigError(f"核心政策 {policy_id} 的 amount 超过限制")
            if past is None and future is None:
                raise RuleConfigError(f"核心政策 {policy_id} 至少支持一个时间方向")
        else:
            if any(item is not None for item in (unit, amount, past, future)):
                raise RuleConfigError(
                    f"核心政策 {policy_id} 的 {operation} 不接受范围参数"
                )
            unit = amount = None
        core[policy_id] = CorePolicy(
            id=policy_id,
            description=_text(
                rule.get("description"), f"核心政策 {policy_id} 的 description"
            ),
            operation=operation,
            unit=unit,
            amount=amount,
            past_include_today=past,
            future_include_today=future,
            priority=_positive_int(
                rule.get("priority"), f"核心政策 {policy_id} 的 priority"
            ),
        )
    if not core:
        raise RuleConfigError("core_policies 不可为空")

    business: dict[str, BusinessPolicy] = {}
    for value in _list(raw.get("business_policies"), "business_policies"):
        rule = _mapping(value, "business_policies 中的规则")
        policy_id = _text(rule.get("id"), "业务政策 ID")
        if policy_id in core or policy_id in business:
            raise RuleConfigError(f"规则 ID 冲突：{policy_id}")
        action = _text(rule.get("action"), f"业务政策 {policy_id} 的 action")
        if action not in ALLOWED_ACTIONS:
            raise RuleConfigError(f"业务政策 {policy_id} 的 action 非法：{action}")
        triggers = _unique_texts(
            rule.get("triggers"),
            f"业务政策 {policy_id} 的 triggers",
        )
        business[policy_id] = BusinessPolicy(
            id=policy_id,
            instruction=_text(
                rule.get("instruction"), f"业务政策 {policy_id} 的 instruction"
            ),
            action=action,
            priority=_positive_int(
                rule.get("priority"), f"业务政策 {policy_id} 的 priority"
            ),
            triggers=triggers,
        )

    ignored_contexts: list[Mapping[str, str]] = []
    ignored_context_ids: set[str] = set()
    for index, value in enumerate(
        _list(raw.get("ignored_time_contexts"), "ignored_time_contexts")
    ):
        field = f"ignored_time_contexts[{index}]"
        rule = _mapping(value, field)
        if set(rule) != {"id", "instruction"}:
            raise RuleConfigError(f"{field} 字段不完整或包含未知字段")
        context_id = _text(rule.get("id"), f"{field}.id")
        if context_id in ignored_context_ids:
            raise RuleConfigError(f"ignored_time_contexts ID 重复：{context_id}")
        ignored_context_ids.add(context_id)
        ignored_contexts.append(
            MappingProxyType(
                {
                    "id": context_id,
                    "instruction": _text(
                        rule.get("instruction"), f"{field}.instruction"
                    ),
                }
            )
        )

    raw_guidance = _mapping(raw.get("direction_guidance"), "direction_guidance")
    required_guidance = {
        "future_action_clues",
        "completed_action_clues",
        "past_query_clues",
        "non_time_examples",
        "instruction",
    }
    if set(raw_guidance) != required_guidance:
        raise RuleConfigError("direction_guidance 字段不完整或包含未知字段")
    guidance: dict[str, tuple[str, ...] | str] = {}
    for name, value in raw_guidance.items():
        if name == "instruction":
            guidance[name] = _text(value, "direction_guidance.instruction")
            continue
        guidance[name] = _unique_texts(value, f"direction_guidance.{name}")

    examples: list[Mapping[str, Any]] = []
    for index, value in enumerate(_list(raw.get("examples"), "examples")):
        example = _mapping(value, f"examples[{index}]")
        _text(example.get("input"), f"examples[{index}].input")
        expected = _mapping(example.get("expected"), f"examples[{index}].expected")
        if not expected:
            raise RuleConfigError(f"examples[{index}].expected 不可为空")
        examples.append(MappingProxyType(dict(example)))

    prompt_limits = _mapping(raw.get("prompt_limits"), "prompt_limits")
    max_chars = _positive_int(prompt_limits.get("max_chars"), "prompt_limits.max_chars")
    max_examples = _positive_int(
        prompt_limits.get("max_examples"), "prompt_limits.max_examples"
    )
    if len(examples) > max_examples:
        raise RuleConfigError("examples 数量超过 max_examples")

    config = SemanticRuleConfig(
        version=version,
        core_policies=MappingProxyType(core),
        business_policies=MappingProxyType(business),
        ignored_time_contexts=tuple(ignored_contexts),
        allowed_units=allowed_units,
        unit_aliases=MappingProxyType(unit_aliases),
        fuzzy_amounts=fuzzy_amounts,
        limits=limits,
        relative_year_offsets=MappingProxyType(offsets),
        delayed_open_window_months=delayed_months,
        direction_guidance=MappingProxyType(guidance),
        examples=tuple(examples),
        max_prompt_chars=max_chars,
        max_examples=max_examples,
    )
    for index, example_item in enumerate(config.examples):
        example_input = str(example_item["input"])
        expected = _mapping(example_item["expected"], f"examples[{index}].expected")
        try:
            parsed_candidate = _candidate_from_mapping(dict(expected))
            if parsed_candidate.expression not in example_input:
                raise ValueError("expression 不在案例输入中")
            if parsed_candidate.semantic_type == "not_time":
                if any(
                    value is not None
                    for value in (
                        parsed_candidate.policy_id,
                        parsed_candidate.duration_text,
                        parsed_candidate.include_today,
                        parsed_candidate.action,
                    )
                ):
                    raise ValueError("not_time 不接受额外参数")
            elif (
                len(
                    validate_semantic_payload(
                        example_input,
                        {"time_expressions": [dict(expected)]},
                        config,
                    )
                )
                != 1
            ):
                raise ValueError("expected 不符合语义协议")
        except (KeyError, TypeError, ValueError) as exc:
            raise RuleConfigError(f"examples[{index}] 非法：{exc}") from exc
    return config


def load_rule_config(path: Path) -> SemanticRuleConfig:
    """读取并校验规则配置。"""
    return parse_rule_config(raw_rule_config(path))


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def build_system_prompt(config: SemanticRuleConfig) -> str:
    """将配置编译为要求模型只返回标准语义的紧凑 Prompt。"""
    protocol = [
        "你是时间语义标准化器。只识别输入原文中实际出现的时间表达，不计算最终日期。",
        "只返回 JSON 对象："
        '{"time_expressions":[{"expression":"","semantic_type":"",'
        '"direction":"","policy_id":null,"duration_text":null,'
        '"include_today":null,"action":null,"occurrence_index":null}]}。',
        "semantic_type 只能是 explicit、relative、policy、"
        "business_transform、not_time。",
        "explicit 用于明确年月日、季度、半年和范围；relative 必须填写 "
        "past/future、原文中的 duration_text 和布尔 include_today；"
        "policy 必须填写核心政策 ID；business_transform 必须填写业务政策 ID；"
        "非时间含义标为 not_time 或不返回。",
        "expression 和 duration_text 必须逐字来自原文，且 duration_text 必须是 "
        "expression 的连续子串。多个时间表达分别返回。",
        "同一 expression 在原文出现多次且语义不同时，occurrence_index 必须填写"
        "从 1 开始的出现序号；其他情况填写 null 或省略。",
        "原文已有明确年月日、周期或数量时，必须使用 explicit 或 relative，"
        "不得改写成更宽泛的核心政策。",
        "不得猜测会议、事件或业务节点的日期和间隔；没有明确日期、原文时长"
        "或配置政策时不返回。不得输出最终日期或 JSON 之外的文字。",
        str(config.direction_guidance["instruction"]),
        "未来动作提示：" + "、".join(config.direction_guidance["future_action_clues"]),
        "完成动作提示："
        + "、".join(config.direction_guidance["completed_action_clues"]),
        "过去查询提示：" + "、".join(config.direction_guidance["past_query_clues"]),
        "非时间反例：" + "、".join(config.direction_guidance["non_time_examples"]),
        "模糊数量默认值："
        + "，".join(
            f"{unit}={amount}" for unit, amount in config.fuzzy_amounts.items()
        ),
        "相对年份偏移："
        + "，".join(
            f"{alias}={offset:+d}"
            for alias, offset in config.relative_year_offsets.items()
        ),
        "relative 数量上限："
        + "，".join(f"{unit}={amount}" for unit, amount in config.limits.items()),
    ]
    core_lines = ["核心确定性政策（优先级最高）："]
    for core_policy in sorted(
        config.core_policies.values(),
        key=lambda item: (-item.priority, item.id),
    ):
        details = [f"operation={core_policy.operation}"]
        if core_policy.unit is not None:
            details.extend((f"unit={core_policy.unit}", f"amount={core_policy.amount}"))
        if core_policy.past_include_today is not None:
            details.append(
                f"past_include_today={str(core_policy.past_include_today).lower()}"
            )
        if core_policy.future_include_today is not None:
            details.append(
                f"future_include_today={str(core_policy.future_include_today).lower()}"
            )
        core_lines.append(
            f"- {core_policy.id}: {core_policy.description}；" + "，".join(details)
        )

    business_lines = ["自然语言业务政策："]
    for business_policy in sorted(
        config.business_policies.values(),
        key=lambda item: (-item.priority, item.id),
    ):
        business_lines.append(
            f"- {business_policy.id}（action={business_policy.action}）："
            f"{business_policy.instruction}"
        )

    ignored_context_lines = [
        "不应作为查询时间的语境（命中时标为 not_time，"
        "不得把同一 expression 同时标为其他类型）："
    ]
    for context in config.ignored_time_contexts:
        ignored_context_lines.append(f"- {context['id']}：{context['instruction']}")

    example_lines = ["典型案例："]
    for example in config.examples[: config.max_examples]:
        example_lines.append(
            json.dumps(_plain(example), ensure_ascii=False, separators=(",", ":"))
        )

    prompt = "\n".join(
        protocol + core_lines + business_lines + ignored_context_lines + example_lines
    )
    if len(prompt) > config.max_prompt_chars:
        raise RuleConfigError(
            f"生成的 Prompt 长度 {len(prompt)} 超过限制 {config.max_prompt_chars}"
        )
    return prompt


def parse_json_object(content: str) -> dict[str, Any]:
    """解析模型 JSON；允许外围说明或 Markdown 代码围栏。"""
    if not isinstance(content, str):
        raise ValueError("模型输出必须是文本")
    cleaned = content.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("模型输出不是有效 JSON 对象")
        try:
            value = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError("模型输出不是有效 JSON 对象") from exc
    if not isinstance(value, dict):
        raise ValueError("模型输出顶层必须是 JSON 对象")
    return value


def _candidate_from_mapping(value: Any) -> SemanticCandidate:
    if not isinstance(value, dict):
        raise ValueError("候选必须是对象")
    required = {"expression", "semantic_type", "direction"}
    optional = {
        "policy_id",
        "duration_text",
        "include_today",
        "action",
        "occurrence_index",
    }
    if not required.issubset(value) or not set(value).issubset(required | optional):
        raise ValueError("候选字段不完整或包含未知字段")
    normalized = {field: value.get(field) for field in required | optional}
    expression = normalized["expression"]
    semantic_type = normalized["semantic_type"]
    direction = normalized["direction"]
    if not isinstance(expression, str) or not expression:
        raise ValueError("expression 必须是非空字符串")
    if semantic_type not in SEMANTIC_TYPES or direction not in TIME_DIRECTIONS:
        raise ValueError("候选枚举值非法")
    for field in ("policy_id", "duration_text", "action"):
        if normalized[field] is not None and not isinstance(normalized[field], str):
            raise ValueError(f"{field} 必须是字符串或 null")
    if (
        normalized["include_today"] is not None
        and type(normalized["include_today"]) is not bool
    ):
        raise ValueError("include_today 必须是布尔值或 null")
    occurrence_index = normalized["occurrence_index"]
    if occurrence_index is not None and (
        type(occurrence_index) is not int or occurrence_index <= 0
    ):
        raise ValueError("occurrence_index 必须是正整数或 null")
    return SemanticCandidate(
        expression=expression,
        semantic_type=semantic_type,
        direction=direction,
        policy_id=normalized["policy_id"],
        duration_text=normalized["duration_text"],
        include_today=normalized["include_today"],
        action=normalized["action"],
        occurrence_index=occurrence_index,
    )


FUZZY_QUANTITY_TEXT_PATTERN = re.compile(r"(?:几|数|若干|一些|些)(?:个)?")
MAX_DURATION_EVIDENCE_CHARS = 24
MAX_DURATION_FRAGMENT_CANDIDATES = 128
DURATION_NUMBER_CHARS = frozenset(
    "0123456789０１２３４５６７８９零〇一二两三四五六七八九十百千万亿点."
)


def _expression_spans(text: str, expression: str) -> tuple[tuple[int, int], ...]:
    return tuple(
        (match.start(), match.end())
        for match in re.finditer(re.escape(expression), text)
    )


def _candidate_spans(
    text: str,
    candidate: SemanticCandidate,
) -> tuple[tuple[int, int], ...]:
    """返回候选对应的原文位置；出现序号从 1 开始。"""
    spans = _expression_spans(text, candidate.expression)
    if candidate.occurrence_index is None:
        return spans
    index = candidate.occurrence_index - 1
    return (spans[index],) if 0 <= index < len(spans) else ()


def _candidate_precedence(
    candidate: SemanticCandidate,
    config: SemanticRuleConfig,
) -> tuple[int, int]:
    if candidate.semantic_type == "business_transform":
        business_policy = config.business_policies.get(candidate.policy_id or "")
        return 4, business_policy.priority if business_policy else 0
    if candidate.semantic_type == "relative":
        return 3, 0
    if candidate.semantic_type == "explicit":
        return 2, 0
    if candidate.semantic_type == "policy":
        core_policy = config.core_policies.get(candidate.policy_id or "")
        return 1, core_policy.priority if core_policy else 0
    return 0, 0


def _filter_overlapping_candidates(
    text: str,
    candidates: list[SemanticCandidate],
    config: SemanticRuleConfig,
) -> list[SemanticCandidate]:
    """同表达保留高优先级语义；被长表达完全覆盖的短表达不重复执行。"""
    best_by_expression: dict[tuple[str, str, int | None], SemanticCandidate] = {}
    for candidate in candidates:
        key = (
            candidate.expression,
            candidate.direction,
            candidate.occurrence_index,
        )
        current = best_by_expression.get(key)
        if current is None or _candidate_precedence(
            candidate, config
        ) > _candidate_precedence(current, config):
            best_by_expression[key] = candidate

    selected = set(best_by_expression.values())
    result: list[SemanticCandidate] = []
    for candidate in candidates:
        if candidate not in selected or candidate in result:
            continue
        own_spans = _candidate_spans(text, candidate)
        longer_spans = [
            span
            for other in selected
            if len(other.expression) > len(candidate.expression)
            for span in _candidate_spans(text, other)
        ]
        fully_covered = bool(own_spans) and all(
            any(
                long_start <= start and end <= long_end
                for long_start, long_end in longer_spans
            )
            for start, end in own_spans
        )
        if not fully_covered:
            result.append(candidate)
    return result


COMPOUND_TIME_SEPARATOR_PATTERN = re.compile(r"\s*(?:以及|和|与|及|、|，|,|；|;)\s*")
ATOMIC_TIME_PATTERN = re.compile(
    r"(?<!\d)\d{4}\s*年|(?<!\d)\d{8}(?!\d)|"
    r"Q[1-4]|第?[一二三四1-4]\s*季度|[上下]半年|"
    r"\d{1,2}\s*月(?:\s*\d{1,2}\s*[日号])?|\d{1,2}\s*[日号]",
    re.IGNORECASE,
)


def _year_context(
    expression: str,
    config: SemanticRuleConfig,
) -> str | None:
    """提取可继承给后续并列周期的明确年份上下文。"""
    explicit = re.search(r"(?<!\d)(\d{4}\s*年)", expression)
    if explicit is not None:
        return explicit.group(1)
    for alias in sorted(config.relative_year_offsets, key=len, reverse=True):
        if alias in expression:
            return alias
    return None


def _has_atomic_time_evidence(
    expression: str,
    config: SemanticRuleConfig,
) -> bool:
    return bool(
        ATOMIC_TIME_PATTERN.search(expression)
        or any(alias in expression for alias in config.relative_year_offsets)
    )


def _compound_unit_suffix(parts: list[str]) -> str | None:
    """取得并列缩写末项中可向前继承的时间单位。"""
    tail = parts[-1]
    if re.search(r"季度$", tail):
        return "季度"
    if re.search(r"半年$", tail):
        return "半年"
    if re.search(r"(?<!\d)\d{4}\s*年$", tail):
        return "年"
    if re.search(r"月$", tail):
        return "月"
    return None


def _complete_compound_unit(
    part: str,
    suffix: str | None,
    config: SemanticRuleConfig,
) -> str:
    """补全“第一、第三季度”等前项省略的时间单位。"""
    if suffix is None or part.endswith(suffix):
        return part
    context = _year_context(part, config)
    stem = part[len(context) :] if context and part.startswith(context) else part
    patterns = {
        "季度": r"第?[一二三四1-4]",
        "半年": r"[上下]",
        "年": r"\d{4}",
        "月": r"\d{1,2}",
    }
    pattern = patterns.get(suffix)
    return part + suffix if pattern and re.fullmatch(pattern, stem.strip()) else part


def _split_compound_explicit_candidate(
    candidate: SemanticCandidate,
    config: SemanticRuleConfig,
) -> list[SemanticCandidate]:
    """把并列明确时间拆为原子候选；范围表达仍保持整体。"""
    if candidate.semantic_type not in {"explicit", "business_transform"}:
        return [candidate]
    if "之间" in candidate.expression:
        return [candidate]
    parts = [
        part.strip()
        for part in COMPOUND_TIME_SEPARATOR_PATTERN.split(candidate.expression)
        if part.strip()
    ]
    suffix = _compound_unit_suffix(parts) if len(parts) >= 2 else None
    parse_parts = [_complete_compound_unit(part, suffix, config) for part in parts]
    if len(parts) < 2 or not all(
        _has_atomic_time_evidence(part, config) for part in parse_parts
    ):
        return [candidate]

    inherited_year: str | None = None
    expanded: list[SemanticCandidate] = []
    for part, completed_part in zip(parts, parse_parts):
        own_year = _year_context(completed_part, config)
        if own_year is not None:
            inherited_year = own_year
        parse_expression = completed_part
        if own_year is None and inherited_year is not None:
            parse_expression = inherited_year + completed_part
        expanded.append(
            SemanticCandidate(
                expression=part,
                semantic_type=candidate.semantic_type,
                direction=candidate.direction,
                policy_id=candidate.policy_id,
                duration_text=candidate.duration_text,
                include_today=candidate.include_today,
                action=candidate.action,
                parse_expression=(
                    parse_expression if parse_expression != part else None
                ),
            )
        )
    return expanded


def _expand_compound_explicit_candidates(
    candidates: list[SemanticCandidate],
    config: SemanticRuleConfig,
) -> list[SemanticCandidate]:
    expanded: list[SemanticCandidate] = []
    for candidate in candidates:
        expanded.extend(_split_compound_explicit_candidate(candidate, config))
    return expanded


def _occurrence_index_at(
    text: str,
    expression: str,
    start: int,
) -> int | None:
    spans = _expression_spans(text, expression)
    if len(spans) <= 1:
        return None
    for index, span in enumerate(spans, start=1):
        if span[0] == start:
            return index
    return None


def _adjacent_time_patterns(
    config: SemanticRuleConfig,
) -> tuple[re.Pattern[str], re.Pattern[str]]:
    aliases = "|".join(
        re.escape(alias)
        for alias in sorted(
            config.relative_year_offsets,
            key=len,
            reverse=True,
        )
    )
    year = rf"(?:{aliases}|(?<!\d)\d{{4}}\s*年)"
    cycle = (
        r"(?:Q[1-4]|第?[一二三四1-4]\s*季度|[上下]半年|"
        r"\d{1,2}\s*月(?:\s*\d{1,2}\s*[日号])?|"
        r"(?<!\d)\d{8}(?!\d))"
    )
    complete = rf"(?:{year}\s*{cycle}?|{cycle})"
    shorthand = rf"(?:\d{{4}}|{year}\s*(?:第?[一二三四1-4]|[上下]|\d{{1,2}}))"
    connector = r"(?:以及|和|与|及|、|，|,|；|;)"
    following = re.compile(
        rf"^\s*{connector}\s*(?P<atom>{complete})",
        re.IGNORECASE,
    )
    preceding = re.compile(
        rf"(?P<atom>{complete}|{shorthand})\s*{connector}\s*$",
        re.IGNORECASE,
    )
    return preceding, following


def _recovered_atomic_candidate(
    text: str,
    source: SemanticCandidate,
    expression: str,
    start: int,
    parse_expression: str,
) -> SemanticCandidate:
    return SemanticCandidate(
        expression=expression,
        semantic_type=source.semantic_type,
        direction=source.direction,
        policy_id=source.policy_id,
        action=source.action,
        occurrence_index=_occurrence_index_at(text, expression, start),
        parse_expression=(parse_expression if parse_expression != expression else None),
    )


def _recover_adjacent_explicit_candidates(
    text: str,
    candidates: list[SemanticCandidate],
    config: SemanticRuleConfig,
) -> list[SemanticCandidate]:
    """从原文并列结构恢复 Qwen 遗漏的相邻明确时间。"""
    preceding, following = _adjacent_time_patterns(config)
    recovered = list(candidates)
    known = set(recovered)
    for source in list(candidates):
        if source.semantic_type not in {"explicit", "business_transform"}:
            continue
        for start, end in _candidate_spans(text, source):
            after = following.match(text[end:])
            if after is not None:
                expression = after.group("atom")
                atom_start = end + after.start("atom")
                inherited_year = _year_context(
                    source.parse_expression or source.expression,
                    config,
                )
                parse_expression = (
                    inherited_year + expression
                    if inherited_year is not None
                    and _year_context(expression, config) is None
                    else expression
                )
                candidate = _recovered_atomic_candidate(
                    text,
                    source,
                    expression,
                    atom_start,
                    parse_expression,
                )
                if candidate not in known:
                    recovered.append(candidate)
                    known.add(candidate)

            before = preceding.search(text[:start])
            if before is not None:
                expression = before.group("atom")
                atom_start = before.start("atom")
                suffix = _compound_unit_suffix([expression, source.expression])
                parse_expression = _complete_compound_unit(
                    expression,
                    suffix,
                    config,
                )
                candidate = _recovered_atomic_candidate(
                    text,
                    source,
                    expression,
                    atom_start,
                    parse_expression,
                )
                if candidate not in known:
                    recovered.append(candidate)
                    known.add(candidate)
    return recovered


BOOK_TITLE_PATTERN = re.compile(r"《(?P<title>[^》]+)》")
COMPACT_DATE_PATTERN = re.compile(r"(?<!\d)\d{8}(?!\d)")
BODY_DATE_PREFIX_PATTERN = re.compile(r"(?:截至|截止到|截止|自|从|于|在)$")
BODY_DATE_SUFFIX_PATTERN = re.compile(r"^(?:发布|生效|失效|实施|发生|出台|印发|截止)")


def _book_title_blockers(text: str) -> list[SemanticCandidate]:
    """把书名号内的文件标题作为确定性的非查询时间区域。"""
    blockers: list[SemanticCandidate] = []
    for match in BOOK_TITLE_PATTERN.finditer(text):
        title = match.group("title")
        blockers.append(
            SemanticCandidate(
                expression=title,
                semantic_type="not_time",
                direction="unknown",
                occurrence_index=_occurrence_index_at(
                    text,
                    title,
                    match.start("title"),
                ),
            )
        )
    return blockers


def _body_compact_date_candidates(text: str) -> list[SemanticCandidate]:
    """恢复书名号外、带明确正文时间语境的 8 位日期。"""
    title_spans = [match.span() for match in BOOK_TITLE_PATTERN.finditer(text)]
    candidates: list[SemanticCandidate] = []
    for match in COMPACT_DATE_PATTERN.finditer(text):
        if any(
            title_start <= match.start() and match.end() <= title_end
            for title_start, title_end in title_spans
        ):
            continue
        before = text[max(0, match.start() - 4) : match.start()]
        after = text[match.end() : match.end() + 4]
        if not (
            BODY_DATE_PREFIX_PATTERN.search(before)
            or BODY_DATE_SUFFIX_PATTERN.match(after)
        ):
            continue
        expression = match.group()
        candidates.append(
            SemanticCandidate(
                expression=expression,
                semantic_type="explicit",
                direction="past",
                occurrence_index=_occurrence_index_at(
                    text,
                    expression,
                    match.start(),
                ),
            )
        )
    return candidates


def _apply_configured_business_policy(
    text: str,
    candidates: list[SemanticCandidate],
    config: SemanticRuleConfig,
) -> list[SemanticCandidate]:
    """当原文唯一命中业务规则时，纠正模型返回的普通明确时间。"""
    policy_text = BOOK_TITLE_PATTERN.sub("", text)
    matches = [
        policy
        for policy in config.business_policies.values()
        if any(trigger in policy_text for trigger in policy.triggers)
    ]
    if len(matches) != 1:
        return candidates
    policy = matches[0]
    result: list[SemanticCandidate] = []
    for candidate in candidates:
        if candidate.semantic_type != "explicit":
            result.append(candidate)
            continue
        result.append(
            SemanticCandidate(
                expression=candidate.expression,
                semantic_type="business_transform",
                direction=candidate.direction,
                policy_id=policy.id,
                action=policy.action,
                occurrence_index=candidate.occurrence_index,
                parse_expression=candidate.parse_expression,
            )
        )
    return result


def _is_blocked_by_not_time(
    text: str,
    candidate: SemanticCandidate,
    blockers: list[SemanticCandidate],
) -> bool:
    """仅在原文位置被 not_time 覆盖时否决时间候选。"""
    candidate_spans = _candidate_spans(text, candidate)
    if not candidate_spans:
        return False
    for blocker in blockers:
        all_blocker_spans = _expression_spans(text, blocker.expression)
        if (
            blocker.expression == candidate.expression
            and blocker.occurrence_index is None
            and len(all_blocker_spans) > 1
        ):
            # 重复文本缺少位置时不能把全部出现位置一并否决。
            continue
        blocker_spans = _candidate_spans(text, blocker)
        if blocker_spans and all(
            any(
                blocked_start <= start and end <= blocked_end
                for blocked_start, blocked_end in blocker_spans
            )
            for start, end in candidate_spans
        ):
            return True
    return False


def _configured_relative_year_candidates(
    text: str,
    config: SemanticRuleConfig,
) -> list[SemanticCandidate]:
    """从原文恢复模型可能合并或漏掉的配置化相对年份。"""
    candidates: list[SemanticCandidate] = []
    for expression, offset in config.relative_year_offsets.items():
        if expression not in text:
            continue
        direction = "past" if offset < 0 else "future" if offset > 0 else "current"
        candidates.append(
            SemanticCandidate(
                expression=expression,
                semantic_type="explicit",
                direction=direction,
            )
        )
    return candidates


def validate_semantic_payload(
    text: str,
    payload: Mapping[str, Any],
    config: SemanticRuleConfig,
) -> list[SemanticCandidate]:
    """逐项校验模型候选；非法候选不影响同批其他候选。"""
    if not isinstance(payload, Mapping):
        raise ValueError("模型输出顶层必须是对象")
    raw_candidates = payload.get("time_expressions")
    if not isinstance(raw_candidates, list):
        raise ValueError("time_expressions 必须是数组")

    accepted: list[SemanticCandidate] = []
    seen: set[SemanticCandidate] = set()
    for raw_candidate in raw_candidates:
        try:
            candidate = _candidate_from_mapping(raw_candidate)
            if candidate.expression not in text:
                raise ValueError("expression 不在原文中")
            if (
                candidate.occurrence_index is not None
                and candidate.occurrence_index
                > len(_expression_spans(text, candidate.expression))
            ):
                raise ValueError("occurrence_index 超出原文出现次数")
            if candidate.semantic_type == "not_time":
                if candidate.direction != "unknown" or any(
                    item is not None
                    for item in (
                        candidate.policy_id,
                        candidate.duration_text,
                        candidate.include_today,
                        candidate.action,
                    )
                ):
                    raise ValueError("not_time 参数非法")
            elif candidate.semantic_type == "explicit":
                if any(
                    item is not None
                    for item in (
                        candidate.policy_id,
                        candidate.duration_text,
                        candidate.include_today,
                        candidate.action,
                    )
                ):
                    raise ValueError("explicit 不接受额外参数")
            elif candidate.semantic_type == "relative":
                if (
                    candidate.direction not in {"past", "future"}
                    or not candidate.duration_text
                    or candidate.duration_text not in candidate.expression
                    or type(candidate.include_today) is not bool
                    or any(
                        item is not None
                        for item in (candidate.policy_id, candidate.action)
                    )
                ):
                    raise ValueError("relative 参数非法")
            elif candidate.semantic_type == "policy":
                if candidate.policy_id not in config.core_policies:
                    raise ValueError("未知核心政策")
                if any(
                    item is not None
                    for item in (
                        candidate.duration_text,
                        candidate.include_today,
                        candidate.action,
                    )
                ):
                    raise ValueError("policy 不接受额外参数")
            elif candidate.semantic_type == "business_transform":
                business_policy_id = candidate.policy_id
                if (
                    business_policy_id is None
                    or business_policy_id not in config.business_policies
                ):
                    raise ValueError("未知业务政策")
                expected_action = config.business_policies[business_policy_id].action
                if candidate.action not in {None, expected_action}:
                    raise ValueError("业务动作与政策不一致")
                if any(
                    item is not None
                    for item in (
                        candidate.duration_text,
                        candidate.include_today,
                    )
                ):
                    raise ValueError("business_transform 不接受范围参数")
            if candidate not in seen:
                seen.add(candidate)
                accepted.append(candidate)
        except (KeyError, TypeError, ValueError):
            continue
    return accepted


def shift_calendar_months(value: date, months: int) -> date:
    """按自然月平移，并将不存在的月末日期收敛到当月最后一天。"""
    month_index = value.year * 12 + value.month - 1 + months
    year, zero_based_month = divmod(month_index, 12)
    month = zero_based_month + 1
    day = min(value.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def format_natural_day_range(
    start_date: date,
    end_date: date | None = None,
) -> tuple[str, str]:
    actual_end = start_date if end_date is None else end_date
    return (
        f"{start_date:%Y-%m-%d} 00:00:00",
        f"{actual_end:%Y-%m-%d} 23:59:59",
    )


def build_directional_range(
    base_time: datetime,
    unit: str,
    amount: int,
    direction: str,
    include_today: bool,
) -> tuple[str, str]:
    """围绕单一基准时间构造过去或未来闭区间。"""
    if amount <= 0:
        raise ValueError("时间数量必须为正整数")
    if direction not in {"past", "future"}:
        raise ValueError("时间方向必须是 past 或 future")

    sign = -1 if direction == "past" else 1
    if unit == "hour":
        shifted = base_time + timedelta(hours=sign * amount)
        start, end = (
            (shifted, base_time) if direction == "past" else (base_time, shifted)
        )
        return start.strftime(DATETIME_FORMAT), end.strftime(DATETIME_FORMAT)

    base_date = base_time.date()
    near_date = base_date if include_today else base_date + timedelta(days=sign)
    if unit in {"day", "week"}:
        days = amount * (7 if unit == "week" else 1)
        far_date = base_date + timedelta(days=sign * (days - int(include_today)))
    else:
        factor = CALENDAR_MONTH_FACTORS.get(unit)
        if factor is None:
            raise ValueError(f"不支持的时间单位：{unit}")
        far_date = shift_calendar_months(base_date, sign * amount * factor)

    start_date, end_date = (
        (far_date, near_date) if direction == "past" else (near_date, far_date)
    )
    return format_natural_day_range(start_date, end_date)


def _unit_aliases(
    config: SemanticRuleConfig,
) -> list[tuple[str, str]]:
    return sorted(
        (
            (alias, unit)
            for unit, unit_aliases in config.unit_aliases.items()
            for alias in unit_aliases
        ),
        key=lambda item: len(item[0]),
        reverse=True,
    )


def _configured_fuzzy_duration(
    fragment: str,
    config: SemanticRuleConfig,
) -> tuple[str, int] | None:
    """读取原文中的配置化模糊数量，不推断未登记的数量词。"""
    aliases = _unit_aliases(config)
    for alias, unit in aliases:
        if not fragment.endswith(alias):
            continue
        quantity_text = fragment[: -len(alias)]
        if FUZZY_QUANTITY_TEXT_PATTERN.fullmatch(quantity_text):
            amount = config.fuzzy_amounts.get(unit)
            if amount is None:
                raise ValueError(f"{unit} 没有模糊数量默认值")
            return unit, amount
    return None


def _duration_from_time_delta(
    fragment: str,
    result: Any,
    config: SemanticRuleConfig,
) -> tuple[str, int]:
    """校验单个 JioNLP time_delta，并转换为程序支持的单位。"""
    if not isinstance(result, Mapping) or result.get("type") != "time_delta":
        raise ValueError("时长证据无法解析为 time_delta")
    delta = result.get("time")
    if not isinstance(delta, Mapping):
        raise ValueError("time_delta.time 必须是对象")
    nonzero = [
        (unit, value)
        for unit, value in delta.items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value != 0
    ]
    if len(nonzero) != 1 or len(nonzero) != len(delta):
        raise ValueError("时长证据必须表示单一非零时间单位")

    unit, raw_amount = nonzero[0]
    numeric_amount = float(raw_amount)
    if not math.isfinite(numeric_amount) or numeric_amount <= 0:
        raise ValueError("时长数量必须是有限正数")
    if result.get("definition") != "accurate":
        exact_half_year = (
            fragment in config.unit_aliases.get("half_year", ())
            and unit == "year"
            and numeric_amount == 0.5
        )
        if not exact_half_year:
            raise ValueError("模糊时长没有配置固定数量")
    if unit == "year" and not numeric_amount.is_integer():
        months = numeric_amount * 12
        if not months.is_integer():
            raise ValueError("年份小数无法转换为完整月份")
        unit, numeric_amount = "month", months
    if unit not in {"hour", "day", "month", "year"}:
        raise ValueError(f"不支持的 time_delta 单位：{unit}")
    if not numeric_amount.is_integer():
        raise ValueError("时长数量必须可转换为正整数")

    amount = int(numeric_amount)
    if amount > config.limits[unit]:
        raise ValueError(f"时长数量超过 {unit} 安全上限")
    return unit, amount


def _duration_fragments(
    text: str,
    config: SemanticRuleConfig,
) -> list[tuple[int, int, str]]:
    """枚举以配置单位结尾的原文片段，较长片段优先。"""
    fragments: list[tuple[int, int, str]] = []
    seen: set[tuple[int, int]] = set()
    for alias, _ in _unit_aliases(config):
        for match in re.finditer(re.escape(alias), text):
            end = match.end()
            first_start = max(0, end - MAX_DURATION_EVIDENCE_CHARS)
            for start in range(first_start, match.start() + 1):
                if (
                    start > 0
                    and text[start - 1] in DURATION_NUMBER_CHARS
                    and text[start] in DURATION_NUMBER_CHARS
                ):
                    continue
                key = (start, end)
                if key in seen or (start == 0 and end == len(text)):
                    continue
                seen.add(key)
                fragments.append((start, end, text[start:end]))
                if len(fragments) > MAX_DURATION_FRAGMENT_CANDIDATES:
                    return fragments
    return fragments


def parse_duration_evidence(
    duration_text: str,
    base_timestamp: float,
    parser: Any,
    config: SemanticRuleConfig,
) -> tuple[str, int]:
    """从原文片段中取得一个可验证的时长单位和正整数数量。"""
    fuzzy = _configured_fuzzy_duration(duration_text, config)
    if fuzzy is not None:
        return fuzzy

    try:
        full_result = parser(duration_text, time_base=base_timestamp)
    except (TypeError, ValueError):
        full_result = None
    if isinstance(full_result, Mapping):
        if full_result.get("type") == "time_delta":
            return _duration_from_time_delta(duration_text, full_result, config)
        if (
            full_result.get("type") == "time_span"
            and full_result.get("definition") == "accurate"
        ):
            raise ValueError("准确日历时间不能作为滚动时长")

    fragments = _duration_fragments(duration_text, config)
    if len(fragments) > MAX_DURATION_FRAGMENT_CANDIDATES:
        raise ValueError("原文时长候选过多")

    recovered: list[tuple[int, int, str, int]] = []
    recovered_spans: set[tuple[int, int]] = set()
    for start, end, fragment in fragments:
        try:
            value = _configured_fuzzy_duration(fragment, config)
            if value is None:
                result = parser(fragment, time_base=base_timestamp)
                value = _duration_from_time_delta(fragment, result, config)
        except (TypeError, ValueError):
            continue
        if (start, end) not in recovered_spans:
            recovered_spans.add((start, end))
            recovered.append((start, end, value[0], value[1]))

    maximal = [
        item
        for item in recovered
        if not any(
            other[0] <= item[0]
            and item[1] <= other[1]
            and (other[0], other[1]) != (item[0], item[1])
            for other in recovered
        )
    ]
    if len(maximal) != 1:
        raise ValueError("原文片段不包含唯一可验证时长")
    _, _, unit, amount = maximal[0]
    return unit, amount


def _policy_literal_duration_range(
    candidate: SemanticCandidate,
    base_timestamp: float,
    parser: Any,
    config: SemanticRuleConfig,
) -> tuple[str, str] | None:
    """用政策原文中的明确时长覆盖其模糊默认跨度。"""
    aliases = "|".join(re.escape(alias) for alias, _ in _unit_aliases(config))
    number_chars = re.escape("".join(DURATION_NUMBER_CHARS))
    if not re.search(
        rf"[{number_chars}]+(?:个)?\s*(?:{aliases})",
        candidate.expression,
    ):
        return None

    policy = config.core_policies[candidate.policy_id or ""]
    if policy.operation != "relative_duration":
        return None
    include_today = (
        policy.past_include_today
        if candidate.direction == "past"
        else policy.future_include_today
        if candidate.direction == "future"
        else None
    )
    if include_today is None:
        return None
    try:
        unit, amount = parse_duration_evidence(
            candidate.expression,
            base_timestamp,
            parser,
            config,
        )
        return build_directional_range(
            datetime.fromtimestamp(base_timestamp),
            unit,
            amount,
            candidate.direction,
            include_today,
        )
    except Exception:
        return None


def _parse_time_endpoint(value: Any, *, is_end: bool) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime.combine(
            value,
            datetime.max.time().replace(microsecond=0)
            if is_end
            else datetime.min.time(),
        )
    if not isinstance(value, str):
        raise ValueError("JioNLP 时间端点必须是字符串")
    text = value.strip()
    formats = (
        DATETIME_FORMAT,
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%Y-%m",
        "%Y",
    )
    for pattern in formats:
        try:
            parsed = datetime.strptime(text, pattern)
        except ValueError:
            continue
        if pattern == "%Y":
            return (
                datetime(parsed.year, 12, 31, 23, 59, 59)
                if is_end
                else datetime(parsed.year, 1, 1)
            )
        if pattern == "%Y-%m":
            if is_end:
                last_day = calendar.monthrange(parsed.year, parsed.month)[1]
                return datetime(parsed.year, parsed.month, last_day, 23, 59, 59)
            return datetime(parsed.year, parsed.month, 1)
        if pattern == "%Y-%m-%d":
            return parsed.replace(hour=23, minute=59, second=59) if is_end else parsed
        return parsed
    raise ValueError(f"无法识别 JioNLP 时间端点：{value!r}")


def _normalize_time_span_result(
    result: Any,
    open_window_months: int,
) -> tuple[str, str]:
    """规范化 JioNLP time_span，并将开放端点收敛为固定月数。"""
    if not isinstance(result, Mapping):
        raise ValueError("JioNLP 返回值必须是对象")
    endpoints = result.get("time")
    if not isinstance(endpoints, (list, tuple)) or len(endpoints) != 2:
        raise ValueError("JioNLP time 必须包含两个端点")
    raw_start, raw_end = endpoints
    start_open = raw_start == "-inf"
    end_open = raw_end == "inf"
    if start_open and end_open:
        raise ValueError("时间范围两端不能同时无限")

    if start_open:
        end = _parse_time_endpoint(raw_end, is_end=True)
        start_date = shift_calendar_months(end.date(), -open_window_months)
        start = datetime.combine(start_date, datetime.min.time())
    else:
        start = _parse_time_endpoint(raw_start, is_end=False)

    if end_open:
        shifted_date = shift_calendar_months(start.date(), open_window_months)
        end = datetime.combine(shifted_date, datetime.min.time()) - timedelta(seconds=1)
    else:
        end = _parse_time_endpoint(raw_end, is_end=True)

    if start > end and start.year == end.year and start.month > end.month:
        end = datetime.combine(
            shift_calendar_months(end.date(), 12),
            end.time(),
        )
    if start > end:
        raise ValueError("明确时间范围起点晚于终点")
    return start.strftime(DATETIME_FORMAT), end.strftime(DATETIME_FORMAT)


QUARTER_ALIAS_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:(\d{4})\s*年?\s*)?"
    r"Q([1-4])(?![A-Za-z0-9]|\s*季度)",
    re.IGNORECASE,
)


def normalize_quarter_aliases(expression: str) -> str:
    """将 JioNLP 不支持的 Q1～Q4 缩写转换为标准季度表达。"""

    def replacement(match: re.Match[str]) -> str:
        year = f"{match.group(1)}年" if match.group(1) else ""
        return f"{year}第{match.group(2)}季度"

    return QUARTER_ALIAS_PATTERN.sub(replacement, expression)


def parse_explicit_expression(
    expression: str,
    base_timestamp: float,
    parser: Any,
    open_window_months: int,
) -> tuple[str, str]:
    """调用 JioNLP 解析明确表达，并规范化时间范围。"""
    normalized = normalize_quarter_aliases(expression)
    result = parser(normalized, time_base=base_timestamp)
    return _normalize_time_span_result(result, open_window_months)


BETWEEN_TIME_PATTERN = re.compile(r"^(.+?)(?:和|与)(.+?)之间$")


def parse_between_time_range(
    expression: str,
    base_timestamp: float,
    parser: Any,
    config: SemanticRuleConfig,
) -> tuple[str, str] | None:
    """解析“时间 A 和时间 B 之间”，弥补 JioNLP 只取左端点的问题。"""
    match = BETWEEN_TIME_PATTERN.fullmatch(expression.strip())
    if match is None:
        return None
    left, right = (part.strip() for part in match.groups())
    if not (
        _has_atomic_time_evidence(left, config)
        and _has_atomic_time_evidence(right, config)
    ):
        return None
    inherited_year = _year_context(left, config)
    if inherited_year is not None and _year_context(right, config) is None:
        right = inherited_year + right
    left_range = parse_explicit_expression(
        left,
        base_timestamp,
        parser,
        config.delayed_open_window_months,
    )
    right_range = parse_explicit_expression(
        right,
        base_timestamp,
        parser,
        config.delayed_open_window_months,
    )
    return left_range[0], right_range[1]


def _is_intraday_expression(expression: str) -> bool:
    return (
        re.search(
            r"凌晨|早上|上午|中午|下午|傍晚|晚上|夜里|夜间|"
            r"小时|分钟|\d{1,2}:\d{2}|"
            r"(?:\d{1,2}|[零〇一二两三四五六七八九十]{1,3})"
            r"\s*(?:点|时)(?:半|一刻|三刻|\d{1,2}\s*分)?",
            expression,
        )
        is not None
    )


def parse_standard_text_evidence(
    text: str,
    base_timestamp: float,
    parser: Any,
    config: SemanticRuleConfig,
) -> tuple[tuple[str, str], bool] | None:
    """解析整句标准时间；布尔值表示是否为准确强证据。"""
    try:
        result = parser(text, time_base=base_timestamp)
    except Exception:
        return None
    if (
        not isinstance(result, Mapping)
        or result.get("type") != "time_span"
        or result.get("definition") not in {"accurate", "blur"}
    ):
        return None

    accurate = result["definition"] == "accurate"
    if not accurate:
        try:
            parse_duration_evidence(text, base_timestamp, parser, config)
        except Exception:
            return None
    try:
        value = _normalize_time_span_result(result, config.delayed_open_window_months)
    except (TypeError, ValueError):
        return None
    if not _is_intraday_expression(text):
        start = datetime.strptime(value[0], DATETIME_FORMAT)
        end = datetime.strptime(value[1], DATETIME_FORMAT)
        value = format_natural_day_range(start.date(), end.date())
    return value, accurate


def half_year_range(year: int, half: int) -> tuple[str, str]:
    if half not in {1, 2}:
        raise ValueError("半年编号必须是 1 或 2")
    if half == 1:
        return (
            f"{year:04d}-01-01 00:00:00",
            f"{year:04d}-06-30 23:59:59",
        )
    return (
        f"{year:04d}-07-01 00:00:00",
        f"{year:04d}-12-31 23:59:59",
    )


def apply_business_action(
    action: str,
    start: str,
    end: str,
) -> tuple[str, str]:
    """把被提及的统计周期转换为业务规定的完整半年。"""
    start_date = datetime.strptime(start, DATETIME_FORMAT).date()
    end_date = datetime.strptime(end, DATETIME_FORMAT).date()
    if action == "next_complete_half_year":
        return (
            half_year_range(end_date.year, 2)
            if end_date.month <= 6
            else half_year_range(end_date.year + 1, 1)
        )
    if action == "previous_complete_half_year":
        return (
            half_year_range(start_date.year - 1, 2)
            if start_date.month <= 6
            else half_year_range(start_date.year, 1)
        )
    raise ValueError(f"不支持的业务动作：{action}")


def _resolve_relative_years(
    expression: str,
    base_year: int,
    offsets: Mapping[str, int],
) -> tuple[str, bool]:
    resolved = expression
    changed = False
    for alias in sorted(offsets, key=len, reverse=True):
        if alias in resolved:
            resolved = resolved.replace(alias, f"{base_year + offsets[alias]:04d}年")
            changed = True
    return resolved, changed


def _shift_datetime_months(value: datetime, months: int) -> datetime:
    return datetime.combine(
        shift_calendar_months(value.date(), months),
        value.time(),
    )


def _anchor_explicit_range(
    value: tuple[str, str],
    base_time: datetime,
    direction: str,
    expression: str,
) -> tuple[str, str]:
    """把无年份周期移动到最近的指定过去/未来周期。"""
    start = datetime.strptime(value[0], DATETIME_FORMAT)
    end = datetime.strptime(value[1], DATETIME_FORMAT)
    intraday = _is_intraday_expression(expression)

    def shift_cycle(sign: int) -> None:
        nonlocal start, end
        if re.search(r"周|星期|礼拜", expression):
            delta = timedelta(days=7 * sign)
            start, end = start + delta, end + delta
        elif intraday:
            delta = timedelta(days=sign)
            start, end = start + delta, end + delta
        elif "号" in expression or re.search(r"\d+\s*日", expression):
            start = _shift_datetime_months(start, sign)
            end = _shift_datetime_months(end, sign)
        else:
            start = _shift_datetime_months(start, 12 * sign)
            end = _shift_datetime_months(end, 12 * sign)

    if direction == "past":
        while end > base_time if intraday else end.date() > base_time.date():
            shift_cycle(-1)
    elif direction == "future":
        while start < base_time if intraday else start.date() < base_time.date():
            shift_cycle(1)
    return start.strftime(DATETIME_FORMAT), end.strftime(DATETIME_FORMAT)


def _execute_explicit(
    candidate: SemanticCandidate,
    base_timestamp: float,
    parser: Any,
    config: SemanticRuleConfig,
) -> tuple[str, str]:
    base_time = datetime.fromtimestamp(base_timestamp)
    expression = candidate.parse_expression or candidate.expression
    year_offset = config.relative_year_offsets.get(expression)
    if year_offset is not None:
        target_year = base_time.year + year_offset
        return format_natural_day_range(
            date(target_year, 1, 1),
            date(target_year, 12, 31),
        )

    resolved, relative_year_resolved = _resolve_relative_years(
        expression,
        base_time.year,
        config.relative_year_offsets,
    )
    resolved = normalize_quarter_aliases(resolved)
    value = parse_between_time_range(
        resolved,
        base_timestamp,
        parser,
        config,
    ) or parse_explicit_expression(
        resolved,
        base_timestamp,
        parser,
        config.delayed_open_window_months,
    )
    has_explicit_year = (
        relative_year_resolved
        or re.search(r"(?<!\d)\d{4}(?:\s*年|[-/.])", resolved) is not None
    )
    return (
        value
        if has_explicit_year
        else _anchor_explicit_range(value, base_time, candidate.direction, expression)
    )


def extract_semantic_candidates(
    text: str,
    client: Any,
    model: str,
    prompt: str,
    config: SemanticRuleConfig,
) -> list[SemanticCandidate]:
    """单次调用 Qwen，获取并校验标准语义候选。"""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": text},
        ],
        temperature=0.1,
        max_tokens=1024,
        response_format={"type": "json_object"},
        extra_body={
            "top_k": 20,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    content = response.choices[0].message.content or ""
    return validate_semantic_payload(text, parse_json_object(content), config)


def execute_candidate(
    candidate: SemanticCandidate,
    base_timestamp: float,
    parser: Any,
    config: SemanticRuleConfig,
) -> tuple[str, str]:
    """把一条已校验语义执行为确定的起止时间。"""
    base_time = datetime.fromtimestamp(base_timestamp)
    if candidate.semantic_type == "relative":
        if candidate.duration_text is None or candidate.include_today is None:
            raise ValueError("relative 候选缺少参数")
        if candidate.duration_text in config.relative_year_offsets:
            return _execute_explicit(
                SemanticCandidate(
                    expression=candidate.duration_text,
                    semantic_type="explicit",
                    direction=candidate.direction,
                ),
                base_timestamp,
                parser,
                config,
            )
        unit, amount = parse_duration_evidence(
            candidate.duration_text,
            base_timestamp,
            parser,
            config,
        )
        return build_directional_range(
            base_time,
            unit,
            amount,
            candidate.direction,
            candidate.include_today,
        )

    if candidate.semantic_type == "explicit":
        return _execute_explicit(candidate, base_timestamp, parser, config)

    if candidate.semantic_type == "policy":
        if candidate.policy_id is None:
            raise ValueError("policy 候选缺少政策 ID")
        core_policy = config.core_policies[candidate.policy_id]
        if core_policy.operation == "current_day":
            return format_natural_day_range(base_time.date())
        if core_policy.operation == "relative_duration":
            include_today = (
                core_policy.past_include_today
                if candidate.direction == "past"
                else core_policy.future_include_today
                if candidate.direction == "future"
                else None
            )
            if (
                core_policy.unit is None
                or core_policy.amount is None
                or include_today is None
            ):
                raise ValueError(
                    f"政策 {core_policy.id} 不支持方向 {candidate.direction}"
                )
            return build_directional_range(
                base_time,
                core_policy.unit,
                core_policy.amount,
                candidate.direction,
                include_today,
            )
        raise ValueError(f"不支持的核心政策动作：{core_policy.operation}")

    if candidate.semantic_type == "business_transform":
        if candidate.policy_id is None:
            raise ValueError("business_transform 候选缺少政策 ID")
        original = _execute_explicit(candidate, base_timestamp, parser, config)
        business_policy = config.business_policies[candidate.policy_id]
        return apply_business_action(business_policy.action, *original)

    raise ValueError(f"不支持执行的语义类型：{candidate.semantic_type}")


def process_text(
    text: str,
    client: Any,
    model: str,
    parser: Any,
    config: SemanticRuleConfig,
    clock: Any = time.time,
) -> str | list[list[str]]:
    """优先处理“最新”，否则完成时间提取、计算、排序和去重。"""
    normalized_text = text.strip()
    if not normalized_text:
        return []
    if "最新" in normalized_text:
        return "最新"
    base_timestamp = float(clock())
    try:
        prompt = build_system_prompt(config)
        for attempt in range(2):
            try:
                candidates = extract_semantic_candidates(
                    normalized_text, client, model, prompt, config
                )
                break
            except Exception as exc:
                if attempt:
                    raise
                logging.debug("Qwen 时间语义提取失败，将重试：%s", exc)
    except Exception as exc:  # 模型服务属于进程外边界
        logging.warning("Qwen 时间语义提取最终失败：%s", exc)
        return []

    known_candidates = set(candidates)
    for recovered in _configured_relative_year_candidates(normalized_text, config):
        if recovered not in known_candidates:
            candidates.append(recovered)
            known_candidates.add(recovered)

    candidates = _recover_adjacent_explicit_candidates(
        normalized_text,
        candidates,
        config,
    )
    candidates = _expand_compound_explicit_candidates(candidates, config)
    candidates.extend(_body_compact_date_candidates(normalized_text))
    candidates = _apply_configured_business_policy(
        normalized_text,
        candidates,
        config,
    )
    candidates.extend(_book_title_blockers(normalized_text))
    not_time_candidates = [
        candidate for candidate in candidates if candidate.semantic_type == "not_time"
    ]
    candidates = [
        candidate
        for candidate in candidates
        if candidate.semantic_type != "not_time"
        and not _is_blocked_by_not_time(
            normalized_text,
            candidate,
            not_time_candidates,
        )
    ]
    has_not_time_evidence = bool(not_time_candidates)

    if any(
        candidate.semantic_type == "policy"
        and candidate.policy_id is not None
        and config.core_policies[candidate.policy_id].operation == "literal_latest"
        for candidate in candidates
    ):
        return "最新"

    successful: list[tuple[SemanticCandidate, tuple[str, str]]] = []
    failed: list[tuple[SemanticCandidate, Exception]] = []
    for candidate in candidates:
        try:
            value = execute_candidate(candidate, base_timestamp, parser, config)
            if value[0] > value[1]:
                raise ValueError("时间范围起点晚于终点")
            successful.append((candidate, value))
        except Exception as exc:  # 单项隔离，其他候选继续
            failed.append((candidate, exc))
    selected_candidates = _filter_overlapping_candidates(
        normalized_text,
        [candidate for candidate, _ in successful],
        config,
    )
    selected = set(selected_candidates)
    ranges = [value for candidate, value in successful if candidate in selected]
    only_one_policy = (
        len(selected_candidates) == 1
        and selected_candidates[0].semantic_type == "policy"
    )
    literal_policy_range = (
        _policy_literal_duration_range(
            selected_candidates[0],
            base_timestamp,
            parser,
            config,
        )
        if only_one_policy
        else None
    )
    if literal_policy_range is not None:
        ranges = [literal_policy_range]

    standard_recovered = False
    if (
        (not ranges or only_one_policy)
        and literal_policy_range is None
        and not has_not_time_evidence
    ):
        standard = parse_standard_text_evidence(
            normalized_text, base_timestamp, parser, config
        )
        if standard is not None:
            standard_range, accurate = standard
            if not ranges or (only_one_policy and accurate):
                ranges = [standard_range]
                standard_recovered = True
    for candidate, exc in failed:
        expected_rejection = isinstance(exc, (TypeError, ValueError))
        log = (
            logging.debug
            if standard_recovered or expected_rejection
            else logging.warning
        )
        log("时间候选执行失败（%s）：%s", candidate.expression, exc)
    unique_ranges = sorted(set(ranges), key=lambda item: (item[0], item[1]))
    return [[start, end] for start, end in unique_ranges]


def run_interactive(
    client: Any,
    parser: Any,
    config: SemanticRuleConfig,
    *,
    model: str = MODEL_NAME,
    input_fn: Any = input,
    clock: Any = time.time,
) -> None:
    """循环读取一句文本，并且只向标准输出写入 JSON 结果。"""
    while True:
        try:
            text = input_fn("请输入文本（输入 exit 退出）：")
        except (EOFError, KeyboardInterrupt, StopIteration):
            break
        normalized = text.strip()
        if not normalized or normalized.lower() in {"exit", "quit"}:
            break
        output = process_text(normalized, client, model, parser, config, clock=clock)
        print(json.dumps(output, ensure_ascii=False, indent=2))


def main() -> None:
    """加载本地依赖并启动交互程序。"""
    try:
        config = load_rule_config(CONFIG_PATH)
        build_system_prompt(config)
    except RuleConfigError as exc:
        raise SystemExit(f"配置错误：{exc}") from None

    with redirect_stdout(StringIO()):
        import jionlp as jio
    from openai import OpenAI

    client = OpenAI(
        base_url=BASE_URL,
        api_key=API_KEY,
        timeout=QWEN_TIMEOUT,
        max_retries=0,
    )
    run_interactive(client, jio.parse_time, config)


if __name__ == "__main__":
    main()
