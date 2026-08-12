#!/usr/bin/env python3
"""根据查询时间和文件业务日期计算一个时间置信度。"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from datetime import date, datetime
from typing import TypeAlias


DateInterval: TypeAlias = tuple[date, date]

DECAY_HALF_LIFE_DAYS = 365
MIN_QUERY_HALF_LIFE_DAYS = 7
MAX_QUERY_HALF_LIFE_DAYS = 180
PUBLISH_SCORE_WEIGHT = 0.65
VALIDITY_SCORE_WEIGHT = 0.35
OUTPUT_PRECISION = 4


def parse_compact_date(raw: str) -> date:
    """解析严格的 YYYYMMDD 日期。"""
    if (
        not isinstance(raw, str)
        or len(raw) != 8
        or not raw.isascii()
        or not raw.isdigit()
    ):
        raise ValueError("日期必须是 8 位数字，格式为 YYYYMMDD")
    try:
        return datetime.strptime(raw, "%Y%m%d").date()
    except ValueError as exc:
        raise ValueError(f"无效日期：{raw}") from exc


def inclusive_days(start: date, end: date) -> int:
    """计算包含首尾日期的自然日数量。"""
    if start > end:
        raise ValueError("开始日期不能晚于结束日期")
    return (end - start).days + 1


def interval_overlap_days(
    first: DateInterval,
    second: DateInterval,
) -> int:
    """计算两个闭区间的重合自然日数量。"""
    overlap_start = max(first[0], second[0])
    overlap_end = min(first[1], second[1])
    if overlap_start > overlap_end:
        return 0
    return inclusive_days(overlap_start, overlap_end)


def interval_gap_days(
    first: DateInterval,
    second: DateInterval,
) -> int:
    """计算两个不重合闭区间最近边界的日期差。"""
    if first[1] < second[0]:
        return (second[0] - first[1]).days
    if second[1] < first[0]:
        return (first[0] - second[1]).days
    return 0


def normalize_ranges(
    ranges: list[DateInterval],
) -> list[DateInterval]:
    """排序并合并重复、重合或相邻的时间段。"""
    merged: list[DateInterval] = []
    for current in sorted(ranges):
        if merged and (current[0] - merged[-1][1]).days <= 1:
            merged[-1] = (
                merged[-1][0],
                max(merged[-1][1], current[1]),
            )
        else:
            merged.append(current)
    return merged


def parse_query_ranges(
    extracted_ranges: object,
    today: date,
) -> list[DateInterval]:
    """校验、解析并合并日期区间及“最新”单日区间。"""
    if not isinstance(extracted_ranges, Sequence) or isinstance(
        extracted_ranges,
        (str, bytes),
    ):
        raise ValueError("抽取时间必须是时间段数组")

    ranges: list[DateInterval] = []
    for item in extracted_ranges:
        if (
            not isinstance(item, Sequence)
            or isinstance(item, (str, bytes))
            or not all(isinstance(value, str) for value in item)
        ):
            raise ValueError("每个时间段必须包含两个 8 位日期，或单独的“最新”")
        if len(item) == 1:
            if item[0] != "最新":
                raise ValueError("单值时间段只能填写“最新”")
            ranges.append((today, today))
            continue
        if len(item) != 2:
            raise ValueError("每个时间段必须包含两个 8 位日期，或单独的“最新”")
        if "最新" in item:
            raise ValueError("“最新”时间段不能填写结束日期")
        start = parse_compact_date(item[0])
        end = parse_compact_date(item[1])
        inclusive_days(start, end)
        ranges.append((start, end))
    return normalize_ranges(ranges)


def parse_validity_interval(
    effective_date: str | None,
    expiry_date: str | None,
) -> DateInterval | None:
    """解析必须同时存在或同时缺失的生效、失效日期。"""
    effective_missing = effective_date is None or effective_date == ""
    expiry_missing = expiry_date is None or expiry_date == ""
    if effective_missing != expiry_missing:
        raise ValueError("生效日期和失效日期必须同时填写或同时留空")
    if effective_missing:
        return None
    if not isinstance(effective_date, str) or not isinstance(
        expiry_date,
        str,
    ):
        raise ValueError("生效日期和失效日期格式错误")

    interval = (
        parse_compact_date(effective_date),
        parse_compact_date(expiry_date),
    )
    if interval[0] > interval[1]:
        raise ValueError("生效日期不能晚于失效日期")
    return interval


def distance_decay(
    distance_days: int,
    half_life_days: float = DECAY_HALF_LIFE_DAYS,
) -> float:
    """按指定半衰期计算时间距离分数。"""
    if distance_days < 0:
        raise ValueError("时间距离不能为负数")
    if half_life_days <= 0:
        raise ValueError("半衰期必须大于 0")
    return 2 ** (-distance_days / half_life_days)


def query_half_life_days(query: DateInterval) -> float:
    """根据查询跨度生成 7～180 天的动态半衰期。"""
    return min(
        MAX_QUERY_HALF_LIFE_DAYS,
        max(MIN_QUERY_HALF_LIFE_DAYS, inclusive_days(*query) / 2),
    )


def best_validity_coverage(
    queries: list[DateInterval],
    validity: DateInterval,
) -> float:
    """返回有效期对多个“或”查询区间的最佳覆盖率。"""
    return max(
        interval_overlap_days(query, validity) / inclusive_days(*query)
        for query in queries
    )


def score_against_validity(
    queries: list[DateInterval],
    validity: DateInterval,
    publish_date: date,
) -> float:
    """按发布时间 65%、有效期覆盖 35% 组合评分。"""
    publish_score = best_publish_score(queries, publish_date)
    validity_score = best_validity_coverage(queries, validity)
    return (
        PUBLISH_SCORE_WEIGHT * publish_score
        + VALIDITY_SCORE_WEIGHT * validity_score
    )


def score_against_publish_date(
    query: DateInterval,
    publish_date: date,
) -> float:
    """发布日期在区间内得 1，否则按查询跨度动态衰减。"""
    inclusive_days(*query)
    if query[0] <= publish_date <= query[1]:
        return 1.0
    return distance_decay(
        interval_gap_days(
            query,
            (publish_date, publish_date),
        ),
        query_half_life_days(query),
    )


def best_publish_score(
    queries: list[DateInterval],
    publish_date: date,
) -> float:
    """返回发布日期对多个“或”查询区间的最佳匹配分。"""
    return max(
        score_against_publish_date(query, publish_date) for query in queries
    )


def rounded_score(score: float) -> float:
    """将分数限制到 0～1，并保留 4 位小数。"""
    return float(round(min(1.0, max(0.0, score)), OUTPUT_PRECISION))


def calculate_confidence(
    extracted_ranges: object,
    effective_date: str | None,
    expiry_date: str | None,
    publish_date: str,
    *,
    clock: Callable[[], float] = time.time,
) -> float:
    """计算并返回一个时间置信度。"""
    published = parse_compact_date(publish_date)
    base_timestamp = float(clock())
    today = datetime.fromtimestamp(base_timestamp).date()
    if published > today:
        raise ValueError("发布日期不能晚于当前日期")

    validity = parse_validity_interval(
        effective_date,
        expiry_date,
    )
    ranges = parse_query_ranges(extracted_ranges, today)

    if not ranges:
        if validity is not None and today > validity[1]:
            return 0.0
        return rounded_score(distance_decay((today - published).days))

    if validity is not None:
        return rounded_score(
            score_against_validity(ranges, validity, published)
        )

    return rounded_score(best_publish_score(ranges, published))


def prompt_nonnegative_integer(
    prompt: str,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], object],
) -> int:
    """循环读取非负整数。"""
    while True:
        raw = input_fn(prompt).strip()
        try:
            value = int(raw)
        except ValueError:
            value = -1
        if value >= 0 and str(value) == raw:
            return value
        output_fn("请输入非负整数。")


def prompt_date(
    prompt: str,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], object],
    *,
    allow_latest: bool = False,
    not_after: date | None = None,
) -> str:
    """循环读取合法日期，并按需接受“最新”或限制最晚日期。"""
    while True:
        raw = input_fn(prompt).strip()
        if allow_latest and raw == "最新":
            return raw
        if not raw and not allow_latest:
            output_fn("该日期不能为空。")
            continue
        try:
            parsed = parse_compact_date(raw)
        except ValueError as exc:
            output_fn(str(exc))
            continue
        if not_after is not None and parsed > not_after:
            output_fn("发布日期不能晚于当前日期")
            continue
        return raw


def prompt_query_ranges(
    count: int,
    today: date,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], object],
) -> list[list[str]]:
    """读取指定数量的合法时间段。"""
    ranges: list[list[str]] = []
    for index in range(1, count + 1):
        while True:
            start_raw = prompt_date(
                f"请输入第 {index} 个时间段开始日期（YYYYMMDD，或输入“最新”）：",
                input_fn,
                output_fn,
                allow_latest=True,
            )
            if start_raw == "最新":
                ranges.append(["最新"])
                output_fn(
                    "已将“最新”按今天"
                    f"（{today:%Y%m%d}）作为该时间段，无需输入结束日期。"
                )
                break
            end_raw = prompt_date(
                f"请输入第 {index} 个时间段结束日期（YYYYMMDD）：",
                input_fn,
                output_fn,
            )
            try:
                inclusive_days(
                    parse_compact_date(start_raw),
                    parse_compact_date(end_raw),
                )
            except ValueError as exc:
                output_fn(str(exc))
                continue
            ranges.append([start_raw, end_raw])
            break
    return ranges


def prompt_validity_dates(
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], object],
) -> tuple[str | None, str | None]:
    """读取同时填写或同时留空的生效、失效日期。"""
    while True:
        effective = input_fn("请输入生效日期（YYYYMMDD，没有请直接回车）：").strip()
        expiry = input_fn("请输入失效日期（YYYYMMDD，没有请直接回车）：").strip()
        effective_value = effective or None
        expiry_value = expiry or None
        try:
            parse_validity_interval(
                effective_value,
                expiry_value,
            )
        except ValueError as exc:
            output_fn(str(exc))
            continue
        return effective_value, expiry_value


def run_interactive(
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], object] = print,
    *,
    clock: Callable[[], float] = time.time,
) -> None:
    """执行一轮命令行输入并输出一个置信度。"""
    try:
        base_timestamp = float(clock())
        today = datetime.fromtimestamp(base_timestamp).date()
        count = prompt_nonnegative_integer(
            "请输入抽取时间段数量（0 表示为空）：",
            input_fn,
            output_fn,
        )
        ranges = prompt_query_ranges(
            count,
            today,
            input_fn,
            output_fn,
        )
        effective, expiry = prompt_validity_dates(
            input_fn,
            output_fn,
        )
        published = prompt_date(
            "请输入发布日期（YYYYMMDD，必填）：",
            input_fn,
            output_fn,
            not_after=today,
        )
        result = calculate_confidence(
            ranges,
            effective,
            expiry,
            published,
            clock=lambda: base_timestamp,
        )
    except (EOFError, KeyboardInterrupt):
        return
    output_fn(json.dumps(result, ensure_ascii=False))


def main() -> None:
    """启动命令行交互。"""
    run_interactive()


if __name__ == "__main__":
    main()
