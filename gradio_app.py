#!/usr/bin/env python3
"""为时间抽取与置信度计算提供 Gradio 演示界面。"""

from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import dataclass
from datetime import datetime
from io import StringIO
import json
from typing import Any, Callable

import gradio as gr
from openai import OpenAI

from confidence_calculator import calculate_confidence, parse_compact_date
from semantic_time_extractor import (
    API_KEY,
    BASE_URL,
    CONFIG_PATH,
    MODEL_NAME,
    QWEN_TIMEOUT,
    load_rule_config,
    process_text,
)


REPORT_LAYOUT_CSS = """
.gradio-container {
    width: calc(100% - 16px) !important;
    max-width: 450px !important;
    margin: 0 auto !important;
    padding: 8px 0 !important;
}

.gradio-container .gap {
    gap: 8px !important;
}

.gradio-container label,
.gradio-container label span,
.gradio-container .block-title,
.gradio-container .block-info {
    font-size: 15px !important;
    font-weight: 800 !important;
}

.gradio-container input,
.gradio-container textarea {
    font-size: 15px !important;
    font-weight: 600 !important;
}

.gradio-container input::placeholder,
.gradio-container textarea::placeholder {
    font-size: 14px !important;
    font-weight: 500 !important;
}

.gradio-container button[role="tab"] {
    font-size: 16px !important;
    font-weight: 800 !important;
}

.gradio-container button[role="tab"][aria-selected="true"] {
    color: #1E3A5F !important;
    border-color: #1E3A5F !important;
}

.gradio-container button {
    font-size: 16px !important;
    font-weight: 800 !important;
}

.gradio-container button.primary {
    background: #1E3A5F !important;
    border-color: #1E3A5F !important;
    color: white !important;
}

.gradio-container button.primary:hover {
    background: #152C49 !important;
    border-color: #152C49 !important;
}

.gradio-container button.primary:active {
    background: #102238 !important;
}

.gradio-container input:focus,
.gradio-container textarea:focus {
    border-color: #1E3A5F !important;
    box-shadow: 0 0 0 1px #1E3A5F !important;
}

.gradio-container table th {
    font-size: 14px !important;
    font-weight: 800 !important;
}

.gradio-container table td {
    font-size: 14px !important;
    font-weight: 600 !important;
}

.gradio-container .wrap {
    font-size: 15px !important;
}

#screenshot-query textarea {
    height: 88px !important;
    min-height: 88px !important;
    max-height: 88px !important;
    line-height: 1.45 !important;
    overflow: hidden !important;
    resize: none !important;
    scrollbar-width: none !important;
}

#screenshot-output textarea {
    height: 124px !important;
    min-height: 124px !important;
    max-height: 124px !important;
    overflow: hidden !important;
    resize: none !important;
    scrollbar-width: none !important;
    white-space: pre !important;
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace !important;
    font-size: 18px !important;
    line-height: 1.4 !important;
    color: #1E3A5F !important;
}

#screenshot-query textarea::-webkit-scrollbar,
#screenshot-output textarea::-webkit-scrollbar {
    display: none !important;
}
"""


@dataclass(frozen=True)
class ExtractionRuntime:
    """时间抽取页面共用的运行时依赖。"""

    client: Any
    parser: Any
    config: Any
    model: str = MODEL_NAME


def _compact_datetime(raw: str) -> str:
    """将时间抽取程序的时间点转换为 YYYYMMDD。"""
    try:
        value = datetime.strptime(raw, "%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"无法转换抽取时间：{raw}") from exc
    return value.strftime("%Y%m%d")


def extraction_to_compact_ranges(result: object) -> list[list[str]]:
    """把第一阶段输出转换为置信度程序的时间段输入。"""
    if result == "最新":
        return [["最新"]]
    if result == []:
        return []
    if not isinstance(result, list):
        raise ValueError("时间抽取结果格式错误")

    converted: list[list[str]] = []
    for item in result:
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError("时间抽取结果中的时间段格式错误")
        converted.append([_compact_datetime(item[0]), _compact_datetime(item[1])])
    return converted


def to_json_text(value: object) -> str:
    """将界面结果转换为 gr.JSON 可解析的 JSON 文本。"""
    return json.dumps(value, ensure_ascii=False)


def _screenshot_date(raw: str) -> str:
    """把完整时间点转换为截图所需的日期。"""
    return datetime.strptime(raw, "%Y-%m-%d %H:%M:%S").strftime("%Y-%m-%d")


def to_screenshot_json(value: object) -> str:
    """把时间结果排成最多两个时间段可完整展示的紧凑 JSON。"""
    if not isinstance(value, list) or not value:
        return json.dumps(value, ensure_ascii=False)
    rows = [
        json.dumps(
            [_screenshot_date(raw) for raw in item],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        for item in value
    ]
    return "[\n" + ",\n".join(f"  {row}" for row in rows) + "\n]"


def parse_range_rows(rows: Any) -> list[list[str]]:
    """把 Gradio 表格行转换为置信度程序的时间段输入。"""
    if rows is None:
        return []

    parsed: list[list[str]] = []
    for row in rows:
        start = str(row[0] or "").strip()
        end = str(row[1] or "").strip()
        if not start and not end:
            continue
        if start == "最新":
            if end:
                raise ValueError("“最新”时间段不能填写结束日期")
            parsed.append(["最新"])
            continue
        if not start or not end:
            raise ValueError("普通时间段必须同时填写开始和结束日期")
        parse_compact_date(start)
        parse_compact_date(end)
        parsed.append([start, end])
    return parsed


def create_runtime() -> ExtractionRuntime:
    """初始化一次 Qwen 客户端、JioNLP 解析器和规则配置。"""
    with redirect_stdout(StringIO()):
        import jionlp as jio

    return ExtractionRuntime(
        client=OpenAI(
            base_url=BASE_URL,
            api_key=API_KEY,
            timeout=QWEN_TIMEOUT,
            max_retries=0,
        ),
        parser=jio.parse_time,
        config=load_rule_config(CONFIG_PATH),
    )


def extract_with_runtime(
    text: str,
    runtime: ExtractionRuntime,
) -> str | list[list[str]]:
    """调用现有时间抽取程序。"""
    normalized = text.strip()
    if not normalized:
        raise ValueError("查询文本不能为空")
    return process_text(
        normalized,
        runtime.client,
        runtime.model,
        runtime.parser,
        runtime.config,
    )


def calculate_from_rows(
    rows: Any,
    effective: str,
    expiry: str,
    published: str,
) -> float:
    """校验界面输入并调用现有置信度算法。"""
    return calculate_confidence(
        parse_range_rows(rows),
        effective.strip() or None,
        expiry.strip() or None,
        published.strip(),
    )


def run_full_pipeline(
    text: str,
    effective: str,
    expiry: str,
    published: str,
    runtime: ExtractionRuntime,
    *,
    extractor: Callable[[str, ExtractionRuntime], object] = (extract_with_runtime),
) -> tuple[object, float]:
    """依次运行时间抽取、格式转换和置信度计算。"""
    normalized = text.strip()
    if not normalized:
        raise ValueError("查询文本不能为空")
    extracted = extractor(normalized, runtime)
    score = calculate_confidence(
        extraction_to_compact_ranges(extracted),
        effective.strip() or None,
        expiry.strip() or None,
        published.strip(),
    )
    return extracted, score


def _raise_ui_error(exc: Exception) -> None:
    """把后端异常转换为不会中断服务的界面提示。"""
    raise gr.Error(str(exc)) from exc


def build_demo(runtime: ExtractionRuntime) -> gr.Blocks:
    """构建时间抽取和置信度计算 Gradio 页面。"""

    def extraction_callback(text: str) -> object:
        try:
            return to_screenshot_json(extract_with_runtime(text, runtime))
        except Exception as exc:
            _raise_ui_error(exc)

    def confidence_callback(
        rows: Any,
        effective: str,
        expiry: str,
        published: str,
    ) -> float:
        try:
            return calculate_from_rows(rows, effective, expiry, published)
        except Exception as exc:
            _raise_ui_error(exc)

    with gr.Blocks(
        title="中文时间理解与文件置信度演示系统",
        css=REPORT_LAYOUT_CSS,
    ) as demo:
        with gr.Tab("时间抽取"):
            extraction_text = gr.Textbox(
                label=None,
                lines=3,
                max_lines=3,
                placeholder="例如：查一下最近三个月发布的文件",
                show_label=False,
                autoscroll=False,
                elem_id="screenshot-query",
            )

            extraction_output = gr.Textbox(
                label="抽取结果",
                lines=5,
                max_lines=5,
                interactive=False,
                autoscroll=False,
                elem_id="screenshot-output",
            )

            extraction_button = gr.Button(
                "提取时间",
                variant="primary",
                elem_id="screenshot-extract-button",
            )

            extraction_button.click(
                extraction_callback,
                extraction_text,
                extraction_output,
            )

        with gr.Tab("置信度计算"):
            range_rows = gr.Dataframe(
                headers=["开始日期", "结束日期"],
                datatype=["str", "str"],
                type="array",
                row_count=2,
                col_count=2,
                label="抽取时间段",
            )

            published = gr.Textbox(
                label="发布日期",
                placeholder="必填，如 20250803",
            )

            effective = gr.Textbox(
                label="生效日期",
                placeholder="可留空，如 20250101",
            )

            expiry = gr.Textbox(
                label="失效日期",
                placeholder="可留空，如 20251231",
            )

            confidence_button = gr.Button(
                "计算置信度",
                variant="primary",
            )

            confidence_output = gr.Number(
                label="时间置信度",
                precision=4,
            )

            confidence_button.click(
                confidence_callback,
                [
                    range_rows,
                    effective,
                    expiry,
                    published,
                ],
                confidence_output,
            )

    return demo


def main() -> None:
    """初始化依赖并启动本地 Gradio 服务。"""
    demo = build_demo(create_runtime())
    demo.queue().launch(server_name="127.0.0.1")


if __name__ == "__main__":
    main()
