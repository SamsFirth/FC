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
    width: calc(100% - 32px) !important;
    max-width: 1100px !important;
    margin-inline: auto !important;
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
    """构建包含两个独立功能和一键链路的 Gradio 页面。"""

    def extraction_callback(text: str) -> object:
        try:
            return to_json_text(extract_with_runtime(text, runtime))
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

    def pipeline_callback(
        text: str,
        effective: str,
        expiry: str,
        published: str,
    ) -> tuple[object, float]:
        try:
            extracted, score = run_full_pipeline(
                text, effective, expiry, published, runtime
            )
            return to_json_text(extracted), score
        except Exception as exc:
            _raise_ui_error(exc)

    with gr.Blocks(
        title="中文时间理解与文件置信度演示系统",
        css=REPORT_LAYOUT_CSS,
    ) as demo:
        gr.Markdown(
            "# 中文时间理解与文件置信度演示系统\n"
            "自然语言时间抽取与文件时间置信度的一体化演示。"
        )

        with gr.Tab("时间抽取"):
            gr.Markdown("输入一句查询，结果为“最新”、时间段列表或空数组。")
            extraction_text = gr.Textbox(
                label="查询文本",
                lines=3,
                placeholder="例如：查一下最近三个月发布的文件",
            )
            extraction_button = gr.Button("提取时间", variant="primary")
            extraction_output = gr.JSON(label="抽取结果")
            extraction_button.click(
                extraction_callback,
                extraction_text,
                extraction_output,
            )

        with gr.Tab("置信度计算"):
            gr.Markdown("普通日期使用 8 位 `YYYYMMDD`；输入“最新”时结束日期留空。")
            range_rows = gr.Dataframe(
                headers=["开始日期", "结束日期"],
                datatype=["str", "str"],
                type="array",
                row_count=2,
                col_count=2,
                label="抽取时间段",
            )
            with gr.Row():
                effective = gr.Textbox(
                    label="生效日期",
                    placeholder="可留空",
                )
                expiry = gr.Textbox(
                    label="失效日期",
                    placeholder="可留空",
                )
                published = gr.Textbox(
                    label="发布日期",
                    placeholder="必填，如 20250803",
                )
            confidence_button = gr.Button("计算置信度", variant="primary")
            confidence_output = gr.Number(label="时间置信度", precision=4)
            confidence_button.click(
                confidence_callback,
                [range_rows, effective, expiry, published],
                confidence_output,
            )

        with gr.Tab("一键完整处理"):
            gr.Markdown("一次完成时间抽取、格式转换和置信度计算。")
            pipeline_text = gr.Textbox(
                label="查询文本",
                lines=3,
                placeholder="例如：查一下最近三个月发布的文件",
            )
            with gr.Row():
                pipeline_effective = gr.Textbox(
                    label="生效日期",
                    placeholder="可留空",
                )
                pipeline_expiry = gr.Textbox(
                    label="失效日期",
                    placeholder="可留空",
                )
                pipeline_published = gr.Textbox(
                    label="发布日期",
                    placeholder="必填，如 20250803",
                )
            pipeline_button = gr.Button("开始完整处理", variant="primary")
            with gr.Row():
                pipeline_ranges = gr.JSON(label="时间抽取结果")
                pipeline_score = gr.Number(label="时间置信度", precision=4)
            pipeline_button.click(
                pipeline_callback,
                [
                    pipeline_text,
                    pipeline_effective,
                    pipeline_expiry,
                    pipeline_published,
                ],
                [pipeline_ranges, pipeline_score],
            )

    return demo


def main() -> None:
    """初始化依赖并启动本地 Gradio 服务。"""
    demo = build_demo(create_runtime())
    demo.queue().launch(server_name="127.0.0.1")


if __name__ == "__main__":
    main()
