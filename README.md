# FC

基于本地 Qwen3-8B、vLLM、JioNLP 和可配置业务政策的中文时间范围提取程序。

运行文件：

- `semantic_time_extractor.py`：语义识别、证据校验、日期计算和交互输入。
- `semantic_time_rules.yaml`：核心时间政策、业务政策、方向提示和典型案例。
- `confidence_calculator.py`：根据抽取时间和文件业务日期计算单个时间置信度。
- `gradio_app.py`：统一演示时间抽取、置信度计算和一键完整处理。
- `start_vllm.sh`：启动本地 Qwen vLLM 服务。

## 快速开始

模型服务、命令行程序和 Gradio 统一使用 Conda 环境 `shixi`。如需补装界面
依赖，使用下列兼容版本：

```bash
source /home/Users/caixinyuan/anaconda3/etc/profile.d/conda.sh
conda activate shixi
python -m pip install openai jionlp PyYAML \
  'gradio==5.49.1' 'huggingface-hub==0.36.2' \
  'prometheus-fastapi-instrumentator==7.1.0'
```

在第一个终端启动本地模型服务：

```bash
bash start_vllm.sh
```

在第二个终端启动时间提取程序：

```bash
source /home/Users/caixinyuan/anaconda3/etc/profile.d/conda.sh
conda activate shixi
python semantic_time_extractor.py
```

也可以在第二个终端启动统一演示界面：

```bash
source /home/Users/caixinyuan/anaconda3/etc/profile.d/conda.sh
conda activate shixi
python gradio_app.py
```

打开终端显示的本地地址。界面包含“时间抽取”“置信度计算”和“一键完整处理”
三个标签页；前两个功能可以独立演示，第三个标签页会自动把时间抽取结果转换后交给
置信度程序。

修改 `semantic_time_rules.yaml` 后，只需重启提取程序，无需重启 vLLM。也可以临时指定其他配置：

```bash
SEMANTIC_TIME_RULES_CONFIG=/absolute/path/rules.yaml \
  python semantic_time_extractor.py
```

常用环境变量：

- `QWEN_BASE_URL`：OpenAI兼容接口，默认 `http://127.0.0.1:8000/v1`
- `QWEN_MODEL`：服务模型名，默认 `qwen-local`
- `QWEN_TIMEOUT`：单次请求超时，默认30秒

## 处理原则

- Qwen负责识别时间表达、方向和业务语义，不直接计算最终日期。
- 原文明确时间由JioNLP验证，配置政策由Python确定性执行。
- 无原文证据、无配置依据的事件时间不会由模型猜测。
- 支持过去、未来、多个时间段及总结、预算、计划类业务转换。
- 最终只输出 `"最新"`、一个或多个时间段，或者空数组 `[]`。

例如，文本只要包含“最新”就优先原样输出 `"最新"`；“现在的制度”“现行规则”
等当前有效内容查询经语义识别后也输出 `"最新"`；“这两天”采用原文明示的两天，
而“这几天”采用配置中的七天。

配置文件开头提供了新增、修改和删除规则的详细说明。

## 时间置信度

置信度程序独立运行，不依赖 Qwen、vLLM 或 JioNLP：

```bash
python confidence_calculator.py
```

普通日期统一使用 8 位 `YYYYMMDD`。程序接收一个或多个抽取时间段、生效日期、
失效日期和发布日期，并只输出一个 `0～1` 的置信度数值。独立时间段 `["最新"]`
会按 Python 获取的今天计算；命令行在开始日期处输入“最新”后会跳过结束日期。

- 有完整有效期时，按“重合天数 ÷ 查询日期集合与有效期中较短一方的天数”评分；
  一个时间范围完整覆盖另一个时得 `1`。
- 没有有效期时，按发布日期位置或 365 天半衰期进行衰减。
- 多个时间段先合并重复、重合或相邻区间；只有发布时间时，再按区间天数加权平均。
- 抽取为空时，已失效文件得 `0`；未失效文件按发布时间新旧评分。
