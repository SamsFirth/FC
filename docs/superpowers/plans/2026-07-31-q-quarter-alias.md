# Q1～Q4 季度缩写兼容实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 在不修改规则配置的前提下，让明确时间候选中的 `Q1`～`Q4` 被 JioNLP 正确解析为对应季度。

**架构：** 在 `parse_explicit_expression` 调用 JioNLP 前增加一个无状态标准化函数。该函数只转换独立季度缩写；年份、方向、业务规则和最终日期计算仍沿用现有链路。

**技术栈：** Python 3.11、`re`、JioNLP、`unittest`

---

## 文件结构

- 修改：`semantic_time_extractor.py`，增加季度缩写标准化并接入明确时间解析。
- 测试：`/tmp/semantic_time_extractor_tests/test_semantic_time_extractor.py`，补充临时回归测试，不改变项目运行文件数量。

### 任务 1：建立失败回归测试

**文件：**
- 测试：`/tmp/semantic_time_extractor_tests/test_semantic_time_extractor.py`

- [ ] **步骤 1：编写季度缩写测试**

在 `BusinessTransformTests` 后增加：

```python
class QuarterAliasTests(unittest.TestCase):
    def setUp(self):
        self.module = load_module()

    def test_normalizes_q1_to_q4_before_jionlp(self):
        cases = {
            "今年Q1": ("2026-01-01 00:00:00", "2026-03-31 23:59:59"),
            "今年q2": ("2026-04-01 00:00:00", "2026-06-30 23:59:59"),
            "今年Q3": ("2026-07-01 00:00:00", "2026-09-30 23:59:59"),
            "今年Q4": ("2026-10-01 00:00:00", "2026-12-31 23:59:59"),
            "2025Q2": ("2025-04-01 00:00:00", "2025-06-30 23:59:59"),
        }
        with redirect_stdout(io.StringIO()):
            import jionlp as jio
        base = self.module.datetime(2026, 7, 31, 12).timestamp()
        for expression, expected in cases.items():
            with self.subTest(expression=expression):
                self.assertEqual(
                    self.module.parse_explicit_expression(
                        expression, base, jio.parse_time, 3
                    ),
                    expected,
                )

    def test_keeps_existing_quarter_forms_unchanged(self):
        self.assertEqual(
            self.module.normalize_quarter_aliases("今年Q1季度"),
            "今年Q1季度",
        )
        self.assertEqual(
            self.module.normalize_quarter_aliases("今年第一季度"),
            "今年第一季度",
        )
        self.assertEqual(
            self.module.normalize_quarter_aliases("产品FAQ1"),
            "产品FAQ1",
        )
```

- [ ] **步骤 2：运行测试并确认红灯**

运行：

```bash
/home/Users/caixinyuan/anaconda3/envs/shixi/bin/python \
  /tmp/semantic_time_extractor_tests/test_semantic_time_extractor.py -q
```

预期：测试失败；「今年 Q1」仍得到全年，且
`normalize_quarter_aliases` 尚不存在。

### 任务 2：实现最小季度标准化

**文件：**
- 修改：`semantic_time_extractor.py:1124`

- [ ] **步骤 1：增加无状态标准化函数**

在 `parse_explicit_expression` 前增加：

```python
QUARTER_ALIAS_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:(\d{4})\s*年?\s*)?"
    r"Q([1-4])(?![A-Za-z0-9]|\s*季度)",
    re.IGNORECASE,
)


def normalize_quarter_aliases(expression: str) -> str:
    def replacement(match: re.Match[str]) -> str:
        year = f"{match.group(1)}年" if match.group(1) else ""
        return f"{year}第{match.group(2)}季度"

    return QUARTER_ALIAS_PATTERN.sub(replacement, expression)
```

- [ ] **步骤 2：接入明确时间解析入口**

把 JioNLP 的输入改为标准化结果：

```python
normalized = normalize_quarter_aliases(expression)
result = parser(normalized, time_base=base_timestamp)
```

- [ ] **步骤 3：运行完整单元测试并确认绿灯**

运行：

```bash
/home/Users/caixinyuan/anaconda3/envs/shixi/bin/python \
  /tmp/semantic_time_extractor_tests/test_semantic_time_extractor.py -q
```

预期：新增测试与原有 110 项测试全部通过。

### 任务 3：验证真实链路并提交

**文件：**
- 修改：`semantic_time_extractor.py`

- [ ] **步骤 1：运行静态检查**

```bash
/home/Users/caixinyuan/anaconda3/envs/shixi/bin/python \
  -m py_compile semantic_time_extractor.py
git diff --check
```

预期：两个命令退出码均为 `0`。

- [ ] **步骤 2：运行真实 Qwen 联调**

固定基准时间为 `2026-07-31 12:00:00`，测试「今年 Q1」、
「今年 q2」、「2025Q3」和「今年 Q1 季度」。

预期：分别输出 2026 年第一季度、2026 年第二季度、
2025 年第三季度和 2026 年第一季度。

- [ ] **步骤 3：只提交本次实现文件**

```bash
git add semantic_time_extractor.py
git commit -m "fix(时间抽取): 支持 Q1 至 Q4 季度缩写"
```

预期：提交不包含 `time_extractor.py`、`功能说明.txt`、
`time_rules.yaml` 或其他未确认文件。
