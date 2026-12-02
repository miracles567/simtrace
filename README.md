# SimTrace

SimTrace 用于给 MuJoCo 实验做回归排障。输入一个问题和两次运行的 ID，它会对比成功率、碰撞失败、超时、推理延迟和前向调用次数，再从排障手册中找出相关片段，生成一份可追溯的 Markdown 报告。

仓库内置 5 份合成运行快照和 6 条中英双语索引的排障笔记。演示无需 GPU、MuJoCo 安装或 API Key。

## 快速开始

需要 Python 3.11 或以上。进入仓库目录后运行。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m simtrace runs
.\.venv\Scripts\python.exe -m simtrace ask "为什么这次成功率突然掉了？" --run collision
.\.venv\Scripts\python.exe -m simtrace ask "同一任务为什么要花更久？" --run slow --output report.md
.\.venv\Scripts\python.exe -m simtrace eval
```

macOS 和 Linux 上用 `./.venv/bin/python` 替代虚拟环境的 Python 路径。默认基线为 `baseline`，可用 `--baseline ID` 指定。加上 `--question-only` 可以查看仅使用问题检索时的报告。

## 工作流

```mermaid
flowchart LR
    Q[问题和运行 ID] --> R[检索 Agent]
    Q --> T[遥测 Agent]
    R -->|MCP search_manual| M[TF-IDF 排障手册]
    T -->|MCP compare_runs| S[运行快照]
    M --> J[根据遥测补充检索]
    S --> J
    J -->|存在异常信号| M2[再次调用 search_manual]
    J -->|无异常信号| D[诊断 Agent]
    M2 --> D
    D --> O[校验引用并生成 Markdown]
```

1. LangGraph 并行运行检索和遥测节点。MCP Python SDK 通过 stdio 启动独立进程，并暴露 `search_manual` 和 `compare_runs` 两个只读工具。
2. 遥测节点比较任务、种子和回合数一致的快照，标记碰撞或超时的增加，以及至少 20% 的推理延迟上升。检索使用字符级 TF-IDF 和余弦相似度，结果按分数排序。
3. 有异常信号时，工作流按指标追加查询，对两轮结果去重并保留前三条。诊断节点按检索片段生成排查建议。每条建议都带运行证据 `[RUN]` 和手册片段 ID，例如 `[M01]`。

### 启用模型 Agent

默认工作流用规则提取异常并整理手册建议。传入 `--llm` 后，检索 Agent 用模型改写查询，诊断 Agent 用模型整理假设与下一步验证。两者使用同一个可配置的 Chat Completions 兼容端点。

```powershell
$env:SIMTRACE_BASE_URL = "http://localhost:11434/v1"
$env:SIMTRACE_MODEL = "<端点已安装的模型名>"
# 端点需要鉴权时，在当前环境设置 SIMTRACE_API_KEY。
.\.venv\Scripts\python.exe -m simtrace ask "为什么前向调用增加了？" --run slow --llm
```

启用后，问题、运行快照和检索片段会发送给所配置的模型服务。模型请求失败、输出格式无效或引用 ID 无法解析时，对应节点回退到离线模式。引用校验检查 ID 是否来自本轮证据，人工仍需核对建议与引用内容是否相符。

### 连接其他 MCP 客户端

在支持 stdio 的 MCP 客户端中，将命令设为该项目虚拟环境的 Python 绝对路径，参数设为 `["-m", "simtrace.mcp_server"]`。客户端可以独立发现、调用这两个工具。

## 检索评测

`python -m simtrace eval` 用 12 个带手册标签的合成问题，比较仅按问题检索与加入遥测提示后的 Hit@1、Hit@3 和 MRR@3。脚本也会检查排查建议引用的 ID 是否存在。样例与标签用于演示机制，结果仅反映这套合成样例上的表现。

| 方式 | Hit@1 | Hit@3 | MRR@3 |
| --- | ---: | ---: | ---: |
| 仅检索原问题 | 7/12 | 10/12 | 0.694 |
| 加入遥测提示 | 12/12 | 12/12 | 1.000 |

## 复用的开源项目

- [LangGraph](https://github.com/langchain-ai/langgraph)（MIT）。复用状态图和并行节点编排，参考其[并行工作流示例](https://docs.langchain.com/oss/python/langgraph/workflows-agents#parallelization)。
- [MCP Python SDK 1.x](https://github.com/modelcontextprotocol/python-sdk/tree/v1.x)（MIT）。复用 FastMCP、ClientSession 和 stdio 客户端。
- [scikit-learn](https://github.com/scikit-learn/scikit-learn)（BSD-3-Clause）。复用 `TfidfVectorizer` 构建小型双语索引。

SimTrace 项目代码和合成样例采用 MIT 许可，依赖保留各自许可。
