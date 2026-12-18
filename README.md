# Agent 基础知识学习笔记

> 一份把 **LLM 基础 → LangChain → RAG → LangGraph → MCP / Multi-Agent → 实战项目** 串起来的 GitHub 风格学习笔记。

这份笔记合并整理自两份课程资料：

| 来源 | 内容 | 特点 |
| :--- | :--- | :--- |
| `D:\Agent Learning` | `LangChain入门`（含 `app/` AI 私厨完整代码）、`Agent进阶`、`LangGragh`（原文拼写）、`RAG`、`Agent应用开发_面试知识点与GitHub项目指南.md`、`chip-verification-copilot` | Markdown 讲解详细，含面试指南和完整项目 |
| `C:\Users\rmj15991359402\Desktop\Learning\Agent学习\LangChain` | `jupyter/notebooks/第1-5章`、`app/`（私厨 FastAPI 网关骨架）、`marry-ai`（Agent Chat UI）、`私厨-前端源码` | 章节目录清晰，代码更完整 |

重复的课程内容做了合并，代码示例统一整理为可复制的最小片段；原 Notebook 中的真实 API Key 已全部替换为环境变量占位符。

---

## 这份笔记适合谁

- 已经会一点 Python，想系统学习 **LLM 应用 / Agent 开发** 的同学；
- 正在学 LangChain、LangGraph、RAG，希望把零散 API 串成知识体系的人；
- 准备面试 LLM 应用开发 / Agent 工程 / RAG 工程岗位，需要“概念 + 代码 + 项目讲法”的人；
- 想把这份笔记作为自己的 GitHub 仓库，边学边补充的人。

> 说明：这是一份**应用开发**笔记，不深入模型训练、Transformer 推导和框架源码实现。

---

## 知识地图

```mermaid
flowchart LR
    A["01 LLM 与 Agent 基础<br/>OpenAI API · Messages · Prompt · Tool Calling"] --> B["02 LangChain 核心<br/>Model · Tool · Memory · create_agent"]
    B --> C["03 LangChain 进阶<br/>Runtime · Middleware · MCP · Multi-Agent"]
    B --> D["04 RAG 与 Milvus<br/>加载 · 切分 · Embedding · 检索 · 重排"]
    B --> E["05 LangGraph<br/>State · Node · Edge · Checkpointer · Send"]
    D --> F["Milvus<br/>稠密 / 稀疏 / 混合 / Cross-Encoder"]
    E --> G["六种编排模式<br/>Chain · Routing · Parallel · Orchestrator-Worker · Evaluator-Optimizer · Subgraph"]
    C --> H["06 实战项目<br/>AI 私厨 · 芯片验证 Copilot"]
    F --> H
    G --> H
    H --> I["07 面试速查与自测"]
```

一句话主线：

> **LangChain 负责“组件与统一 API”，LangGraph 负责“状态与控制流”，RAG 负责“外部知识”，MCP 负责“工具接入协议”，Multi-Agent 负责“任务拆分”。**

---

## 章节目录

| 章节 | 你会学到 | 主要来源 |
| :--- | :--- | :--- |
| [01 LLM 与 Agent 基础](docs/01-LLM与Agent基础.md) | LLM 的能力边界、Agent 与 Workflow 的区别、ReAct / function calling 循环、OpenAI Chat Completions、消息与多模态、Prompt 与结构化输出、工具设计原则 | `调用open ai.ipynb`、`LangChain入门/14`、`第1章 1.1_OpenAI`、`第2章 2.3-2.4` |
| [02 LangChain 核心](docs/02-LangChain核心.md) | `init_chat_model`、`invoke/stream`、消息类型、Prompt、`@tool`、`create_agent`、工具调用循环、Checkpointer、`SummarizationMiddleware` | `LangChain入门/15-23`、`第2章 2.1-2.6` |
| [03 LangChain 进阶](docs/03-LangChain进阶.md) | Runtime 的 Context / State / Store、Middleware 钩子与内置中间件、自定义中间件、MCP 协议与 FastMCP、Multi-Agent 模式（Subagents 案例） | `Agent进阶/第1-4节`、`第3章 2.1-2.4` |
| [04 RAG 与 Milvus](docs/04-RAG与Milvus.md) | RAG 完整流程、PyPDF / MinerU、切分策略、Embeddings、VectorStore、2-Step RAG 与 Agentic RAG、Milvus 稠密/稀疏/混合检索、加权融合 / RRF / Cross-Encoder 重排 | `RAG/第1-2节`、`第4章 01-09` |
| [05 LangGraph](docs/05-LangGraph.md) | State / Node / Edge、Reducer、Command、Checkpointer、手写工具调用图、`ToolNode`、`create_agent` 底层、Interrupt / HITL、六种 Workflow、Send API、子图嵌套 | `LangGragh/`、`第5章 01-13` |
| [06 实战项目](docs/06-实战项目.md) | AI 私厨（多模态 + Tavily + SqliteSaver + FastAPI + OSS）、Agent Chat UI、芯片验证 Copilot（RAG + LangGraph HITL + Send + MCP + Skill） | `LangChain入门/25-27` 与 `LangChain入门/app`、`marry-ai`、`chip-verification-copilot` |
| [07 面试速查与自测](docs/07-面试速查与自测.md) | 岗位要求对照、LangChain / LangGraph / RAG / MCP 高频问答、系统设计模板、项目 STAR 讲法、四周学习计划 | `Agent应用开发_面试知识点与GitHub项目指南.md` |
| [08 API 速查](docs/08-API速查.md) | 常用 API 一页纸：模型、工具、Agent、Checkpointer、Runtime、Middleware、MCP、RAG、LangGraph | 全篇提炼 |

---

## 建议学习路线

### 阶段 1：打基础（约 1 周）

1. 读 [01 LLM 与 Agent 基础](docs/01-LLM与Agent基础.md)，理解“模型只负责决策，Agent 负责编排和执行工具”。
2. 跑通一次 `OpenAI().chat.completions.create(...)`，再用 `init_chat_model` 调一次模型。
3. 读 [02 LangChain 核心](docs/02-LangChain核心.md)，手写一个 `@tool` + `create_agent` 的天气助手。

**检查点**：能解释为什么模型不能自己执行工具；能说出 `ToolMessage.tool_call_id` 的作用；能说清 `thread_id` 与 Checkpointer 的关系。

### 阶段 2：LangChain 进阶（约 1 周）

1. 读 [03 LangChain 进阶](docs/03-LangChain进阶.md)，重点区分 Context / State / Store。
2. 写三个小练习：
   - 用 `ToolRuntime` 从 Context 读取 `user_id` / `tenant_id`；
   - 用 `HumanInTheLoopMiddleware` 给 `send_email` 加人工审批；
   - 用 `FastMCP` 写一个 `add / multiply` 的 MCP Server，再用 `MultiServerMCPClient` 接进 Agent。

### 阶段 3：RAG 与 LangGraph（约 1-2 周）

1. 读 [04 RAG 与 Milvus](docs/04-RAG与Milvus.md)，先做 `InMemoryVectorStore` 版本的 2-Step RAG，再做 Agentic RAG。
2. 读 [05 LangGraph](docs/05-LangGraph.md)，手写不带 `create_agent` 的工具调用图；然后换成 `ToolNode` + `tools_condition`。
3. 做两个编排练习：`Send` 动态并行（Orchestrator-Worker）和 `interrupt` 人工审批。

**检查点**：能说清 `add_messages` 和 `operator.add` 的区别；能说清 `interrupt` 为什么必须配合 checkpointer；能解释稠密检索、稀疏检索、混合检索和重排各自适合什么。

### 阶段 4：项目与面试（约 1-2 周）

1. 读 [06 实战项目](docs/06-实战项目.md)，选择 AI 私厨或芯片验证 Copilot 复现一个。
2. 用 [07 面试速查与自测](docs/07-面试速查与自测.md) 自测，准备 2 分钟和 8 分钟两个版本的项目介绍。
3. 把项目部署成 HTTP 服务（FastAPI），补上评测脚本和 README。

---

## 环境与约定

### 依赖安装

课程里同时出现了 `uv add` 和 `rmj-pip install` 两种写法：

- 常规项目推荐 `uv add langchain langchain-deepseek python-dotenv`；
- 本机已有 `rmj` 环境时，也可以直接用 `rmj-pip install ...`。

按章节需要安装：

```bash
# LangChain 基础
pip install langchain langchain-deepseek langchain-openai python-dotenv

# LangGraph / Memory
pip install langgraph langgraph-checkpoint-sqlite

# MCP
pip install langchain-mcp-adapters fastmcp

# RAG
pip install langchain-community langchain-text-splitters langchain-ollama langchain-milvus pypdf mineru-open-sdk langchain-mineru

# 项目
pip install fastapi uvicorn python-multipart langchain-tavily
```

> 具体包名以对应章节为准；`langchain-community` 已不被官方重点维护，新项目优先使用官方独立包。

### API Key 管理

统一使用 `.env` + `python-dotenv`，不要把 Key 写进 Notebook 或代码：

```bash
DEEPSEEK_API_KEY=sk-xxxx
DASHSCOPE_API_KEY=sk-xxxx
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
TAVILY_API_KEY=tvly-xxxx
MINERU_TOKEN=xxxx
LANGSMITH_API_KEY=lsv2_xxxx
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=agent-notes
```

```python
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    raise RuntimeError("DEEPSEEK_API_KEY 未配置，请检查 .env")
```

### 约定

- 示例默认模型是 `deepseek-chat` / `deepseek-flash`；多模态示例用 `qwen3.5-plus`（走 OpenAI-compatible 端点）。换成自己的模型时，只需改 `model`、`base_url`、`api_key`。
- 代码中的 `...` 表示省略的实现，复制后需要补全。
- 所有 `uv add` 命令都可以按自己的环境替换成 `pip install` / `rmj-pip install`。

---

## ⚠️ 安全提醒

原始课程 Notebook 中出现过**明文 API Key**（DeepSeek、DashScope、Tavily、LangSmith、MinerU 等）。本笔记没有收录任何真实 Key，但如果你在自己的电脑上保留着这些 Notebook：

1. 尽快到对应平台**撤销并重新生成**这些 Key；
2. 检查 `.env` 是否被 `.gitignore` 排除；
3. 提交 GitHub 前搜索一遍仓库，确认没有 `sk-`、`tvly-`、`lsv2_` 等前缀的密钥；
4. 任何示例 Notebook 都不要把 Key 直接写在代码单元格里。

---

## 发布到 GitHub（可选）

如果你想把它作为自己的一个 GitHub 仓库：

- 建议仓库名：`agent-learning-notes` 或 `agent-basics-notes`
- 建议描述：`LangChain / RAG / LangGraph / MCP 学习笔记，含可运行示例与面试速查`
- 建议 topics：`langchain` `langgraph` `rag` `mcp` `ai-agent` `llm` `milvus` `learning-notes`

本地已装 Git 时：

```bash
cd "D:\Agent Learning\Agent基础知识学习笔记"
git init
git add .
git commit -m "docs: add agent basics study notes"
git branch -M main
git remote add origin https://github.com/<your-name>/agent-learning-notes.git
git push -u origin main
```

> 如果本机没有 Git，也可以在 GitHub 网页上新建仓库，然后通过 “Add file → Upload files” 上传这个目录。
> 推送前请确认目录里没有 `.env`、数据库文件或任何真实密钥。

---

## 参考链接

- LangChain 文档：<https://docs.langchain.com/>
- LangGraph 文档：<https://langchain-ai.github.io/langgraph/>
- MCP 官方文档：<https://modelcontextprotocol.io/>
- MCP Python SDK：<https://github.com/modelcontextprotocol/python-sdk>
- Milvus 文档：<https://milvus.io/docs>
- LangSmith：<https://docs.langchain.com/langsmith>
- 课程原始资料：`D:\Agent Learning`、`Desktop\Learning\Agent学习\LangChain`

> 这份笔记是学习整理，代码示例以对应版本的 LangChain / LangGraph 实际 API 为准；框架迭代较快，遇到行为差异时以官方文档和实际运行为准。
