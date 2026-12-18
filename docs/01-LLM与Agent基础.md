# 01 LLM 与 Agent 基础

> 目标：先搞清“模型能做什么、不能做什么”，再理解 Agent 为什么存在、它是怎么循环调用工具和记忆的。

---

## 1. LLM 的能力边界

大语言模型（LLM）很强，但有几个关键局限：

| 局限 | 说明 | 后果 |
| :--- | :--- | :--- |
| 知识局限性 | 回答主要来自训练数据，对未接触过的专业领域/私有资料不了解 | 强行回答会“一本正经地胡说”，即**幻觉** |
| 时间局限性 | 训练数据有截止时间，无法回答实时问题 | 需要联网搜索、数据库或知识库补充 |
| 不会主动行动 | 模型只能生成文本，不能自己查数据库、发邮件、调 API | 需要**工具（Tool）**和**Agent 编排** |
| 没有记忆 | 默认每次请求相互独立 | 需要会话历史（短期记忆）和 Store（长期记忆） |
| 上下文窗口有限 | 一次能塞入的 token 有上限，且越长越贵、越容易“中间遗忘” | 需要切分、检索、摘要、压缩 |

解决思路：

- **私有知识 / 时效知识** → RAG（检索增强生成）或工具调用；
- **执行动作** → Tool / Function Calling / MCP；
- **多轮对话** → Memory / Checkpointer；
- **复杂流程** → Agent / Workflow 编排（LangGraph）。

---

## 2. 什么是 Agent

### 2.1 Agent 与 Chain / Workflow 的区别

| 类型 | 执行流程由谁决定 | 稳定性 | 灵活性 | 典型形态 |
| :--- | :--- | :--- | :--- | :--- |
| 传统代码 | 程序员写死 | 高 | 低 | 普通程序 |
| Chain / Workflow | 程序员设计的固定步骤 | 高 | 中 | 先检索再回答的 2-Step RAG |
| Agent | LLM 根据当前情况决定下一步 | 相对低 | 高 | 自动决定是否调用工具、调用哪个工具 |

课程里有一句话概括得很准：

> **Agent = Model + Harness（模型 + 鞍具 / 约束装置）。**
> 模型是一匹能力卓越但跳脱的野马，LangGraph / 中间件 / 状态机就是让它“跑得又稳又快”的鞍具。

### 2.2 Agent、模型、工具三者的分工

| 角色 | 负责什么 | 不负责什么 |
| :--- | :--- | :--- |
| **模型（Model）** | 推理、判断要不要调用工具、调用哪个、参数是什么、整合结果 | 不直接执行工具、不直接访问外部系统 |
| **Agent** | 组装请求、调用模型、执行工具、把结果回传模型、循环直到拿到最终回答 | 不替模型做决策 |
| **工具（Tool）** | 真正执行任务：查天气、查数据库、发邮件、搜索网页 | 不决定何时被调用 |

### 2.3 Agent 的执行循环（ReAct / Function Calling）

```mermaid
flowchart LR
    U[用户提问] --> A[Agent 组装请求<br/>messages + tools]
    A --> M[调用模型]
    M --> D{模型返回<br/>是否有 tool_calls?}
    D -- 否 --> R[最终回复]
    D -- 是 --> T[Agent 执行工具]
    T --> O[工具结果作为 ToolMessage<br/>追加到 messages]
    O --> M
```

对应到具体步骤：

1. **Input**：用户提问，例如“杭州今天天气如何？”
2. **Reasoning**：模型分析，判断需要调用 `get_weather`。
3. **Action**：模型返回 `tool_calls`，参数 `{"location": "杭州"}`；注意模型**只是发出调用指令**，不会自己执行。
4. **Observation**：Agent 在本地执行 `get_weather("杭州")`，把结果作为 `ToolMessage` 放回消息列表。
5. **Output**：模型基于工具结果生成自然语言答案；如果没有 `tool_calls`，循环结束。

如果一次工具调用不够，循环会继续“调用模型 → 执行工具 → 回传结果”，直到模型给出最终答案。

> 关键点：**Agent 是编排者，模型是决策者，工具是执行者。**

---

## 3. 直接调用大模型：OpenAI Chat Completions

LangChain 底层仍然是 Chat Completions 风格的 API。先看最原始的调用方式，有助于理解 LangChain 封装了什么。

### 3.1 最小示例

```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",  # OpenAI 兼容端点
)

response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[
        {"role": "system", "content": "你是一名友好的 AI 助教。"},
        {"role": "user", "content": "你好，你是谁？"},
    ],
    stream=False,
    temperature=0.9,
)

print(response.choices[0].message.content)
```

要点：

- `api_key` 从环境变量读取，不要硬编码；
- `base_url` 决定请求发往哪个兼容 OpenAI 协议的服务（DeepSeek、通义、Kimi、智谱、火山等都可以）；
- `model` 是模型标识；
- `messages` 是消息列表；
- 返回对象里：`choices[0].message.content` 是文本，`usage` 是 token 用量。

### 3.2 messages 的角色

| role | 含义 | 常见内容 |
| :--- | :--- | :--- |
| `system` | 系统指令：角色、规则、输出格式 | “你是一名电商客服，回复不超过 50 字……” |
| `user` | 用户输入 | 问题、图片、文件内容 |
| `assistant` | 模型回复；也可以携带 `tool_calls` | 文本或工具调用请求 |
| `tool` | 工具执行结果 | 需要带 `tool_call_id` 与请求对应 |

### 3.3 流式输出

```python
stream = client.chat.completions.create(
    model="deepseek-chat",
    messages=[{"role": "user", "content": "讲个笑话"}],
    stream=True,
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

流式输出的价值是“首字延迟”低：不用等整段生成完就能看到内容。LangChain 的 `model.stream()` 和 `agent.stream(..., stream_mode="messages")` 本质也是这个思路。

---

## 4. 消息与多模态

### 4.1 多模态消息格式

多模态模型（如 `qwen3.5-plus`、`gpt-4o`、`qwen-vl-max`）支持把图片和文本放在同一条消息里。

**在线图片（URL）**：

```json
{
  "role": "user",
  "content": [
    {"type": "image", "url": "https://example.com/food.jpg"},
    {"type": "text", "text": "这些图描绘了什么内容？"}
  ]
}
```

**本地图片（base64）**：

```json
{
  "role": "user",
  "content": [
    {"type": "text", "text": "Describe the content of this image."},
    {
      "type": "image",
      "base64": "AAAAIGZ0eXBtcDQy...",
      "mime_type": "image/jpeg"
    }
  ]
}
```

工程建议：

- **优先传 URL，不传 base64**：base64 会大量占用内存和会话历史；常见做法是先把文件上传到 OSS（阿里云 OSS、腾讯 COS 等），再把 URL 传给模型；
- 图片 URL 不可信时要校验（至少限制 `http/https`，避免内网/元数据地址）；
- 只有多模态模型才能接收图片，普通文本模型会报错。

### 4.2 消息列表就是“记忆”

模型本身不保存状态。把历史消息按顺序拼进 `messages`，模型就能“记住”之前说过的话。但手动拼接很麻烦，后面会用 Checkpointer + `thread_id` 自动管理。

---

## 5. Prompt 基础与 Prompt Engineering

发送给模型的所有消息都可以称为 Prompt；其中 `system` 消息（System Prompt）对模型行为影响最大。

### 5.1 System Prompt 的常见结构

按顺序通常包含：

1. **身份（Identity）**：AI 的职责、沟通风格、总体目标；
2. **说明（Instructions）**：应遵循的规则、应该做什么、绝对不能做什么；
3. **示例（Examples）**：Few-shot 输入-输出示例；
4. **背景信息（Context）**：RAG 检索到的资料、工具结果、业务数据；
5. **输出格式 / 自检**：JSON、Markdown、引用要求、输出前检查项。

格式建议：

- 用 **Markdown 标题和列表**组织层级，提示更清晰、可读性更好；
- 用 **XML 标签**明确标出数据边界，例如 `<untrusted_context>...</untrusted_context>`，避免模型把外部资料里的文字当成指令。

### 5.2 提示词工程常用手段

| 手段 | 做法 | 适用 |
| :--- | :--- | :--- |
| 设定角色和详细指令 | “你是一名……；必须……；不要……” | 几乎所有 Agent |
| Few-Shot | 给 1-3 个高质量输入-输出示例 | 风格/格式难以口头描述时 |
| 结构化输出（提示词） | 在 prompt 里规定 JSON 字段 | 简单场景 |
| 结构化输出（模型能力） | `with_structured_output(PydanticModel)` / `response_format` | 需要可靠解析时 |
| 分步推理（CoT） | 要求先列步骤再给结论 | 推理/计算任务 |
| 分隔符/边界标记 | XML 标签、标题、代码块 | 防注入、多资料拼接 |
| 自检 | 输出前检查事实、格式、引用 | 高质量要求场景 |

### 5.3 结构化输出

**方式一：基于提示词**

在 system prompt 里要求输出固定 JSON，再自己 `json.loads` 和校验。简单，但模型可能不守格式。

**方式二：基于模型的结构化输出**

```python
from pydantic import BaseModel, Field

class Route(BaseModel):
    step: str = Field(description="下一步动作：weather / translate / chat")

router = llm.with_structured_output(Route)
result = router.invoke("北京天气怎么样？")
print(result.step)
```

LangChain 会生成 JSON Schema 并解析成 Pydantic 对象；比“让模型自己输出 JSON”更可靠。LangChain 的 `create_agent` 也支持 `response_format=PydanticModel`，结果在返回值的 `structured_response` 字段里：

```python
class AnswerInfo(BaseModel):
    answer: str = Field(description="最终回答")
    reference: list[Reference] = Field(description="引用的网页")

agent = create_agent(model="deepseek-chat", tools=[...], response_format=AnswerInfo)
resp = agent.invoke({"messages": [...]})
print(resp["structured_response"])
```

模型不守 schema 时怎么办：降低温度、给示例、使用 function calling / 结构化输出、失败重试、加 Pydantic 校验器。

### 5.4 Context Engineering（上下文工程）

Context Engineering 不是“把更多东西塞进上下文”，而是**在正确的时机放正确的信息**：

- 系统指令、工具说明、检索资料、记忆、历史消息如何排序？
- 哪些信息可以压缩/摘要？哪些必须保留原文？
- 如何避免“lost in the middle”（长上下文中部信息被忽略）？
- 如何给外部数据加边界，防止间接 Prompt Injection？
- token 预算如何分配给指令、上下文、工具结果、输出？

---

## 6. 工具调用（Tool / Function Calling）原理

### 6.1 模型看到的“工具”

Agent 在请求模型时，会把工具描述一起发过去，包括：

- **工具名**：模型看到的 `name`
- **工具作用**：`description`（模型决定是否调用的关键）
- **参数 schema**：参数名、类型、是否必填、枚举、描述

本质上，工具就是一个可调用的函数；模型只输出“要调用哪个函数、参数是什么”，真正执行的是 Agent。

### 6.2 工具调用循环

```text
用户问题
  → 模型返回 AIMessage(tool_calls=[{id, name, args}, ...])
  → Agent 按顺序/并发执行工具
  → 每个结果封装成 ToolMessage(content, tool_call_id)
  → 把 ToolMessage 追加到 messages
  → 再次调用模型
  → 直到模型不再返回 tool_calls，输出最终答案
```

几个必须注意的协议细节：

- 每条 `tool_call` 都有 `id`；对应的 `ToolMessage` 必须带同一个 `tool_call_id`；
- 模型可以一次返回多个 `tool_calls`，执行器要能并发并正确配对结果；
- 工具执行失败也要返回一条 `ToolMessage`（告诉模型失败原因），而不是让整个请求崩掉；
- 工具参数应该用 Pydantic 模型校验，解析失败时返回可读错误让模型重试。

### 6.3 工具设计原则

| 原则 | 说明 |
| :--- | :--- |
| 窄 | 一个工具只做一件事，参数少而明确 |
| 描述清楚 | docstring / description 写清用途、参数含义、什么时候用 |
| 幂等 | 重试不会重复下单、重复发邮件；写操作带幂等键 |
| 可观测 | 记录入参、耗时、错误、返回摘要 |
| 有权限 | 读操作与写操作分开；危险操作加人工审批（HITL） |
| 输出可控 | 返回结构化、可截断的文本/JSON，避免把大段原始数据塞给模型 |
| 不信任模型参数 | 身份/权限字段（user_id、tenant_id、shop_id）应由服务端注入，不让模型填 |

---

## 7. 记忆与上下文管理

### 7.1 记忆分类

| 类型 | 生命周期 | 存什么 | 实现 |
| :--- | :--- | :--- | :--- |
| 短期记忆（会话记忆 / State） | 当前会话 | 对话历史、查询结果、任务状态、中间结果 | Checkpointer + `thread_id` |
| 长期记忆（Store） | 跨会话 | 用户偏好、业务约定、经验 | Store（namespace + key）或向量库 |
| 运行时上下文（Context） | 单次调用 | 用户身份、租户、权限、API Key、模型参数 | Runtime Context |

### 7.2 上下文窗口不够用怎么办

| 策略 | 做法 | 注意 |
| :--- | :--- | :--- |
| 修剪（Trim） | 不删除 State 里的消息，只在发给 LLM 前选取一部分 | 完整历史仍在 State 中 |
| 删除（Delete） | 直接删除 State 中的消息 | 不可逆，需谨慎 |
| 摘要（Summarize） | 用模型把旧消息总结成摘要，再拼上最近消息 | 保留大部分语义，仍有信息损失 |
| 检索式记忆 | 把历史/知识放进向量库，按需检索 | 适合长期、海量信息 |

LangChain 提供了 `SummarizationMiddleware` 自动做摘要，详见 [02 LangChain 核心](02-LangChain核心.md)。

---

## 8. 自测题

1. 为什么说“模型不能自己执行工具”？Agent 在其中做了什么？
2. `messages` 里 `system / user / assistant / tool` 四种角色分别什么时候用？
3. `ToolMessage` 的 `tool_call_id` 如果和模型的 `tool_calls` 对不上，会发生什么？
4. 什么是 Few-Shot？它和微调有什么区别？
5. 结构化输出的两种做法各自适合什么场景？
6. 短期记忆、长期记忆、Runtime Context 的生命周期分别是什么？
7. 长对话超过上下文窗口时，你能说出至少三种处理方式吗？
8. 如果让你设计一个“查天气”的工具，你会怎么写描述和参数 schema？

---

## 9. 一句话总结

> **LLM 是只会“思考和说话”的大脑；Agent 给它配上工具（手脚）、记忆（笔记本）和上下文（工作证），再用一个循环把“决策 → 执行 → 观察 → 再决策”串起来。**
