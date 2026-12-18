# 02 LangChain 核心

> 目标：掌握 LangChain 的统一抽象——模型、消息、Prompt、工具、Agent、记忆；能写出一个带工具、带记忆、带结构化输出的 Agent。

---

## 1. LangChain 的定位

LangChain 是 **集成层 + 抽象层**：

- 把不同模型、Embedding、向量库、工具、检索器统一成一致的接口；
- 让你用同一套写法切换 DeepSeek / OpenAI / 通义 / Kimi 等供应商；
- 负责“组件”，复杂控制流交给 LangGraph（`create_agent` 底层就是 LangGraph）。

```text
Prompt → ChatModel → OutputParser
            ↑
     Tools / Retriever / Memory
            ↓
         Agent（决定调用哪个工具、下一步做什么）
```

安装（按需）：

```bash
uv add langchain
uv add langchain-deepseek   # 集成 DeepSeek
uv add langchain-openai     # 集成 OpenAI / OpenAI-compatible
uv add langchain-anthropic  # 集成 Anthropic
```

---

## 2. 初始化模型

LangChain 提供两种常见方式：

1. `init_chat_model`：由 LangChain 根据模型名 / provider 自动创建；
2. 直接使用对应供应商的 Model 类（如 `ChatDeepSeek`、`ChatOpenAI`、`ChatTongyi`）。

### 2.1 `init_chat_model`

```python
from langchain.chat_models import init_chat_model

# 1) 官方支持的模型：根据模型名自动推断 provider 和 base_url
model = init_chat_model(model="deepseek-chat")

# 2) OpenAI 兼容的自定义供应商（例如阿里云百炼的 qwen-max）
import os
model = init_chat_model(
    model="qwen-max",
    model_provider="openai",
    base_url=os.getenv("DASHSCOPE_BASE_URL"),
    api_key=os.getenv("DASHSCOPE_API_KEY"),
)
```

> 阿里云百炼、Kimi、智谱、火山等都有 OpenAI-compatible 端点，可以用 `model_provider="openai"` + `base_url` 接入；也可以用 `langchain-community` 的 `ChatTongyi` 等专用类。

### 2.2 常用模型参数

| 参数 | 作用 |
| :--- | :--- |
| `temperature` | 随机性：越低越确定，越高越发散；结构化任务通常 0~0.3 |
| `max_tokens` | 最大输出长度 |
| `top_p` | 采样范围，越小越保守 |
| `timeout` | 超时时间 |
| `max_retries` | 最大重试次数 |
| `extra_body` | 供应商特有参数，例如 `{"thinking": {"type": "disabled"}}` |

### 2.3 访问模型：invoke / stream / batch

```python
# 阻塞式调用：等全部生成完
response = model.invoke("你是谁？")
print(response.content)
print(response.text)          # 文本内容
print(response.usage_metadata) # token 用量等

# 传入消息列表
response = model.invoke([
    {"role": "system", "content": "你扮演火箭队的武藏，用她的口吻回答。"},
    {"role": "user", "content": "你是谁？"},
])
print(response.content)

# 流式调用：逐块返回
for chunk in model.stream("讲个笑话"):
    print(chunk.content, end="", flush=True)

# 批量 / 异步（面试常考）
# model.batch([...])
# await model.ainvoke(...)
# async for chunk in model.astream(...)
```

| 方式 | 特点 |
| :--- | :--- |
| `invoke` | 一次性返回，简单，等待时间长 |
| `stream` | 逐块返回，首字延迟低，适合聊天界面 |
| `batch` | 批量并发，适合离线处理 |
| `ainvoke` / `astream` | 异步版本，适合 FastAPI 等异步服务 |

---

## 3. 消息（Messages）

LangChain 把不同角色的消息封装成了 `BaseMessage` 的子类：

| LangChain 类 | role | 作用 |
| :--- | :--- | :--- |
| `SystemMessage` | `system` | 角色、规则、输出约束 |
| `HumanMessage` | `user` | 用户输入 |
| `AIMessage` | `assistant` | 模型回复；可包含 `tool_calls`、`usage_metadata`、`response_metadata` |
| `ToolMessage` | `tool` | 工具执行结果，靠 `tool_call_id` 与请求对应 |

```python
from langchain.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage

messages = [
    SystemMessage(content="你是一个简洁的助手。"),
    HumanMessage(content="你好"),
    AIMessage(content="你好，有什么可以帮你？"),
    HumanMessage(content="介绍一下 LangChain"),
]
response = model.invoke(messages)
print(response.content)

# 便捷打印整段消息
for m in response["messages"]:
    m.pretty_print()
```

### 3.1 多模态消息

```python
from langchain.messages import HumanMessage

message = HumanMessage(content=[
    {"type": "text", "text": "帮我看看能做什么菜。"},
    {"type": "image", "url": "https://example.com/fridge.jpg"},
])

# 本地图片：先转 base64，再传 {"type": "image", "base64": "...", "mime_type": "image/jpeg"}
```

> 只有多模态模型支持图片；`qwen3.5-plus`、`gpt-4o`、`qwen-vl-max` 等都可以。工程上更推荐传 URL。

---

## 4. Prompt 与结构化输出

### 4.1 在 Agent 里设置 System Prompt

```python
from langchain.agents import create_agent

agent = create_agent(
    model="deepseek-chat",
    tools=[],
    system_prompt="你是一名耐心的编程导师，回答不超过 200 字，先给结论再给例子。",
)
```

System Prompt 的写法见 [01 LLM 与 Agent 基础](01-LLM与Agent基础.md) 第 5 节：角色 + 指令 + 示例 + 背景 + 格式。

### 4.2 结构化输出

**基于模型的结构化输出**：

```python
from pydantic import BaseModel, Field

class Route(BaseModel):
    step: str = Field(description="下一步动作：weather / translate / chat")

router = llm.with_structured_output(Route)
result = router.invoke("北京天气怎么样？")
print(result.step)
```

**在 `create_agent` 里使用 `response_format`**：

```python
class AnswerInfo(BaseModel):
    answer: str = Field(description="The final answer for user")
    reference: list[Reference] = Field(description="The web pages cited in the answer")

agent = create_agent(
    model="deepseek-chat",
    tools=[web_search],
    system_prompt="你是一个智能助手。",
    response_format=AnswerInfo,
)
response = agent.invoke({"messages": [HumanMessage("蒸蚌是什么梗？")]})
print(response["structured_response"])   # 的结构化对象
```

> 注意：结构化输出在返回 dict 的 `structured_response` 字段里，不在最后一条 `messages` 的文本里。

---

## 5. 工具（Tools）

### 5.1 用 `@tool` 定义工具

工具本质上是一个函数；模型需要知道工具名、作用、参数。默认来源：

- 工具名 ← 函数名（或 `@tool("name")` 指定）
- 工具描述 ← 函数 docstring（或 `@tool(description=...)`）
- 工具参数 ← 函数签名 / `args_schema`

```python
from langchain.tools import tool

@tool
def square_root(x: float) -> float:
    """计算指定数字的平方根。"""
    return x ** 0.5

@tool
def get_weather(location: str, units: str = "celsius", include_forecast: bool = False) -> str:
    """查询指定城市的天气。

    Args:
        location: 城市名
        units: 温度单位
        include_forecast: 是否包含天气预报
    """
    temp = 22 if units == "celsius" else 72
    result = f"Current weather in {location}: {temp} degrees {units[0].upper()}"
    if include_forecast:
        result += "\nNext 5 days: Sunny"
    return result
```

### 5.2 用 Pydantic 描述参数

参数多或复杂时，用 Pydantic Model 约束：

```python
from pydantic import BaseModel, Field
from typing import Literal

class WeatherInput(BaseModel):
    """查询天气的输入参数。"""
    location: str = Field(description="City name or coordinates")
    units: Literal["celsius", "fahrenheit"] = Field(default="celsius", description="Temperature unit")
    include_forecast: bool = Field(default=False, description="Include 5-day forecast")

@tool(args_schema=WeatherInput)
def get_weather(location: str, units: str = "celsius", include_forecast: bool = False) -> str:
    """Get current weather and optional forecast."""
    ...
```

### 5.3 直接调用工具（调试用）

```python
square_root.invoke({"x": 467})
get_weather.invoke({"location": "杭州", "include_forecast": True})
```

### 5.4 预定义工具：Tavily 搜索

```python
# pip install langchain-tavily
from langchain_tavily import TavilySearch

search_tool = TavilySearch(
    max_results=5,
    topic="general",   # general / news / finance
    # include_answer=False,
    # include_raw_content=False,
    # include_images=True,
    # search_depth="basic",
)
search_tool.invoke("蒸蚌是什么梗？")
```

优化技巧：官方 Tavily 工具参数很多、描述很长，会增加 token 消耗。可以自己封装一个窄工具：

```python
from langchain.tools import tool
from langchain_tavily import TavilySearch

tavily = TavilySearch(max_results=5, topic="general")

@tool
def web_search(query: str):
    """Search the web for information."""
    return tavily.invoke(query)
```

---

## 6. `create_agent` 与工具调用循环

### 6.1 创建并调用 Agent

```python
from langchain.agents import create_agent
from langchain.messages import HumanMessage

agent = create_agent(
    model="deepseek-chat",
    tools=[square_root, get_weather],
    system_prompt="你可以使用工具回答用户问题，调用工具时尽量使用默认参数，除非用户特别指定。",
)

# 阻塞式
response = agent.invoke({
    "messages": [HumanMessage(content="467 和 529 的平方根是多少？")]
})
for message in response["messages"]:
    message.pretty_print()

# 流式：只要模型文本 chunk
for token, metadata in agent.stream(
    {"messages": [HumanMessage(content="杭州接下来几天天气如何？")]},
    stream_mode="messages",
):
    if token.content:
        print(token.content, end="", flush=True)
```

要点：

- `create_agent` 入参是 dict，必须有 `messages` 字段（消息列表）；返回值也是带 `messages` 的 dict；
- `model` 可以传模型对象，也可以传模型名字符串（由 LangChain 自动初始化）；
- `tools` 列表里的工具会被绑定给模型，模型自动决定“要不要调、调哪个、传什么参数”；
- 工具执行结果会自动作为 `ToolMessage` 加入 `messages`，不需要你手动拼。

### 6.2 在返回消息里看工具调用

```python
for message in response["messages"]:
    message.pretty_print()
```

典型顺序：

```text
HumanMessage(用户问题)
AIMessage(tool_calls=[{name: "get_weather", args: {"location": "杭州"}, id: "call_1"}])
ToolMessage(content="...", tool_call_id="call_1")
AIMessage(content="杭州今天天气……")
```

### 6.3 `create_agent` 常用参数

| 参数 | 作用 |
| :--- | :--- |
| `model` | 模型对象或模型名 |
| `tools` | 工具列表（`@tool`、预定义工具、MCP 工具等） |
| `system_prompt` | 系统提示词 |
| `response_format` | Pydantic 模型，让最终输出带 `structured_response` |
| `checkpointer` | 记忆存储（见下节） |
| `middleware` | 中间件列表（PII、Fallback、HITL、摘要、自定义钩子） |
| `context_schema` | Runtime Context 的数据结构 |
| `state_schema` | 自定义 AgentState |
| `store` | 长期记忆 Store |

---

## 7. 记忆（Memory）

### 7.1 为什么需要 Checkpointer

模型无状态，每次调用只看当前 `messages`。如果没有记忆，连续两次对话互不相干。LangChain 的做法：

- 把会话历史（`messages` 等）作为 `AgentState` 的一部分；
- 用 **Checkpointer** 在每一步保存一个 StateSnapshot；
- 用 **`thread_id`** 区分不同会话；相同 `thread_id` 会加载同一份历史。

### 7.2 内存版：InMemorySaver

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent("deepseek-chat", checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "thread_1"}}

# 第一次：告知信息
agent.invoke({"messages": [HumanMessage(content="你好，我叫虎哥，我最喜欢猫猫。")]}, config)

# 第二次：同一个 thread_id，模型能记起
response = agent.invoke({"messages": [HumanMessage(content="我最喜欢什么动物？")]}, config)
```

### 7.3 持久化版：SqliteSaver

```python
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

connection = sqlite3.connect("resources/checkpoint.db", check_same_thread=False)
checkpointer = SqliteSaver(connection)
checkpointer.setup()          # 自动建表

agent = create_agent("deepseek-chat", checkpointer=checkpointer)
```

其他持久化实现：`PostgresSaver`、`CosmosDBSaver` 等；生产环境优先数据库版本，内存版只适合测试/演示。

### 7.4 读取和清空会话历史

```python
from langchain.messages import HumanMessage, AIMessage

# 直接查 checkpointer
cp = checkpointer.get({"configurable": {"thread_id": "6"}})
messages = cp["channel_values"]["messages"]

def get_messages(thread_id: str) -> list[dict[str, str]]:
    cp = checkpointer.get({"configurable": {"thread_id": thread_id}})
    if not cp:
        return []
    result = []
    for msg in cp.get("channel_values", {}).get("messages", []):
        if not msg.content:
            continue
        if isinstance(msg, HumanMessage):
            result.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage):
            result.append({"role": "assistant", "content": msg.content})
    return result

# 清空某个会话
checkpointer.delete_thread("6")
```

### 7.5 长对话管理：`SummarizationMiddleware`

```python
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver

middleware = SummarizationMiddleware(
    model="deepseek-chat",
    trigger=("messages", 6),  # 消息数超过 6 触发摘要
    keep=("messages", 1),     # 摘要后保留最近 1 条
)

agent = create_agent(
    model="deepseek-chat",
    middleware=[middleware],
    checkpointer=InMemorySaver(),
)
```

参数说明：

- `model`：生成摘要使用的模型；
- `trigger`：触发时机，可以是 `fraction`（占上下文比例）、`tokens`（token 数）、`messages`（消息条数）；
- `keep`：触发后保留多少消息，同样支持 fraction / tokens / messages。

---

## 8. `create_agent` 底层是什么

`create_agent` 底层就是 LangGraph 的 `StateGraph`：一个 LLM 节点 + 一个工具节点 + 条件边。

| 你传给 `create_agent` 的参数 | 底层转化 |
| :--- | :--- |
| `model` | 绑定到 `llm_node` 中 |
| `tools` | 注册到 `tool_node`，同时传给 `llm.bind_tools()` |
| `system_prompt` | 注入到 `llm_node` 的 `SystemMessage` |
| `middleware` | 在 `llm_node` 前后插入 `before_model` / `after_model` 等钩子 |
| `checkpointer` | 传给 `graph.compile(checkpointer=...)` |
| `state_schema` | 传给 `StateGraph(YourState)` |

什么时候用 `create_agent`，什么时候手写 LangGraph：

| 场景 | 推荐方式 |
| :--- | :--- |
| 标准工具调用 Agent | `create_agent` |
| 需要自定义 Middleware | `create_agent` + Middleware |
| RAG、简单检索问答 | `create_agent` + Middleware / Tool |
| 多步骤流水线（检索→分析→总结） | 手动 `StateGraph` |
| 条件分支（审批→执行/驳回） | 手动 `StateGraph` |
| 并行执行、动态 `Send` | 手动 `StateGraph` |
| 复杂循环（多轮推理直到满足条件） | 手动 `StateGraph` |
| 子流程嵌套 | 手动 `StateGraph` |

---

## 9. 自测题

1. `init_chat_model` 和直接使用 `ChatDeepSeek` 有什么区别？
2. `invoke`、`stream`、`batch`、`ainvoke` 各自的使用场景？
3. `SystemMessage`、`HumanMessage`、`AIMessage`、`ToolMessage` 的 role 分别是什么？
4. 工具的描述信息从哪里来？为什么 docstring 很重要？
5. `create_agent` 返回的 dict 里，`messages` 和 `structured_response` 分别是什么？
6. 不加 `checkpointer` 会怎样？`thread_id` 的作用是什么？
7. `InMemorySaver` 和 `SqliteSaver` 的区别？生产环境怎么选？
8. `SummarizationMiddleware` 的 `trigger` 和 `keep` 可以怎么写？

---

## 10. 一句话总结

> **LangChain 把“调用模型、定义工具、拼消息、存记忆”变成了几个统一的对象和方法；`create_agent` 把这些组装成一个会自己决定是否调工具的循环。**
