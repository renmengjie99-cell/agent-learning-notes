# 03 LangChain 进阶：Runtime、Middleware、MCP、Multi-Agent

> 目标：从“会写一个 Agent”进阶到“知道 Agent 运行时里有哪些数据、如何拦截和扩展、如何接外部工具、如何拆成多个 Agent”。

---

## 1. Runtime：Context / State / Store

`create_agent` 底层运行在 LangGraph Runtime 之上。Runtime 是与数据管理最相关的三个部分：

| 概念 | 是什么 | 生命周期 | 访问方式 | 典型用途 |
| :--- | :--- | :--- | :--- | :--- |
| **Context**（运行时上下文） | 本次调用的静态身份和依赖，依赖注入 | 单次调用 | `runtime.context` | user_id、tenant_id、权限、API Key、模型参数 |
| **State**（短期记忆） | 执行过程中不断变化的会话状态 | 当前会话（同一 `thread_id`） | `runtime.state` | 消息历史、任务进度、计数器、中间结果 |
| **Store**（长期记忆） | 跨会话保存的 JSON 数据 | 跨会话 | `runtime.store` | 用户偏好、业务约定、经验 |

判断一份数据放哪里，连续问两个问题：

1. **执行过程中会不会变化？** 不变化 → 优先 Context。
2. **如果会变化，下一次会话还要不要用？** 只在当前会话 → State；跨会话复用 → Store。

> 注意：Runtime Context 与“大模型上下文窗口”不是同一个概念。Context 默认**不会自动发给模型**，只有代码主动读取并写进提示词/工具结果时，模型才看得到。

### 1.1 Context：依赖注入

```python
from dataclasses import dataclass
from langchain.tools import tool, ToolRuntime
from langchain.agents import create_agent
from langchain.messages import HumanMessage

@dataclass(frozen=True)
class UserContext:
    user_id: str
    tenant_id: str

USER_DATABASE = {
    "school_a": {"u001": {"name": "虎哥", "course": "LangChain 开发指南"}},
    "school_b": {"u001": {"name": "涛哥", "course": "Python 入门"}},
}

@tool
def get_current_user_profile(runtime: ToolRuntime[UserContext]) -> str:
    """查询当前登录用户的资料。"""
    ctx = runtime.context            # 从 Runtime Context 读取可信身份
    profile = USER_DATABASE.get(ctx.tenant_id, {}).get(ctx.user_id)
    if not profile:
        return "未找到用户资料"
    return f"姓名：{profile['name']}，课程：{profile['course']}"

agent = create_agent(
    model="deepseek-chat",
    tools=[get_current_user_profile],
    context_schema=UserContext,      # 声明 Context 类型
    system_prompt="你是课程平台助手。需要用户资料时调用工具。",
)

response = agent.invoke(
    {"messages": [HumanMessage("帮我查询我正在学习的课程")]},
    context=UserContext(user_id="u001", tenant_id="school_a"),
)
```

解决的问题：

- 避免把 `user_id`、数据库连接等信息硬编码进工具；
- 同一个 Agent 可以安全地服务不同用户和租户；
- 工具参数只保留真正需要模型填写的业务参数，身份字段由调用方注入。

> 对比上一节 `ToolRuntime`：`runtime.context` 不经过模型；模型只负责决定“何时调用工具”，不负责填 `user_id`。

### 1.2 State：自定义会话状态

默认 `AgentState` 只有 `messages`。需要记录额外状态（如模型调用次数、任务进度）时，继承 `AgentState`：

```python
from typing import Any
from langchain.agents import AgentState, create_agent
from langchain.messages import ToolMessage
from langchain.tools import tool, ToolRuntime
from langgraph.types import Command

class CustomState(AgentState):
    """Agent 的任务状态"""
    model_call_count: int

@tool
def update_model_call_count(runtime: ToolRuntime) -> Command:
    """记录一次模型调用。"""
    count = runtime.state.get("model_call_count", 0)
    return Command(update={
        "model_call_count": count + 1,
        "messages": [
            ToolMessage(
                content="Successfully updated agent state",
                tool_call_id=runtime.tool_call_id,   # 必须回传 ToolMessage
            )
        ],
    })

agent = create_agent(
    model="deepseek-chat",
    tools=[update_model_call_count],
    state_schema=CustomState,           # 告诉 Agent 使用自定义 State
    checkpointer=InMemorySaver(),
    system_prompt="你是 AI 助手，请在回答前调用工具记录模型调用次数。",
)
```

要点：

- State 本质是 dict，不能用 `state.xxx` 访问，要用 `state["xxx"]`；
- 在工具里更新 State，要返回 `Command(update={...})`；
- 每次工具调用必须返回一条 `ToolMessage`，`tool_call_id=runtime.tool_call_id`；
- 查看状态：`agent.get_state(config)`。

### 1.3 Store：长期记忆

Store 的数据格式是 JSON 文档，按 **namespace + key** 定位：

- Namespace：类似文件夹，是一个元组，例如 `("heima_platform", tenant_id, user_id)`；
- Key：类似文件名，例如 `"learning_preferences"`；
- Value：可转 JSON 的 dict。

```python
from langgraph.store.memory import InMemoryStore
from langchain.tools import tool, ToolRuntime

store = InMemoryStore()
key = "learning_preferences"

def preference_namespace(ctx: UserContext) -> tuple[str, ...]:
    return ("heima_platform", ctx.tenant_id, ctx.user_id)

@tool
def save_learning_preference(
    preference_name: str,
    preference_value: str,
    runtime: ToolRuntime[UserContext],
) -> str:
    """保存当前用户的长期学习偏好。"""
    namespace = preference_namespace(runtime.context)
    item = runtime.store.get(namespace, key)
    preferences = item.value if item else {}
    preferences[preference_name] = preference_value
    runtime.store.put(namespace, key, preferences)
    return f"已保存偏好：{preference_name}={preference_value}"

@tool
def get_learning_preferences(runtime: ToolRuntime[UserContext]) -> str:
    """读取当前用户的长期学习偏好。"""
    namespace = preference_namespace(runtime.context)
    item = runtime.store.get(namespace, key)
    return str(item.value) if item else "当前用户还没有保存学习偏好"

agent = create_agent(
    model="deepseek-chat",
    tools=[get_current_user_profile, save_learning_preference, get_learning_preferences],
    context_schema=UserContext,
    checkpointer=InMemorySaver(),
    store=store,                         # 指定 Store
    system_prompt="你是课程平台助手。",
)
```

同一个用户在 `thread-a` 保存的偏好，在 `thread-b` 也能读到；这就是 State 和 Store 的区别。

`store.get(namespace, key)` 返回的对象里 `.value` 是 dict；`store.put(namespace, key, value)` 的 value 必须可 JSON 序列化。

---

## 2. Middleware：中间件

Middleware 是一种**控制 Agent 内部运行过程**的技术：在 Agent 运行的各个阶段预留钩子（hook），让你插入日志、脱敏、重试、人工审批、限流等逻辑。

### 2.1 钩子类型

```text
请求 → before_agent → before_model → wrap_model_call(模型调用) → after_model
     → 工具调用（wrap_tool_call）→ ... → after_agent → 返回结果
```

| 钩子类型 | 说明 |
| :--- | :--- |
| `before_agent` | Agent 开始前执行 |
| `before_model` | 模型调用前执行，可修改输入 / 跳转 |
| `after_model` | 模型调用后执行，可处理输出 |
| `after_agent` | Agent 结束后执行 |
| `wrap_model_call` | 环绕整个模型调用过程，可重试、改参数、记录耗时 |
| `wrap_tool_call` | 环绕工具调用过程，可拦截、记录、修改结果 |
| `pre_model_hook` / `post_model_hook` | 旧版本写法，分别等价于 before_model / after_model |

常见用途：拦截和修改请求、PII 脱敏、会话摘要、人工审核、动态模型选择、自定义状态管理。

### 2.2 预置中间件

#### PIIMiddleware：个人信息脱敏

```python
from langchain.agents.middleware import PIIMiddleware

pii_email = PIIMiddleware(
    "email",
    strategy="redact",          # block / redact / mask / hash
    apply_to_input=False,
    apply_to_output=True,
)

pii_phone = PIIMiddleware(
    "phone_number",
    detector=r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3,4}[\s.-]?\d{4}",
    strategy="block",           # 手机号策略为 block：检测到直接抛异常
    apply_to_input=False,
    apply_to_output=True,
)

agent = create_agent(
    model="deepseek-chat",
    middleware=[pii_email, pii_phone],
)
```

四种策略：

| 策略 | 行为 |
| :--- | :--- |
| `block` | 抛出异常，阻止请求 |
| `redact` | 替换为 `[REDACTED_{PII_TYPE}]` |
| `mask` | 掩码，如 `****-****-****-1234` |
| `hash` | 用哈希值替换 |

#### ModelFallbackMiddleware：模型降级

```python
from langchain.agents.middleware import ModelFallbackMiddleware

fallback = ModelFallbackMiddleware(
    "deepseek-v",       # 主模型
    "deepseek-flash",   # 备用模型
)

agent = create_agent(
    model="deepseek-v",
    middleware=[fallback],
)
```

主模型调用失败（模型不存在、超时、限流、服务不可用等）时自动切换到备用模型。

#### HumanInTheLoopMiddleware：人工审核（HITL）

```python
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver

hitl = HumanInTheLoopMiddleware(
    interrupt_on={
        "send_email": {
            "description": "请确认邮件内容",
            "allowed_decisions": ["approve", "reject", "edit"],
        }
    }
)

agent = create_agent(
    model="deepseek-chat",
    tools=[check_inbox, send_email],
    middleware=[hitl],
    checkpointer=InMemorySaver(),   # HITL 必须有 checkpointer 保存现场
    system_prompt="你是一个邮件助手",
)
```

执行流程：

- 模型决定调用 `send_email`，中间件在真正执行前中断；
- 第一次 `invoke` 返回的结果里有 `__interrupt__`：

```python
config = {"configurable": {"thread_id": "1"}}
response = agent.invoke({"messages": [HumanMessage("帮我回复邮件……")]}, config)
print(response["__interrupt__"][0].value)
# 应在前端展示：请确认邮件内容，并给出 approve / reject / edit 选项
```

- 用户选择后用 `Command(resume=...)` 恢复：

```python
from langgraph.types import Command

# 拒绝，并说明原因（模型会据此重新生成内容，再次触发审批）
response = agent.invoke(
    Command(resume={
        "decisions": [
            {"type": "reject", "message": "语气太书面了，Jane 是我的女朋友！"}
        ]
    }),
    config=config,   # 必须是同一个 thread_id
)

# 同意
response = agent.invoke(
    Command(resume={"decisions": [{"type": "approve"}]}),
    config=config,
)
```

`interrupt_on` 可以配置多个工具；`allowed_decisions` 常用 `approve`、`reject`、`edit`。

#### SummarizationMiddleware：会话摘要

见 [02 LangChain 核心](02-LangChain核心.md) 第 7.5 节：`trigger` / `keep` 支持 messages、tokens、fraction。

### 2.3 自定义中间件

#### 方式一：node-style 装饰器

```python
from langchain.agents import AgentState
from langchain.agents.middleware import after_model
from langgraph.runtime import Runtime

class CustomAgentState(AgentState):
    model_call_count: int

@after_model(state_schema=CustomAgentState)
def increment_counter(state: CustomAgentState, runtime: Runtime) -> dict:
    """每次模型调用后计数 +1。"""
    return {"model_call_count": state.get("model_call_count", 0) + 1}

agent = create_agent(
    model="deepseek-chat",
    middleware=[increment_counter],
    checkpointer=InMemorySaver(),
)
```

可用的 node-style 装饰器：`@before_agent`、`@before_model`、`@after_model`、`@after_agent`。函数签名和返回值要严格按示例。

#### 方式二：wrap-style 装饰器

```python
from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse
from typing import Callable

@wrap_model_call
def retry_model(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    for attempt in range(3):
        try:
            return handler(request)
        except Exception as e:
            print(f"Retry {attempt + 1}/3 after error: {e}")
            if attempt == 2:
                raise
```

#### 方式三：类继承 `AgentMiddleware`

需要多个钩子时，继承 `AgentMiddleware`：

```python
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelCallResult, ToolCallRequest
from langchain.messages import AIMessage, ToolMessage
from langgraph.types import Command

class LoggingMiddleware(AgentMiddleware):
    def wrap_model_call(self, request, handler) -> ModelCallResult:
        print(f"About to call model with {len(request.messages)} messages")
        try:
            return handler(request)
        except Exception as e:
            print(f"模型调用失败: {e}")
            return AIMessage("调用模型失败，请重试~")

    def wrap_tool_call(self, request: ToolCallRequest, handler) -> ToolMessage | Command:
        print(f"调用工具: {request.tool_call['name']}, 参数: {request.tool_call['args']}")
        return handler(request)

agent = create_agent(
    model="deepseek-chat",
    middleware=[LoggingMiddleware()],
    tools=[get_weather],
)
```

### 2.4 高级用法

#### 动态修改请求

在 `wrap_model_call` 中，用 `request.override(...)` 覆盖模型、工具、system prompt、model_settings 等：

```python
from langchain.agents.middleware import wrap_model_call
from pydantic.dataclasses import dataclass

@dataclass
class UserContext:
    thinking: bool = False

@wrap_model_call
def dynamic_model_settings(request: ModelRequest, handler) -> ModelResponse:
    thinking = request.runtime.context.thinking
    thinking_type = "enabled" if thinking else "disabled"
    modified = request.override(
        model_settings={"extra_body": {"thinking": {"type": thinking_type}}}
    )
    return handler(modified)

agent = create_agent(
    model="deepseek-chat",
    middleware=[dynamic_model_settings],
    context_schema=UserContext,
)
agent.invoke({"messages": [...]}, context=UserContext(thinking=False))
```

#### 条件跳转 `jump_to`

用 `@hook_config(can_jump_to=["end"])` 声明可跳转，然后返回 `{"jump_to": "end", ...}` 直接结束：

```python
from typing import Any
from langchain.agents import AgentState
from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain.messages import AIMessage
from langgraph.runtime import Runtime

class CustomAgentState(AgentState):
    model_call_count: int

class ModelCallLimitMiddleware(AgentMiddleware[CustomAgentState]):
    def __init__(self, max_limit: int = 10):
        super().__init__()
        self.max_limit = max_limit

    def after_model(self, state: CustomAgentState, runtime: Runtime) -> dict[str, Any] | None:
        return {"model_call_count": state.get("model_call_count", 0) + 1}

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: CustomAgentState, runtime: Runtime) -> dict[str, Any] | None:
        current = state.get("model_call_count", 0) + 1
        if current > self.max_limit:
            return {
                "jump_to": "end",
                "messages": [AIMessage(f"模型调用次数超过最大限制：{self.max_limit}！")],
            }
        return None
```

---

## 3. MCP（Model Context Protocol）

### 3.1 为什么需要 MCP

没有 MCP 时，每个 Agent 都要自己定义文件操作、web 搜索、航班查询、天气等工具：

- 同样的工具需求，不同 Agent 重复定义，复用性差；
- 全世界服务接口各不相同，逐个对接很麻烦。

MCP 就像 **AI 世界的 USB 接口协议**：外部服务按 MCP 协议提供工具，AI 应用按 MCP 协议接入，实现工具“即插即用”。

### 3.2 核心概念

| 概念 | 说明 |
| :--- | :--- |
| **MCP Server** | 提供 MCP 服务的应用，可以是本地服务，也可以是远程服务；提供获取工具、调用工具的接口 |
| **MCP Client** | 连接 MCP Server，读取 MCP 信息（特别是工具信息）供 Host 使用 |
| **MCP Host** | 协调和管理多个 MCP Client 的 AI 应用，比如 LangChain 的 Agent |

MCP Server 可以提供三类能力：

- **Tools**：可执行函数（查询、写入、运行命令）——最常用；
- **Resources**：可读取的数据（文件、数据库行、日志）；
- **Prompts**：预置提示词模板。

### 3.3 传输方式

| 方式 | 说明 | 特点 |
| :--- | :--- | :--- |
| `stdio` | Client 把 MCP Server 作为子进程启动，通过 stdin/stdout 通信 | 本地进程通信，无网络延迟；常用 `npx` / `uvx` / `python` 启动 |
| `http` / `streamable_http` | Client 通过 HTTP 与 MCP Server 交互，支持 SSE | 适合第三方远程服务，有网络延迟，可能需要 API Key |

### 3.4 连接外部 MCP 服务

安装：`pip install langchain-mcp-adapters`

```python
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
from langchain.messages import HumanMessage

client = MultiServerMCPClient({
    "time": {
        "transport": "stdio",
        "command": "uvx",
        "args": ["mcp-server-time", "--local-timezone=Asia/Shanghai"],
    },
    "kiwi": {
        "transport": "http",
        "url": "https://mcp.kiwi.com",
    },
})

# MultiServerMCPClient 是异步的，需要 await
tools = await client.get_tools()

for t in tools:
    print(t.name, t.description, t.args_schema)

agent = create_agent(model=model, tools=tools)
response = await agent.ainvoke({"messages": [HumanMessage("现在几点了？")]})
```

> Windows / Jupyter 下如果遇到事件循环或 stderr 问题，可以在 Notebook 开头加：
>
> ```python
> import sys, asyncio
> if sys.platform == "win32":
>     asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
>     sys.stderr = sys.__stderr__
> ```

外部 MCP 的注意点：

- Time MCP 基于 stdio，需要环境中安装 `uvx` 或 `npx`；
- Kiwi 是 HTTP 远程服务，国内访问可能慢；某些参数（如 `locale`）在 Tool 描述里没写清，需要在系统提示词里说明（中文用 `zh-cn`）；
- 很多外部服务收费或需要 API Key，例如飞友 VariFlight 的 MCP；
- 搜索 MCP 服务：<https://mcp.so/> 或魔搭社区。

### 3.5 自定义 MCP Server（FastMCP）

安装：`pip install fastmcp`

新建 `math_mcp_server.py`：

```python
from fastmcp import FastMCP

mcp = FastMCP("Math")

@mcp.tool()
def add(a: float, b: float) -> float:
    """Add two numbers"""
    return a + b

@mcp.tool()
def multiply(a: float, b: float) -> float:
    """Multiply two numbers"""
    return a * b

@mcp.tool
def square_root(x: float) -> float:
    """Calculate the square root of a number"""
    return x ** 0.5

# 可选：resource 和 prompt
# @mcp.resource(...)
# @mcp.prompt(...)

if __name__ == "__main__":
    mcp.run(transport="stdio")
```

连接自定义服务：

```python
from langchain_mcp_adapters.client import MultiServerMCPClient

client = MultiServerMCPClient({
    "math": {
        "transport": "stdio",
        "command": "python",
        "args": ["math_mcp_server.py"],
    }
})
tools = await client.get_tools()
agent = create_agent(model=model, tools=tools)
```

要点：

- stdio 模式下 MCP Server 写好放在那里即可，**不需要手动启动**，Client 会把它作为子进程拉起；
- 本地 py 文件的 command 是 `python`，不是 `npx` / `uvx`；
- `@mcp.tool` 装饰的函数 docstring 会被当作工具描述，写清楚；
- 官方 SDK 写法：`from mcp.server.fastmcp import FastMCP`，`mcp.run()` 默认 stdio，也可以使用 `fastmcp` 包。

---

## 4. Multi-Agent（多智能体）

### 4.1 什么时候用

大多数场景，**优先单 Agent**：合适的工具 + 提示词 + 模型就能完成。只有以下情况值得考虑多 Agent：

- **上下文管理**：工具太多、上下文太长，拆给不同 Agent 各自负责；
- **分布式开发**：不同团队独立开发维护自己的 Agent，再组合成更大的系统；
- **并行化**：把任务拆成互不依赖的子任务，同时执行，加快速度。

### 4.2 常见模式

| 模式 | 说明 |
| :--- | :--- |
| **Subagents**（子代理） | 一个主 Agent 把多个子 Agent 当作 Tool 来协调；所有请求由主 Agent 处理，主 Agent 决定何时、如何调用子 Agent |
| **Handoffs**（传递） | 随着任务执行改变 State 中的任务状态，从而路由到别的 Agent，或切换 Agent 的工具/提示词；每个 Agent 都可以直接与用户交互 |
| **Skills**（技能） | 只有一个 Agent，根据任务按需加载 Skill 或知识 |
| **Router**（路由） | 一个路由 Agent 对请求分类，导向一个或多个专门 Agent，最后再由一个 Agent 汇总 |

四个维度对比：

| 模式 | 分布式开发 | 并行 | 多步（Multi-hop） | 直接与用户交互 |
| :--- | :--- | :--- | :--- | :--- |
| Subagents | 强 | 强 | 强 | 弱 |
| Handoffs | 弱 | 弱 | 强 | 强 |
| Skills | 强 | 中 | 强 | 强 |
| Router | 中 | 强 | 弱 | 中 |

### 4.3 案例：婚礼策划智能体（Subagents 模式）

需求：主 Agent 作为协调员，通过聊天收集婚礼信息（出发地、目的地、宾客数、音乐风格），再调用三个子 Agent：

| 子 Agent | 负责任务 | 工具 |
| :--- | :--- | :--- |
| `travel_agent` | 查往返机票 | Time MCP + Kiwi MCP |
| `venue_agent` | 搜索婚礼场地 | Tavily web_search |
| `playlist_agent` | 筛选歌单并计算预算 | SQLite（Chinook.db）+ 自定义 SQL 工具 |

**子 Agent 的创建**：

```python
from langchain.agents import create_agent

travel_agent = create_agent(
    model="deepseek-chat",
    tools=travel_tools,     # 来自 MCP 的 Time + Kiwi
    system_prompt="你是一个旅行助手 Agent，为用户搜索最佳航班，不要追问后续问题……",
)

venue_agent = create_agent(
    model="deepseek-chat",
    tools=[web_search],
    system_prompt="你是场地专家，根据地点和宾客数搜索最佳场地……",
)

from langchain_community.utilities import SQLDatabase
db = SQLDatabase.from_uri("sqlite:///resources/Chinook.db")

@tool
def query_playlist_db(query: str) -> str:
    """Query the database for playlist information"""
    try:
        return db.run(query)
    except Exception as e:
        return f"Error querying database: {e}"

playlist_agent = create_agent(
    model="deepseek-chat",
    tools=[query_playlist_db],
    system_prompt="你是播放列表专家，查询数据库并策划婚礼歌单，计算总时长和成本……",
)
```

**主 Agent 的 State**：

```python
from langchain.agents import AgentState

class WeddingState(AgentState):
    origin: str         # 出发地
    destination: str    # 目的地
    guest_count: str    # 宾客数量
    genre: str          # 音乐风格
```

**更新 State 的工具**：

```python
from langchain.messages import ToolMessage
from langchain.tools import tool, ToolRuntime
from langgraph.types import Command

@tool
def update_state(
    origin: str, destination: str, guest_count: str, genre: str,
    runtime: ToolRuntime,
) -> str:
    """当你从用户对话中知道 origin、destination、guest_count、genre 后更新 State。"""
    return Command(update={
        "origin": origin,
        "destination": destination,
        "guest_count": guest_count,
        "genre": genre,
        "messages": [
            ToolMessage("Successfully updated state", tool_call_id=runtime.tool_call_id)
        ],
    })
```

**把子 Agent 包装成主 Agent 的工具**：

```python
@tool
async def search_flights(runtime: ToolRuntime) -> str:
    """旅行 Agent 搜索飞往目的地的航班。"""
    origin = runtime.state["origin"]
    destination = runtime.state["destination"]
    response = await travel_agent.ainvoke(
        {"messages": [HumanMessage(f"查询从{origin}到{destination}的航班")]}
    )
    return response["messages"][-1].content

@tool
def search_venues(runtime: ToolRuntime) -> str:
    """场地 Agent 根据目的地和宾客数寻找最佳场地。"""
    destination = runtime.state["destination"]
    capacity = runtime.state["guest_count"]
    response = venue_agent.invoke(
        {"messages": [HumanMessage(f"在{destination}寻找适合{capacity}宾客的婚礼场地")]}
    )
    return response["messages"][-1].content

@tool
def suggest_playlist(runtime: ToolRuntime) -> str:
    """播放列表 Agent 根据风格策划婚礼歌单。"""
    genre = runtime.state["genre"]
    response = playlist_agent.invoke(
        {"messages": [HumanMessage(f"策划符合{genre}风格的婚礼播放列表")]}
    )
    return response["messages"][-1].content
```

**协调者 Agent**：

```python
coordinator = create_agent(
    model="deepseek-chat",
    tools=[update_state, search_flights, search_venues, suggest_playlist],
    state_schema=WeddingState,
    system_prompt="""你是婚礼协调员。
1. 先与用户沟通，收集 origin、destination、guest_count、genre，调用 update_state 更新到 State。
2. 信息齐全后，把查航班、找场地、策划歌单分别委派给对应的专家 Agent。
3. 收到结果后，为用户设计一份完整的婚礼方案。""",
)

response = coordinator.invoke({
    "messages": [HumanMessage("我来自北京，想在上海办一场 100 人的婚礼，爵士风格。")]
})
```

要点：

- 子 Agent 是独立创建的 Agent，主 Agent 通过 **工具函数** 调用它们；
- 子 Agent 的最终回答作为工具结果返回给主 Agent，主 Agent 负责整合；
- 主 Agent 的 State 保存婚礼信息；子 Agent 通常不需要看到全部 State，只接收自己需要的任务描述；
- 如果子 Agent 需要共享同一份 State，可以改用子图/共享 checkpointer 的设计，但要小心状态互相污染。

### 4.4 多 Agent 的取舍

优点：上下文隔离、工具隔离（权限更小）、可并行、可分布式开发。

风险：通信开销、状态不一致、错误传播、调试困难、成本上升。**先问“单 Agent 能不能做”**，再决定是否拆。

---

## 5. 自测题

1. Context、State、Store 分别适合放什么？各访问方式是什么？
2. `runtime.context` 会发给模型吗？为什么说它适合放 user_id？
3. 在工具里更新 State 为什么必须返回 `Command`？为什么还要带一条 `ToolMessage`？
4. Store 的 namespace 和 key 如何设计？多租户场景下怎么隔离？
5. 中间件的 node-style 和 wrap-style 钩子有什么区别？各举一个用途。
6. `HumanInTheLoopMiddleware` 为什么必须配合 checkpointer？恢复时 `Command(resume=...)` 的格式是什么？
7. MCP 的 Host、Client、Server 分别是什么？stdio 和 HTTP 传输各适合什么场景？
8. 如何用 FastMCP 写一个本地 MCP Server？如何用 LangChain 连接？
9. Subagents、Handoffs、Skills、Router 四种多 Agent 模式各适合什么场景？
10. 多 Agent 一定比单 Agent 好吗？什么时候不该拆？

---

## 6. 一句话总结

> **Context 管“这次运行的身份和配置”，State 管“这次会话的过程”，Store 管“跨会话的经验”；Middleware 管“在关键时刻插手”，MCP 管“用标准协议接工具”，Multi-Agent 管“把大任务拆给专家”。**
