# 05 LangGraph

> 目标：理解“为什么需要 LangGraph”，掌握 State / Node / Edge / Reducer / Command / Checkpointer / Interrupt / Send，能看懂并手写 Agent 工作流和六种常见编排模式。

---

## 1. 为什么需要 LangGraph

### 1.1 AI 应用的发展

```mermaid
flowchart LR
    A["简单 LLM 应用<br/>直接调用模型"] --> B["Chain 链式应用<br/>程序员写死流程：检索 → LLM → 工具 → ..."]
    B --> C["Agent 智能体<br/>由 LLM 决定工作流"]
```

| 阶段 | 控制流由谁决定 | 稳定度 | 自主性 |
| :--- | :--- | :--- | :--- |
| 简单 LLM 应用 | 无流程 | 高 | 低 |
| Chain（链） | 程序员写死 | 高（Reliable） | 低 |
| 路由式 Agent | LLM 决定分支 | 中 | 中 |
| 完全自主 Agent | LLM 决定一切 | 低 | 高 |

课程里的核心观点：

> **LLM 自主控制的越多，应用的稳定程度通常越低。**
> LangGraph 的作用是在**保持 Agent 自主控制程度**的同时，提高**稳定程度**：需要稳定的节点用传统编程控制，需要自主的环节交给 LLM；整个工作流不是一条直线，而是有分支、有循环、有状态的图（Graph）。

### 1.2 LangGraph 与 LangChain 的分工

| | LangChain | LangGraph |
| :--- | :--- | :--- |
| 定位 | 开发 AI 应用的框架，提供统一 API | 工作流编排框架 |
| 提供什么 | 统一的 LLM / Embedding / VectorStore / Tool 调用 | 基于 Node / Edge 的编排、基于 State 的数据流转、基于 Checkpointer 的持久化 |
| 优点 | 简化 Agent 开发 | 自由度更高，能控制每一个细节 |
| 缺点 | 灵活度不如 LangGraph | 比较繁琐 |
| 场景 | 简单 LLM 调用、快速开发 Agent | 复杂 Agent 工作流、需要完全控制细节 |

一句话：**LangChain 负责“组件和统一 API”，LangGraph 负责“控制流和状态”。**

LangGraph 的三大能力来自 Checkpointer：

- **故障恢复**：程序异常中止后可以从 checkpoint 恢复；
- **人机交互（HITL）**：在关键节点暂停，等人工确认后恢复；
- **持久记忆**：持久化存储历史状态，天然支持多轮会话。

---

## 2. 核心三要素：State、Node、Edge

```mermaid
flowchart LR
    START([START]) --> N1((Node 1))
    N1 --> N2((Node 2))
    N2 --> END([END])
    State[(State)] -.-> N1
    N1 -.-> State
    N2 -.-> State
```

| 概念 | 说明 |
| :--- | :--- |
| **State** | 整个工作流中流转的数据（共享内存）；用 `TypedDict` / Pydantic 定义 |
| **Node** | 工作流中的执行单元，通常是一个 Python 函数：接收 State，返回要更新的字段 |
| **Edge** | 连接节点的路径，决定工作流走向：普通边、条件边 |
| **Graph** | 由 Node 和 Edge 组成的工作流；输入 State，输出加工后的 State |

LangGraph 有两个内置节点，不需要定义：`START`（入口）、`END`（出口）。

### 2.1 最小示例

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class SimpleState(TypedDict):
    name: str
    greeting: str

def node_1(state: SimpleState):
    return {"greeting": f"hello, {state['name']}"}

def node_2(state: SimpleState):
    return {"greeting": state["greeting"].upper()}

builder = StateGraph(SimpleState)
builder.add_node("node_1", node_1)
builder.add_node("node_2", node_2)
builder.add_edge(START, "node_1")
builder.add_edge("node_1", "node_2")
builder.add_edge("node_2", END)

graph = builder.compile()
result = graph.invoke({"name": "Alice"})
print(result)
```

创建 Graph 的通用流程：

1. 定义 State；
2. 定义 Node（数据处理逻辑）；
3. 创建 `StateGraph(State)`；
4. `add_node` 注册节点；
5. `add_edge` / `add_conditional_edges` 定义执行顺序；
6. `compile()` 编译；
7. `invoke()` / `stream()` 执行。

> Node 返回的是**部分更新**（只包含要更新的字段），不是完整 State。

---

## 3. State 与 Reducer

### 3.1 默认 Reducer：覆盖

State 中每个字段都有自己的 Reducer。**没有指定 Reducer 时，默认行为是覆盖**：多个节点更新同一个字段，后执行的会覆盖前面的。

```python
class DefaultState(TypedDict):
    val: str

def node_1(state):
    return {"val": "node_1 value"}

def node_2(state):
    return {"val": "node_2 value"}

# 最终 val 只保留 node_2 的结果
```

### 3.2 自定义 Reducer：追加 / 合并

用 `Annotated[类型, reducer]` 声明：

```python
from operator import add
from typing import Annotated, TypedDict

class CustomState(TypedDict):
    count: int
    nodes: Annotated[list[str], add]   # 新值与旧值“相加”（列表拼接）

def node_1(state):
    return {"count": state["count"] + 1, "nodes": ["node_1"]}

def node_2(state):
    return {"count": state["count"] + 1, "nodes": ["node_2"]}
```

Reducer 本质是一个函数：`reducer(old, new) -> merged`。

### 3.3 并行写入与 `add_messages`

并行节点会拿到相同的 State 输入，各自处理，再汇总结果。**如果多个并行节点同时修改同一个字段，该字段必须要有自定义 Reducer**，否则会冲突报错。

消息列表最常用的是 LangGraph 提供的 `add_messages`：

```python
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import MessagesState

# MessagesState 内置：
# class MessagesState(TypedDict):
#     messages: Annotated[list[AnyMessage], add_messages]

def llm_node(state: MessagesState):
    response = model.invoke(state["messages"])
    return {"messages": [response]}
```

`add_messages` 会按消息 ID 追加/合并/更新消息；`operator.add` 只是简单列表拼接。

> 面试常问：为什么 Orchestrator-Worker 里 `completed_sections` 必须用 reducer？多个 worker 并行返回结果，默认覆盖会丢数据。

---

## 4. Edge：普通边、条件边、Command

### 4.1 普通边（Normal Edge）

```python
builder.add_edge("node_a", "node_b")   # A 执行完一定到 B
```

普通边可以串行，也可以形成并行（fan-out / fan-in）：

```python
builder.add_edge(START, "a")
builder.add_edge("a", "b")
builder.add_edge("a", "c")
builder.add_edge("b", "d")
builder.add_edge("c", "d")
builder.add_edge("d", END)
```

`b` 和 `c` 会并行执行，拿到相同的 State；并行写同一字段需要 reducer。

### 4.2 条件边（Conditional Edge）

```python
from typing import Literal

def router(state: ScoreState) -> Literal["success", "fail"]:
    return "success" if state["score"] >= 60 else "fail"

builder.add_conditional_edges("score", router)
# 或：builder.add_conditional_edges("score", router, {"success": "success", "fail": "fail"})
```

`add_conditional_edges(node_a, router, mapping)`：

- `node_a`：从哪个节点出发；
- `router`：路由函数，返回值默认是下一个节点名；
- `mapping`（可选）：把 router 的返回值映射到实际节点名。

建议在 router 的返回类型里用 `Literal[...]` 声明可能的节点名，便于静态检查。

### 4.3 Command：Node 直接指定下一个节点

有时不想单独写条件边，而是想在 Node 里同时“更新 State”和“指定下一节点”。这时用 `Command`：

```python
from typing import Literal, TypedDict
from langgraph.types import Command

class ScoreState(TypedDict):
    score: int
    result: str

def score_node(state: ScoreState) -> Command[Literal["success", "fail"]]:
    score = int(input("请输入用户分数:"))
    goto = "success" if score >= 60 else "fail"
    return Command(
        update={"score": score},
        goto=goto,
    )
```

- `update`：要更新的 State 字段；
- `goto`：下一个节点（可以是节点名，也可以是 `END`）。

条件边 vs Command：条件边把路由逻辑放在图结构里，复用性好、可视化清晰；Command 把路由和状态更新写在 Node 内部，适合“这个 Node 自己决定下一步”的场景。

---

## 5. Checkpointer、会话记忆与 Streaming

### 5.1 Checkpointer

```python
from langgraph.checkpoint.memory import InMemorySaver

graph = builder.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "t1"}}
result = graph.invoke(
    {"messages": [HumanMessage("12 个苹果平均分给 3 个人，每人几个？")]},
    config,
)
result = graph.invoke(
    {"messages": [HumanMessage("如果是 4 个人呢？")]},
    config,
)
```

- `thread_id`：会话标识；相同 `thread_id` 共享历史，不同 `thread_id` 隔离；
- 每一步执行都会保存一个 StateSnapshot；
- **时间旅行**：可以查看/恢复历史 checkpoint；
- 生产环境使用 `SqliteSaver` / `PostgresSaver` 等持久化实现。

```python
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

conn = sqlite3.connect("checkpoint.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)
checkpointer.setup()
graph = builder.compile(checkpointer=checkpointer)
```

### 5.2 Streaming

```python
# 以消息模式流式输出
for chunk, metadata in graph.stream(
    {"messages": [HumanMessage("你好")]},
    stream_mode="messages",
):
    if chunk.content:
        print(chunk.content, end="", flush=True)
```

新版也可用 `graph.stream_events(..., version="v3")` 按事件流消费。流式输出的 chunk 可能是 `AIMessageChunk`。

---

## 6. 用 LangGraph 构建 Agent

### 6.1 基础 LLM 节点

```python
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage

class LLMState(TypedDict):
    input: str
    output: str

def llm_node(state: LLMState):
    response = model.invoke(state["input"])
    return {"output": response.text}

builder = StateGraph(LLMState)
builder.add_node("llm", llm_node)
builder.add_edge(START, "llm")
builder.add_edge("llm", END)
graph = builder.compile()
```

### 6.2 消息历史 State

```python
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END, MessagesState

def llm_node(state: MessagesState):
    response = model.invoke(state["messages"])
    return {"messages": [response]}

builder = StateGraph(MessagesState)
builder.add_node("llm", llm_node)
builder.add_edge(START, "llm")
builder.add_edge("llm", END)

# 自定义消息 State（等价写法）
from typing import Annotated
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class MyMessageState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
```

### 6.3 手写带工具调用的 Agent 图（ReAct）

两个节点：

- `llm_node`：调用绑定了工具的模型，把响应（可能带 `tool_calls`）写入 State；
- `tool_node`：读取最后一条 AIMessage 的 `tool_calls`，逐个执行工具，封装成 `ToolMessage`。

三条边：

- `START → llm`；
- `llm → tools 或 END`（条件边：看最后一条消息有没有 `tool_calls`）；
- `tools → llm`（工具结果回传给模型）。

```python
from typing import Literal
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END, MessagesState

@tool
def get_weather(city: str) -> str:
    """获取城市天气"""
    return {"北京": "晴天 25度", "上海": "多云 28度", "杭州": "小雨 22度"}.get(city, "未知")

@tool
def square_root(x: float) -> str:
    """Calculate the square root of a number"""
    return x ** 0.5

tools = [get_weather, square_root]
tools_by_name = {t.name: t for t in tools}

model = init_chat_model("deepseek-chat")
model_with_tools = model.bind_tools(tools)

def llm_node(state: MessagesState):
    response = model_with_tools.invoke(state["messages"])
    return {"messages": [response]}

def tool_node(state: MessagesState):
    last = state["messages"][-1]
    results = []
    for tool_call in last.tool_calls:
        result = tools_by_name[tool_call["name"]].invoke(tool_call["args"])
        results.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))
    return {"messages": results}

def should_continue(state: MessagesState) -> Literal["tools", "__end__"]:
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return END

builder = StateGraph(MessagesState)
builder.add_node("llm", llm_node)
builder.add_node("tools", tool_node)
builder.add_edge(START, "llm")
builder.add_conditional_edges("llm", should_continue)
builder.add_edge("tools", "llm")

graph = builder.compile()
response = graph.invoke({"messages": [HumanMessage("杭州和北京天气怎样？")]})
```

### 6.4 预定义工具节点：`ToolNode` + `tools_condition`

手写 tool_node 和路由很常用，LangGraph 提供了预定义实现：

```python
from langgraph.prebuilt import ToolNode, tools_condition

builder = StateGraph(MessagesState)
builder.add_node("llm", llm_node)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "llm")
builder.add_conditional_edges("llm", tools_condition)
builder.add_edge("tools", "llm")

graph = builder.compile()
```

### 6.5 `create_agent` 做了什么

`create_agent` 底层就是上面的 `StateGraph`：

| 你传给 `create_agent` 的参数 | 底层转化 |
| :--- | :--- |
| `model` | 绑定到 `llm_node` |
| `tools` | 注册到 `tool_node`，同时传给 `llm.bind_tools()` |
| `system_prompt` | 注入到 `llm_node` 的 `SystemMessage` |
| `middleware` | 在 `llm_node` 前后插入 `before_model` / `after_model` 等钩子 |
| `checkpointer` | 传给 `graph.compile(checkpointer=...)` |
| `state_schema` | 传给 `StateGraph(YourState)` |

### 6.6 什么时候用哪种

| 场景 | 推荐方式 |
| :--- | :--- |
| 标准工具调用 Agent | `create_agent` |
| 需要自定义 Middleware | `create_agent` + Middleware |
| RAG、简单检索问答 | `create_agent` + Middleware / Tool |
| 多步骤流水线（检索→分析→总结） | 手动 `StateGraph` |
| 条件分支（审批→执行/驳回） | 手动 `StateGraph` |
| 并行执行（同时调多个工具/模型） | 手动 `StateGraph` |
| 复杂循环（多轮推理直到满足条件） | 手动 `StateGraph` |
| 子流程嵌套 | 手动 `StateGraph` |

### 6.7 Runtime Context

LangGraph 的节点也可以读取 Runtime Context：

```python
from pydantic.dataclasses import dataclass
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.runtime import Runtime

@dataclass
class ContextSchema:
    thinking: str = "enabled"

def call_llm(state: MessagesState, runtime: Runtime[ContextSchema]):
    response = llm.invoke(
        state["messages"],
        extra_body={"thinking": {"type": runtime.context.thinking}},
    )
    return {"messages": [response]}

builder = StateGraph(MessagesState, context_schema=ContextSchema)
builder.add_node("llm", call_llm)
builder.add_edge(START, "llm")
builder.add_edge("llm", END)
graph = builder.compile()

result = graph.invoke(
    {"messages": [HumanMessage("你是谁？")]},
    context=ContextSchema(thinking="enabled"),
)
```

### 6.8 Interrupts 与 HITL

在节点内调用 `interrupt(payload)` 可以暂停图执行，等待外部输入：

```python
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver

def send_email_node(state):
    decision = interrupt({"action": "send_email", "draft": state["draft"]})
    if decision["action"] == "approve":
        return {"status": "sent"}
    return {"status": "rejected"}

graph = builder.compile(checkpointer=InMemorySaver())  # 必须有 checkpointer

config = {"configurable": {"thread_id": "1"}}
# 第一次调用：会停在 interrupt 处，没有最终输出
result = graph.invoke({"messages": [...]}, config)

# 中断信息
print(result["__interrupt__"])

# 恢复：resume 的值会成为 interrupt() 的返回值
graph.invoke(Command(resume={"action": "approve"}), config)
```

要点：

- `interrupt` 把 State 保存到 checkpointer 并等待外部输入；
- 恢复时**必须使用同一个 `thread_id`**；
- `interrupt` 适合图级别的自定义暂停；`HumanInTheLoopMiddleware` 是 `create_agent` 封装好的工具调用审批（`Command(resume={"decisions": [...]})` 格式不同，见 [03 LangChain 进阶](03-LangChain进阶.md)）。

---

## 7. 六种常见 Workflow 编排模式

```mermaid
flowchart TB
    subgraph Fixed["LLM 嵌入在预定义代码路径中"]
        PC["Prompt Chaining<br/>顺序串联 + 门控"]
        PL["Parallelization<br/>并行 + 汇总"]
    end
    subgraph Dynamic["LLM 控制工作流方向"]
        RT["Routing<br/>意图识别 + 条件边"]
        OW["Orchestrator-Worker<br/>LLM 拆任务 + Send 动态并行"]
        EO["Evaluator-Optimizer<br/>生成 → 评估 → 反馈重写"]
    end
    SUB["Subgraph<br/>复杂流程分层 / 复用"]
```

### 7.1 Prompt Chaining（顺序执行）

前一个 LLM 的输出作为后一个 LLM 的输入，像流水线一样串联；中间可以插入**验证门控**。

典型场景：写作（大纲→初稿→润色）、翻译+校对、分步推理。

```python
def generate(state): ...
def evaluate(state): ...   # 返回 "pass" / "fail"
def improve(state): ...
def polish(state): ...

builder.add_edge(START, "generate")
builder.add_conditional_edges("generate", evaluate, {"pass": "polish", "fail": "improve"})
builder.add_edge("improve", "polish")
builder.add_edge("polish", END)
```

与直接调用的区别：可以在步骤之间加条件判断，不合格就退回重做。

### 7.2 Parallelization（并行执行）

一个输入同时分发给多个节点，最后聚合：

```python
builder.add_edge(START, "joke")
builder.add_edge(START, "poem")
builder.add_edge(START, "story")
builder.add_edge("joke", "aggregator")
builder.add_edge("poem", "aggregator")
builder.add_edge("story", "aggregator")
builder.add_edge("aggregator", END)
```

两种目的：

- **提高效率**：拆分子任务同时跑；
- **提高准确度**：多个模型/多次采样做对比、投票或合并。

并行节点写同一个字段必须用 reducer（如 `Annotated[list, operator.add]`）。

### 7.3 Routing（路由）

先做意图识别/分类，再用条件边把请求送到专门节点：

```python
def intent_node(state: IntentState):
    response = llm.invoke(f"判断用户意图，可选：weather、translate、chat。问题：{state['messages'][-1].content}")
    return {"intent": response.text}

def intent_route(state: IntentState) -> Literal["chat", "weather", "translate"]:
    return state["intent"]

builder.add_node("router", intent_node)
builder.add_node("chat", chat_node)
builder.add_node("weather", weather_node)
builder.add_node("translate", translate_node)
builder.add_edge(START, "router")
builder.add_conditional_edges("router", intent_route)
builder.add_edge("chat", END)
builder.add_edge("weather", END)
builder.add_edge("translate", END)
```

典型场景：电商客服（售前/退款/退货）、知识问答按领域分流、工具调用判断。

### 7.4 Orchestrator-Worker + Send API

| 角色 | 做什么 |
| :--- | :--- |
| **Orchestrator** | 用 LLM 把任务拆成子任务清单（结构化输出） |
| **Send** | 按子任务数量动态创建 N 个 worker 任务 |
| **Worker** | 执行一个子任务（代码只写一份，运行时可有 N 个实例） |
| **Reducer** | 把多个 worker 的结果合并到共享 State |
| **Synthesizer** | 等所有 worker 完成后，汇总成最终结果 |

与普通并行的区别：普通并行的子任务写死在代码里；Orchestrator-Worker 的子任务由 LLM 在运行时生成，数量不确定。

**DeepResearcher 示例**：

```python
import operator
from typing import Annotated, List, TypedDict
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

class Section(BaseModel):
    """报告的一个章节"""
    name: str = Field(description="章节标题")
    description: str = Field(description="这一章要讲的主要内容")

class Sections(BaseModel):
    """整份报告的章节清单"""
    sections: List[Section] = Field(description="报告的章节列表")

planner = llm.with_structured_output(Sections)

class State(TypedDict):
    topic: str
    sections: list[Section]
    completed_sections: Annotated[list, operator.add]   # 多个 worker 追加
    final_report: str

class WorkerState(TypedDict):
    section: Section
    completed_sections: Annotated[list, operator.add]

def orchestrator(state: State):
    plan = planner.invoke([
        SystemMessage(content="Generate a plan for the report with 3-5 sections."),
        HumanMessage(content=f"Here is the report topic: {state['topic']}"),
    ])
    return {"sections": plan.sections}

def worker(state: WorkerState):
    section = llm.invoke([
        SystemMessage(content="Write a report section following the provided name and description."),
        HumanMessage(content=f"name: {state['section'].name}, description: {state['section'].description}"),
    ])
    return {"completed_sections": [section.content]}

def synthesizer(state: State):
    return {"final_report": "\n\n---\n\n".join(state["completed_sections"])}

def assign_workers(state: State):
    # 返回 N 个 Send，就会创建 N 个 worker 任务
    return [Send("worker", {"section": s}) for s in state["sections"]]

builder = StateGraph(State)
builder.add_node("orchestrator", orchestrator)
builder.add_node("worker", worker)
builder.add_node("synthesizer", synthesizer)
builder.add_edge(START, "orchestrator")
builder.add_conditional_edges("orchestrator", assign_workers, ["worker"])
builder.add_edge("worker", "synthesizer")
builder.add_edge("synthesizer", END)

graph = builder.compile()
result = graph.invoke({"topic": "介绍 LangGraph 的 Send API"})
```

`Send` 的两个参数：

- 第一个是目标节点名（必须在图里 `add_node` 过）；
- 第二个是发给这个 worker 的私有输入（作为 worker 的 `state` 参数），不是完整的 State。

注意：

- `worker -> synthesizer` 会等这一批 worker 全部完成后只触发一次（fan-in）；
- 并行完成顺序不确定，`operator.add` 按完成顺序追加；如果结果顺序重要，在 `Send` 的 payload 里带 `index`，最后排序；
- `Send` 返回几个，worker 就执行几次。

### 7.5 Evaluator-Optimizer（评估-优化循环）

- **Generator**：产出内容；
- **Evaluator**：打分/给反馈；不达标就带着反馈重新生成；
- 通常用**最大迭代次数**防止无限循环。

```python
def route_after_eval(state) -> Literal["generate", "__end__"]:
    if state["grade"] == "good":
        return END
    if state.get("iteration", 0) >= 3:
        return END
    return "generate"

builder.add_edge(START, "generate")
builder.add_edge("generate", "evaluate")
builder.add_conditional_edges("evaluate", route_after_eval, {"generate": "generate", END: END})
```

典型场景：文案优化、代码审查、翻译提升。

### 7.6 子图嵌套（Subgraphs）

复杂工作流可以拆成子图，LangGraph 支持把一个**已编译的子图**作为父图的一个节点：

| 方式 | API | 特点 |
| :--- | :--- | :--- |
| **直接嵌入** | `add_node("weather", compiled_subgraph)` | 子图作为节点，checkpoint / interrupt 与父图集成；同名 State 字段自动映射 |
| **包装调用** | 在普通节点函数里 `subgraph.invoke(...)` | 手动映射输入输出；适合父子 State 结构完全不同的场景 |

直接嵌入时的状态映射：

- **父 → 子**：父图自动把共享 key 的值传给子图（input projection）；
- **子 → 父**：子图更新了父图也有的 key，按**父图的 reducer** 写回父 State；
- 父图独有的字段、子图独有的字段互不影响。

```python
# 子图：天气 Agent
weather_agent = create_agent(model, tools=[get_weather])

# 父图：意图识别 → 路由到 chat / translate / weather
builder.add_node("router", intent_node)
builder.add_node("chat", chat_node)
builder.add_node("translate", translate_node)
builder.add_node("weather", weather_agent)   # 直接嵌入子图
builder.add_edge(START, "router")
builder.add_conditional_edges("router", intent_route)
builder.add_edge("weather", END)
```

包装调用：

```python
def handle_weather(state: IntentState):
    result = weather_agent.invoke({"messages": [state["messages"][-1]]})
    return {"messages": [result["messages"][-1]]}
```

直接嵌入 vs 包装调用：

- 直接嵌入：子图消息会进入父图的 `messages` 历史，checkpoint / interrupt 集成好，适合父子 State 有共享字段；
- 包装调用：手动只取需要的输出，适合 State 结构不同、不想让子图内部消息进入历史。

### 7.7 模式选择指南

| 需求 | 选择 |
| :--- | :--- |
| 确定的步骤顺序 | Prompt Chaining |
| 不同领域节点，需要分类 | Routing |
| 多个独立任务要加速 | Parallelization |
| 复杂任务由 LLM 动态拆分、数量不确定 | Orchestrator-Worker + Send |
| 需要迭代优化质量 | Evaluator-Optimizer |
| 流程太长需要分层/复用 | Subgraph |

---

## 8. 生产化与测试

- **重试**：只重试幂等操作；区分模型错误、工具错误、业务错误；
- **超时**：模型调用、工具调用、整个图分别设超时；
- **幂等**：写操作带幂等键；危险操作在 HITL 审批后才执行；
- **循环保护**：设置最大迭代次数 / 递归限制；检测重复工具调用；
- **持久化**：生产用 Postgres / SQLite checkpointer，不用 InMemorySaver；
- **测试**：
  - 节点单测：输入 state，断言返回的部分更新；
  - 图集成测试：fake LLM / fake tools，断言路径与最终状态；
  - 工具契约测试；
  - 评测集：真实问题 + 期望工具调用 + 期望答案要点；
- **观测**：LangSmith / Langfuse trace、结构化日志、token/成本、P95 延迟、工具错误率；
- **部署**：图服务用 FastAPI，长任务用队列/后台 worker。

---

## 9. 自测题

1. LangChain 和 LangGraph 的定位有什么区别？
2. 为什么说“LLM 自主控制越多，稳定度越低”？LangGraph 如何缓解？
3. State、Node、Edge 各是什么？Node 的返回值为什么是“部分更新”？
4. 默认 Reducer 是什么行为？`Annotated[list, operator.add]` 和 `add_messages` 有什么区别？
5. 条件边和 `Command` 各适合什么场景？
6. Checkpointer 和 `thread_id` 如何实现会话记忆？生产环境为什么不能用 InMemorySaver？
7. 手写工具调用图需要几个节点、几条边？`tools_condition` 做了什么？
8. `create_agent` 的 `model / tools / system_prompt / middleware / checkpointer / state_schema` 分别对应底层的什么？
9. `interrupt` 如何实现人工审批？恢复时为什么必须同一个 `thread_id`？`Command(resume=...)` 的值去哪了？
10. `Send` 和普通条件边有什么区别？Orchestrator-Worker 的结果如何合并、顺序如何保证？
11. Evaluator-Optimizer 如何避免无限循环？
12. 子图直接嵌入和包装调用有什么区别？父图 State 和子图 State 如何映射？

---

## 10. 一句话总结

> **LangGraph 把 Agent 从“一个黑盒循环”变成“一张有状态、可中断、可恢复、可并行、可嵌套的图”；State 是共享白板，Node 是加工步骤，Edge 是路由规则，Checkpointer 是存档点。**
