# 08 API 速查

> 考前一页纸 / 写代码时快速复制。所有 API Key 均从 `.env` 读取，示例默认模型为 `deepseek-chat`。

---

## 0. 环境

```python
from dotenv import load_dotenv
import os

load_dotenv()
```

```bash
# .env（不要提交到 Git）
DEEPSEEK_API_KEY=sk-xxxx
DASHSCOPE_API_KEY=sk-xxxx
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
TAVILY_API_KEY=tvly-xxxx
MINERU_TOKEN=xxxx
LANGSMITH_API_KEY=lsv2_xxxx
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=agent-notes
```

---

## 1. OpenAI 原生调用

```python
from openai import OpenAI

client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")
resp = client.chat.completions.create(
    model="deepseek-chat",
    messages=[
        {"role": "system", "content": "你是一个简洁的助手。"},
        {"role": "user", "content": "你好"},
    ],
    temperature=0.7,
)
print(resp.choices[0].message.content)
```

---

## 2. LangChain 模型

```python
from langchain.chat_models import init_chat_model

# 官方支持的模型
model = init_chat_model("deepseek-chat")

# OpenAI 兼容的自定义供应商
model = init_chat_model(
    model="qwen-max",
    model_provider="openai",
    base_url=os.getenv("DASHSCOPE_BASE_URL"),
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    temperature=0.3,
    max_tokens=1024,
    extra_body={"thinking": {"type": "disabled"}},
)

model.invoke("你好")
for chunk in model.stream("讲个笑话"):
    print(chunk.content, end="")
```

```python
from langchain.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage

messages = [
    SystemMessage(content="你是一个简洁的助手。"),
    HumanMessage(content="你好"),
]
```

多模态：

```python
HumanMessage(content=[
    {"type": "text", "text": "这是什么？"},
    {"type": "image", "url": "https://example.com/a.jpg"},
])
```

---

## 3. 工具与 Agent

```python
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.messages import HumanMessage

@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气。city 是城市中文名。"""
    return {"北京": "晴 25 度", "杭州": "小雨 22 度"}.get(city, "未知")

agent = create_agent(
    model="deepseek-chat",
    tools=[get_weather],
    system_prompt="你是一个天气助手。",
)

resp = agent.invoke({"messages": [HumanMessage("杭州天气如何？")]})
print(resp["messages"][-1].text)
```

Pydantic 参数：

```python
from pydantic import BaseModel, Field
from typing import Literal

class WeatherInput(BaseModel):
    location: str = Field(description="城市名")
    units: Literal["celsius", "fahrenheit"] = Field(default="celsius")

@tool(args_schema=WeatherInput)
def get_weather(location: str, units: str = "celsius") -> str:
    """查询天气。"""
    ...
```

流式：

```python
for chunk, metadata in agent.stream(
    {"messages": [HumanMessage("你好")]},
    stream_mode="messages",
):
    if chunk.content:
        print(chunk.content, end="", flush=True)
```

结构化输出：

```python
from pydantic import BaseModel, Field

class AnswerInfo(BaseModel):
    answer: str = Field(description="最终回答")
    reference: list[str] = Field(description="引用来源")

agent = create_agent(model="deepseek-chat", response_format=AnswerInfo)
resp = agent.invoke({"messages": [HumanMessage("……")]})
print(resp["structured_response"])
```

---

## 4. 记忆 / Checkpointer

```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

agent = create_agent("deepseek-chat", checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "thread-1"}}
agent.invoke({"messages": [HumanMessage("你好，我叫小明")]}, config)
agent.invoke({"messages": [HumanMessage("我叫什么？")]}, config)

# SQLite 持久化
conn = sqlite3.connect("checkpoint.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)
checkpointer.setup()

# 读历史
cp = checkpointer.get({"configurable": {"thread_id": "thread-1"}})
msgs = cp["channel_values"]["messages"]
# 清空
checkpointer.delete_thread("thread-1")
```

摘要：

```python
from langchain.agents.middleware import SummarizationMiddleware

middleware = SummarizationMiddleware(
    model="deepseek-chat",
    trigger=("messages", 6),
    keep=("messages", 1),
)
agent = create_agent("deepseek-chat", middleware=[middleware], checkpointer=InMemorySaver())
```

---

## 5. Runtime：Context / State / Store

```python
from dataclasses import dataclass
from langchain.tools import tool, ToolRuntime
from langchain.agents import create_agent, AgentState
from langchain.messages import ToolMessage
from langgraph.types import Command
from langgraph.store.memory import InMemoryStore

@dataclass(frozen=True)
class UserContext:
    user_id: str
    tenant_id: str

# Context
@tool
def get_profile(runtime: ToolRuntime[UserContext]) -> str:
    """查询当前用户资料。"""
    return f"{runtime.context.tenant_id}/{runtime.context.user_id}"

# State
class CustomState(AgentState):
    model_call_count: int

@tool
def count_call(runtime: ToolRuntime) -> Command:
    """计数一次。"""
    return Command(update={
        "model_call_count": runtime.state.get("model_call_count", 0) + 1,
        "messages": [ToolMessage("ok", tool_call_id=runtime.tool_call_id)],
    })

# Store
store = InMemoryStore()
@tool
def save_pref(value: str, runtime: ToolRuntime[UserContext]) -> str:
    """保存用户偏好。"""
    ns = ("app", runtime.context.tenant_id, runtime.context.user_id)
    runtime.store.put(ns, "pref", {"value": value})
    return "saved"

agent = create_agent(
    "deepseek-chat",
    tools=[get_profile, count_call, save_pref],
    context_schema=UserContext,
    state_schema=CustomState,
    store=store,
    checkpointer=InMemorySaver(),
)

agent.invoke(
    {"messages": [{"role": "user", "content": "你好"}]},
    context=UserContext(user_id="u001", tenant_id="school_a"),
    config={"configurable": {"thread_id": "t1"}},
)
```

---

## 6. Middleware

```python
from langchain.agents.middleware import (
    PIIMiddleware,
    ModelFallbackMiddleware,
    HumanInTheLoopMiddleware,
    after_model,
    wrap_model_call,
    AgentMiddleware,
    hook_config,
    ModelRequest,
    ModelResponse,
)

# PII
pii = PIIMiddleware("email", strategy="redact", apply_to_input=False, apply_to_output=True)

# Fallback
fb = ModelFallbackMiddleware("primary-model", "backup-model")

# HITL
hitl = HumanInTheLoopMiddleware(interrupt_on={
    "send_email": {"description": "请确认邮件内容", "allowed_decisions": ["approve", "reject", "edit"]}
})
agent = create_agent("deepseek-chat", tools=[send_email], middleware=[hitl], checkpointer=InMemorySaver())

# 后续恢复
from langgraph.types import Command
agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)

# 自定义 after_model
@after_model
def counter(state, runtime):
    return {"model_call_count": state.get("model_call_count", 0) + 1}

# 自定义 wrap_model_call（重试）
@wrap_model_call
def retry(request: ModelRequest, handler):
    for i in range(3):
        try:
            return handler(request)
        except Exception:
            if i == 2:
                raise

# 动态修改请求
@wrap_model_call
def dynamic(request: ModelRequest, handler):
    thinking = request.runtime.context.thinking
    modified = request.override(model_settings={"extra_body": {"thinking": {"type": "enabled" if thinking else "disabled"}}})
    return handler(modified)
```

---

## 7. MCP

```python
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent

client = MultiServerMCPClient({
    "time": {
        "transport": "stdio",
        "command": "uvx",
        "args": ["mcp-server-time", "--local-timezone=Asia/Shanghai"],
    },
    "remote": {
        "transport": "http",
        "url": "https://example.com/mcp",
    },
})
tools = await client.get_tools()
agent = create_agent("deepseek-chat", tools=tools)
```

自定义 MCP Server（`math_mcp_server.py`）：

```python
from fastmcp import FastMCP

mcp = FastMCP("Math")

@mcp.tool()
def add(a: float, b: float) -> float:
    """Add two numbers"""
    return a + b

if __name__ == "__main__":
    mcp.run(transport="stdio")
```

```python
client = MultiServerMCPClient({
    "math": {"transport": "stdio", "command": "python", "args": ["math_mcp_server.py"]}
})
tools = await client.get_tools()
```

---

## 8. RAG

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore

# 切分
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500, chunk_overlap=80, separators=["\n\n", "\n", "。", ".", ","]
)
chunks = splitter.split_text(text)

md_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "H1"), ("##", "H2"), ("###", "H3")],
    strip_headers=False,
)
docs = md_splitter.split_text(markdown_text)   # list[Document]

# 向量化 + 向量库
embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b", dimensions=1024)
vs = InMemoryVectorStore(embeddings)
vs.add_documents(docs)
results = vs.similarity_search_with_score("用户问题", k=3)
vs.delete(["doc_1"])
```

2-Step RAG：

```python
from langchain.agents.middleware import dynamic_prompt, ModelRequest

@dynamic_prompt
def rag_prompt(request: ModelRequest):
    q = request.state["messages"][-1].text
    docs = vs.similarity_search(q, k=2)
    context = "\n\n".join(d.page_content for d in docs)
    return f"根据以下资料回答，资料不足就说不知道：\n{context}"
```

Agentic RAG：

```python
from langchain.tools import tool

@tool
def retrieve_docs(query: str) -> str:
    """检索知识库，获取与问题相关的片段。"""
    return "\n".join(d.page_content for d in vs.similarity_search(query, k=3))

agent = create_agent("deepseek-chat", tools=[retrieve_docs], system_prompt="回答前必须先检索资料。")
```

Milvus（LangChain）：

```python
from langchain_milvus import Milvus, BM25BuiltInFunction

vectorstore = Milvus(
    embeddings,
    collection_name="my_collection",
    builtin_function=BM25BuiltInFunction(analyzer_params={"type": "chinese"}),
    vector_field=["dense", "sparse"],
    connection_args={"uri": "http://localhost:19530"},
    drop_old=False,
)
vectorstore.add_documents(docs)

vectorstore.similarity_search_with_score(
    query="问题", ranker_type="weighted", ranker_params={"weights": [0.4, 0.6]}
)
vectorstore.similarity_search_with_score(
    query="问题", ranker_type="rrf", ranker_params={"k": 60}, expr="h2 like '%标题%'"
)
```

Milvus（pymilvus 混合检索）：

```python
from pymilvus import AnnSearchRequest, WeightedRanker, RRFRanker

reqs = [
    AnnSearchRequest(data=[query], anns_field="dense", param={}, limit=3),
    AnnSearchRequest(data=[query], anns_field="sparse", param={}, limit=3),
]
res = client.hybrid_search(
    collection_name=collection_name,
    reqs=reqs,
    ranker=WeightedRanker(0.6, 0.4),  # 或 RRFRanker()
    limit=2,
    output_fields=["content", "h2"],
)
```

---

## 9. LangGraph

```python
from typing import TypedDict, Annotated, Literal
from operator import add
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.types import Command, Send, interrupt
from langgraph.checkpoint.memory import InMemorySaver

class State(TypedDict):
    value: str
    items: Annotated[list[str], add]

def node_a(state: State):
    return {"value": "a", "items": ["a"]}

def route(state: State) -> Literal["node_b", "__end__"]:
    return "node_b"

def node_b(state: State):
    return {"value": "b"}

builder = StateGraph(State)
builder.add_node("a", node_a)
builder.add_node("b", node_b)
builder.add_edge(START, "a")
builder.add_conditional_edges("a", route)
builder.add_edge("b", END)

graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "t1"}}
result = graph.invoke({"value": "", "items": []}, config)
```

Command：

```python
def node(state) -> Command[Literal["success", "fail"]]:
    return Command(update={"score": 80}, goto="success")
```

Send（动态并行）：

```python
def assign(state):
    return [Send("worker", {"section": s}) for s in state["sections"]]

builder.add_conditional_edges("orchestrator", assign, ["worker"])
```

Interrupt / HITL：

```python
def review(state):
    decision = interrupt({"question": "是否继续？", "report": state["report"]})
    return {"approved": bool(decision.get("approved", False))}

graph = builder.compile(checkpointer=InMemorySaver())
result = graph.invoke({...}, config)
print(result["__interrupt__"])
graph.invoke(Command(resume={"approved": True}), config)
```

手写工具调用图：

```python
from langgraph.prebuilt import ToolNode, tools_condition

model_with_tools = model.bind_tools(tools)

def llm_node(state: MessagesState):
    return {"messages": [model_with_tools.invoke(state["messages"])]}

builder = StateGraph(MessagesState)
builder.add_node("llm", llm_node)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "llm")
builder.add_conditional_edges("llm", tools_condition)
builder.add_edge("tools", "llm")
graph = builder.compile()
```

Subgraph：

```python
builder.add_node("weather", compiled_subgraph)            # 直接嵌入
# 或在普通节点里：result = compiled_subgraph.invoke(...)  # 包装调用
```

---

## 10. 常用依赖速查

| 功能 | 包 |
| :--- | :--- |
| LangChain 核心 / Agent | `langchain`、`langchain-core` |
| DeepSeek / OpenAI / Anthropic | `langchain-deepseek`、`langchain-openai`、`langchain-anthropic` |
| LangGraph / Checkpointer | `langgraph`、`langgraph-checkpoint-sqlite` |
| 社区集成 | `langchain-community` |
| 文本切分 | `langchain-text-splitters` |
| Ollama Embeddings | `langchain-ollama` |
| Milvus | `langchain-milvus`、`pymilvus` |
| MCP | `langchain-mcp-adapters`、`fastmcp` |
| 搜索 | `langchain-tavily` |
| 文档解析 | `pypdf`、`mineru-open-sdk`、`langchain-mineru` |
| Web 服务 | `fastapi`、`uvicorn`、`python-multipart` |
| 环境变量 | `python-dotenv` |
| 评测 / 观测 | `ragas`、`langsmith` |
