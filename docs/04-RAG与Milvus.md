# 04 RAG 与 Milvus

> 目标：理解 RAG 的离线/在线两个阶段，掌握文档加载、切分、Embedding、向量库、检索增强；掌握 Milvus 的稠密/稀疏/混合检索与重排。

---

## 1. 为什么需要 RAG

LLM 的局限：

- **知识局限性**：训练数据里没有的内容（例如某保险公司的最新条款），模型不知道；
- **时间局限性**：训练数据有截止时间，无法回答实时问题；
- 强行回答会**幻觉**——一本正经地编造。

最直接的想法是“把整个知识库塞进提示词”，但：

- 知识库可能达到 GB 级，远超模型上下文窗口；
- 就算塞得下，每次请求都带 1M token 也非常贵、非常慢；
- 长上下文还容易“中间遗忘”。

所以 RAG 的思路是：

1. 把大知识库**切分**成小块（chunk）；
2. 用户提问时，只找出与问题**相关**的少量片段；
3. 把这些片段拼进提示词，**增强**模型生成。

RAG = **Retrieval（检索）+ Augmented（增强）+ Generation（生成）**。

---

## 2. RAG 全流程

```mermaid
flowchart LR
    subgraph Offline["离线阶段：构建知识库"]
        A[原始文档<br/>PDF/Word/HTML/Markdown/...] --> B[文档加载<br/>Document Loaders]
        B --> C[文本切分<br/>Text Splitters]
        C --> D[向量化<br/>Embeddings]
        D --> E[(向量数据库<br/>Vector Store)]
    end

    subgraph Online["在线阶段：检索与生成"]
        Q[用户提问] --> QE[问题向量化<br/>同一个 Embedding 模型]
        QE --> R[知识召回<br/>Top-K 相似片段]
        E --> R
        R --> P[组装提示词<br/>问题 + 检索片段]
        P --> L[调用 LLM]
        L --> Ans[最终回答]
    end
```

| 阶段 | 步骤 | LangChain 组件 |
| :--- | :--- | :--- |
| 离线 | 知识加载 | Document Loader |
| 离线 | 知识切分 | Text Splitter |
| 离线 | 向量化 | Embeddings |
| 离线 | 存储向量 | VectorStore |
| 在线 | 问题向量化 | Embeddings（必须与离线同一个模型） |
| 在线 | 知识召回 | VectorStore / Retriever |
| 在线 | 生成回答 | ChatModel + Prompt |

---

## 3. 文档加载（Document Loaders）

真实业务中的文档有 PDF、Word、Text、CSV、HTML 等，PDF 里还可能有扫描件、复杂表格、公式、分栏。RAG 更适合处理纯文本，所以第一步是把各种来源统一变成文本。

### 3.1 Document 与 BaseLoader

所有加载器都继承 `BaseLoader`，常用方法 `load()` 返回 `list[Document]`。`Document` 有两个核心字段：

- `page_content`：文档内容；
- `metadata`：元数据（来源、页码、标题层级等）。

```python
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader(
    file_path="resources/sample.pdf",
    mode="single",   # single：整个文件作为一个 Document；page：每页一个 Document
)
docs = loader.load()
for doc in docs:
    print(doc.metadata)
    print(doc.page_content)
```

> `langchain-community` 已不再被官方重点维护，这里只做演示。新项目优先考虑官方独立包或 MinerU / Docling。

### 3.2 复杂 PDF：MinerU / Docling / Marker / Unstructured

PyPDF 对简单 PDF 够用，但遇到复杂排版、表格、公式、扫描件时格式会非常乱。常见专业工具：

| 工具 | 开发方 | 协议 | 特点 |
| :--- | :--- | :--- | :--- |
| **MinerU** | 上海 AI 实验室 | Apache-2.0 | 中文和复杂文档解析强；公式、表格、多栏、OCR 都好；推荐 |
| **Docling** | IBM / Linux 基金会 | MIT | 多格式、多栏阅读顺序恢复强，与 LangChain 集成好 |
| **Marker** | 个人 / 商业支持 | GPL-3.0 / 商业授权 | PDF/图片转 Markdown，速度快；商用注意协议 |
| **Unstructured** | Unstructured Inc. | Apache-2.0（核心） | 格式覆盖极广，管道生态成熟 |

MinerU 的公共 API 每天有一定免费额度（具体以官网为准），也有桌面客户端、SDK、CLI、MCP、LangChain 集成。

**官方 SDK**（`pip install mineru-open-sdk`）：

```python
import os
from dotenv import load_dotenv
from mineru import MinerU

load_dotenv()
client = MinerU(token=os.getenv("MINERU_TOKEN"))

# 轻量级模式（flash_extract）
result = client.flash_extract("resources/sample.pdf")
print(result.markdown)

# 精准解析模式（extract）
result = client.extract("resources/sample.pdf")
print(result.markdown)
result.save_all("resources/output")

# 扫描件：开启 OCR
result = client.extract("resources/small_ocr.pdf", ocr=True)
```

**LangChain 集成**（`pip install langchain-mineru`）：

```python
# 需在 .env 中配置 MINERU_TOKEN
from langchain_mineru import MinerULoader

loader = MinerULoader(
    source=r"resources/sample.pdf",
    mode="precision",   # 精准模式（走正式 API）
)
docs = loader.load()    # 直接得到 list[Document]

# 扫描件：开启 OCR
loader = MinerULoader(source=r"resources/small_ocr.pdf", mode="precision", ocr=True)
docs = loader.load()
```

MinerU 输出通常是带标题层级的 Markdown，很适合后续做**结构感知切分**。

---

## 4. 文本切分（Text Splitters）

### 4.1 切分的矛盾

- chunk **太大**：包含无关信息，向量语义不精准，检索精度下降；
- chunk **太小**：上下文丢失，语义不完整，模型拿不到回答所需的信息。

所以切分的核心目标是：**让一个 chunk 是一个相对完整的语义单元**，同时保留标题/来源等元数据。

### 4.2 常见策略

| 策略 | 核心原理 | 优点 | 缺点 | 适用 |
| :--- | :--- | :--- | :--- | :--- |
| 固定长度 | 按字符数/token 数切 | 实现简单、快、可预测 | 容易在句子中间截断 | 日志、代码；作为基线 |
| 递归切分 | 按分隔符优先级递归切 | 尊重结构，通用首选 | 对无分隔符文本效果下降 | 大多数规范文档 |
| 结构感知 | 按 Markdown 标题、HTML 标签、JSON 字段切 | 天然符合文档逻辑，能带标题元数据 | 需要格式良好的文档 | Markdown、网页 |
| 语义切分 | 相邻句子 embedding 相似度低于阈值时切 | 语义连贯性最好 | 计算成本高，依赖模型 | 论文、法律文件 |
| 滑动窗口 | 固定窗口 + 高 overlap | 保留上下文连续性 | 冗余多，存储/计算开销大 | 可与其他策略结合 |

### 4.3 LangChain `TextSplitter` 接口

常用方法：

- `split_text(text)`：接收字符串，返回 `list[str]`；
- `split_documents(docs)`：接收 `list[Document]`，返回切分后的 `list[Document]`。

#### CharacterTextSplitter（固定长度）

```python
from langchain_text_splitters import CharacterTextSplitter

splitter = CharacterTextSplitter(
    separator="",        # 空字符串：任意位置都可分隔；也可以设为 "\n\n"
    chunk_size=200,      # 每块最大长度
    chunk_overlap=40,    # 相邻块重叠长度
)
chunks = splitter.split_text(doc)
```

按 token 切分：使用 `from_tiktoken_encoder` 或传入 `length_function`（如 tiktoken 编码长度），能更精确地控制发送给模型的 token 数。

#### RecursiveCharacterTextSplitter（推荐通用）

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=40,
    separators=["\n\n", "\n", "。", ".", ","],  # 优先级从高到低
)
chunks = splitter.split_text(doc)
```

递归流程：

1. 用优先级最高的分隔符（如 `\n\n`）切；
2. 长度 ≤ `chunk_size` 的块保留；
3. 超大的块换下一个分隔符（如 `\n`）继续切；
4. 递归直到所有块都 ≤ `chunk_size`；
5. 最后一级（通常是空字符串）按字符硬截断。

关键参数：

| 参数 | 作用 | 常见建议 |
| :--- | :--- | :--- |
| `chunk_size` | 目标块大小（字符或 token） | 200~1000，按文档和模型调 |
| `chunk_overlap` | 相邻块重叠 | `chunk_size` 的 10%~20% |
| `separators` | 分隔符优先级 | 中文文档加上 `。`、`！`、`？` 等 |
| `length_function` | 长度计算方式 | 默认 `len`，也可用 tiktoken |

#### 结构感知：MarkdownHeaderTextSplitter

```python
from langchain_text_splitters import MarkdownHeaderTextSplitter

splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[
        ("#", "H1"),
        ("##", "H2"),
        ("###", "H3"),
    ],
    strip_headers=False,   # 不去除正文中的标题行
)
docs = splitter.split_text(doc)   # 注意：返回 list[Document]，不是 list[str]

for i, d in enumerate(docs, start=1):
    d.id = f"doc_{i}"
    print(d.metadata)     # 会带上 H1/H2/H3 层级信息
```

注意点：

- 它没有实现 `TextSplitter` 的全部接口，只有 `split_text`；
- 输入是字符串，返回值一定是 `list[Document]`；
- 标题层级会进入 `metadata`，后续可以用于过滤、引用和拼接上下文。

其他结构感知切分器：`HTMLHeaderTextSplitter`、`RecursiveJsonSplitter`、`RecursiveCharacterTextSplitter.from_language(...)`（按代码语言切）。

### 4.4 实践建议

- **没有万能切分器**：根据文档结构和问题类型选择；
- 使用 MinerU 这类工具得到 Markdown 后：优先按 Markdown 标题切；超大块再用递归字符切，并保留标题到每个分块；
- 参数起步：`chunk_size` 200~1000，`chunk_overlap` 10%~20%，检索 `k` 3~10，用评测集调。

---

## 5. 向量化（Embeddings）

Embedding 把文本转成高维向量；语义相近的文本在向量空间中距离更近。

### 5.1 常见模型

| 模型 | 维度 | 最大长度 | 特点 |
| :--- | :--- | :--- | :--- |
| Qwen3-Embedding-0.6B | 1024 | 32K | 小模型里效果和性价比好，支持 MRL 维度压缩 |
| BGE-M3 | 1024 | 8K | 支持稠密 + 稀疏 + 多向量混合检索，MIT 协议 |
| all-MiniLM-L6-v2 | 384 | 512 | 极小、快，英文为主 |
| Qwen3-Embedding-8B | 4096 | 32K | 效果更强的开源大模型 |
| text-embedding-3-large | 3072 | 8K | OpenAI 商业模型 |

选型看：语言、维度、最大输入长度、领域效果、是否要稀疏/多向量、成本与部署方式。

### 5.2 LangChain 统一接口

所有 Embeddings 都有两个核心方法：

- `embed_query(text)`：问题向量化，返回一个 `list[float]`；
- `embed_documents(texts)`：文档批量向量化，返回 `list[list[float]]`。

**Ollama 本地部署**（需先启动 Ollama 服务）：

```bash
ollama pull qwen3-embedding:0.6b
pip install langchain-ollama
```

```python
from langchain_ollama import OllamaEmbeddings

embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b",
    dimensions=1024,   # 可选：指定维度，节省存储
)
vector = embeddings.embed_query("我爱工作")
```

**阿里云 DashScope**：

```python
# pip install langchain-community dashscope
from langchain_community.embeddings import DashScopeEmbeddings

# 会自动从环境变量读取 DASHSCOPE_API_KEY
embeddings = DashScopeEmbeddings(
    model="text-embedding-v4",   # 或 text-embedding-v3
)
```

> **建库和查询必须使用同一个 Embedding 模型/版本**，否则向量空间不一致，检索会完全失效。

---

## 6. VectorStore（向量数据库）

LangChain 的 `VectorStore` 把“向量模型 + 向量数据库”合在一起：

- 添加文档时自动把文档向量化并写入数据库；
- 检索时自动把问题向量化，再去数据库搜索。

常见实现：

| 向量库 | 特点 | 适用 |
| :--- | :--- | :--- |
| `InMemoryVectorStore` | 纯内存、零配置 | 学习、测试 |
| Chroma | 轻量、可持久化 | 中小规模 |
| FAISS | 高性能、支持 GPU | 大规模检索 |
| Milvus / Zilliz Cloud | 企业级、分布式、混合检索 | 生产环境 |

### 6.1 基本用法（InMemoryVectorStore）

```python
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings

embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b", dimensions=1024)
vector_store = InMemoryVectorStore(embeddings)

# 添加文档（会自动向量化）
ids = vector_store.add_documents(documents)

# 删除文档（按 id）
vector_store.delete(["doc_1", "doc_2"])

# 相似度检索：返回 list[Document]
docs = vector_store.similarity_search(query="论语中教育的目的是什么", k=3)

# 带分数检索：返回 list[tuple[Document, float]]
results = vector_store.similarity_search_with_score(query="……", k=3)
for doc, score in results:
    print(score, doc.page_content)
```

常用检索参数：

- `query`：用户问题；
- `k`：返回文档数量，默认 4；
- `score_threshold`：最低分阈值（不是所有向量库都支持）；
- `filter`：按 `metadata` 过滤（例如只检索某个章节/租户）。

---

## 7. RAG 架构：2-Step 与 Agentic RAG

```mermaid
flowchart LR
    subgraph TwoStep["2-Step RAG：每次都检索"]
        Q1[用户提问] --> R1[检索知识片段] --> P1[增强提示词] --> L1[调用模型] --> A1[回答]
    end

    subgraph Agentic["Agentic RAG：Agent 自主决定"]
        Q2[用户提问] --> L2[LLM 判断]
        L2 -->|需要| T2[调用检索工具]
        T2 --> L2
        L2 -->|够了/不需要| A2[回答]
    end
```

| 架构 | 介绍 | 可控性 | 扩展性 | 延迟 | 场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **2-Step RAG** | 每次调模型前都检索 | 高 | 低 | 快 | FAQ、文档问答机器人 |
| **Agentic RAG** | LLM 自主决定何时检索、检索什么、是否继续 | 低 | 高 | 可变 | 工具很多的研究助手 |
| **Hybrid** | 结合两者 + 答案验证 | 中 | 中 | 可变 | 对质量要求高的领域 |

### 7.1 2-Step RAG：`@dynamic_prompt` 中间件

思路：在 Agent 调模型前，用中间件动态把检索到的知识拼进 system prompt。

```python
from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt, ModelRequest
from langchain.chat_models import init_chat_model
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain.messages import HumanMessage

# 1. 准备知识库（示例：按 Markdown 标题切分）
with open("./resources/评估.md", "r", encoding="utf-8") as f:
    doc = f.read()

markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "H1"), ("##", "H2"), ("###", "H3")],
    strip_headers=False,
)
documents = markdown_splitter.split_text(doc)

embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b", dimensions=1024)
vector_store = InMemoryVectorStore(embeddings)
vector_store.add_documents(documents)

# 2. 动态提示词中间件：每次调模型前检索
@dynamic_prompt
def rag_prompt(request: ModelRequest):
    user_input = request.state["messages"][-1].text
    docs = vector_store.similarity_search(user_input, k=2)
    context = "\n\n".join(d.page_content for d in docs)
    return f"""
你是一个教资考试专家。请根据下面的上下文回答用户问题，不能自己编造答案，答案要简短，直接引用原文。
Context:
{context}
"""

# 3. 创建 Agent
model = init_chat_model("deepseek-chat")
agent = create_agent(model, middleware=[rag_prompt])

response = agent.invoke({"messages": [HumanMessage("论语中教育的目的是什么？")]})
print(response["messages"][-1].text)
```

问题：即使问候“你好”，也会检索大量文档，浪费时间和 token。于是有了 Agentic RAG。

### 7.2 Agentic RAG：把检索做成工具

```python
from langchain.tools import tool
from langchain.messages import HumanMessage

@tool
def retrieve_docs(query: str):
    """检索知识库，获取与用户提问相关的知识片段。"""
    documents = vector_store.similarity_search(query, k=3)
    return "\n".join(d.page_content for d in documents)

agent = create_agent(
    model="deepseek-chat",
    tools=[retrieve_docs],
    system_prompt=(
        "你是一个教资考试专家。回答与教资相关的问题时，必须调用工具检索文档，"
        "根据文档回答，不能自己编造答案。答案要简短，直接引用原文。"
    ),
)

response = agent.invoke({"messages": [HumanMessage("论语中教育的目的是什么？")]})
```

优点：

- 只在需要时检索；问候、跟进、简单问题直接回答；
- LLM 可以根据上下文生成更合适的查询词；
- 可以多次检索、多轮迭代。

缺点：

- 需要额外的 LLM 调用（生成查询 + 生成最终回答）；
- 可能该检索时跳过，或不必要时多发检索；
- 延迟和成本更高、不确定性更大。

---

## 8. Milvus 向量数据库

### 8.1 认识 Milvus

- 由 Zilliz 开发的开源向量数据库，Apache 2.0 协议；
- 三种部署模式：
  - **Milvus Lite**：Python 库，适合 Notebook 原型，但**不支持 Windows**；
  - **Milvus Standalone**：单机 Docker Compose，常配合 `deploy` 目录；
  - **Milvus Distributed**：Kubernetes 集群，面向百亿级向量；
- Web 控制台 **Attu**，默认端口 3000；
- 课程里也用 **Zilliz Cloud**（托管版 Milvus）做演示。

### 8.2 核心概念（与 MySQL 类比）

| Milvus | MySQL | 含义 |
| :--- | :--- | :--- |
| Collection | Table | 一组结构相同的数据集合 |
| Field | Column | 数据的某个属性（文本、向量、标量） |
| Entity | Row | Collection 中的一条完整数据 |
| Schema | 表结构 | 定义字段、类型和属性 |
| Index | 索引 | 加速检索（稠密/稀疏/标量各有不同索引） |

常见字段类型：

- `VARCHAR`：需要 `max_length`；
- `INT32` / `INT64`：标量；
- `ARRAY`：需要 `element_type`、`max_capacity`；
- 向量：`FLOAT_VECTOR`（稠密，需要 `dim`）、`SPARSE_FLOAT_VECTOR`（稀疏）。

Schema 常见属性：`field_name`、`datatype`、`description`、`is_primary`、`auto_id`、`max_length`、`dim`、`element_type`、`max_capacity`。

### 8.3 稠密向量 vs 稀疏向量

| | 稠密向量（Dense） | 稀疏向量（Sparse） |
| :--- | :--- | :--- |
| 形式 | 固定维度，大多数位置有非零值 | 高维词表，只有少量位置非零，记录 `{词索引: 权重}` |
| 擅长 | **语义**相似（换了说法、写错字也能搜到） | **关键词/专有名词/编号**精确匹配 |
| 例子 | “什么情况下保险不能赔？” ≈ “免责声明” | “甲状腺髓样癌” vs “甲状腺乳头状癌” |
| 生成方式 | Embedding 模型（Bi-Encoder） | BM25、TF-IDF（统计式）；BGE-M3、SPLADE（学习式） |
| Milvus 索引 | `AUTOINDEX`、`HNSW`、`IVF_FLAT` | `SPARSE_INVERTED_INDEX` |

实际检索可以配合使用：先用标量字段过滤缩小范围，再稠密匹配语义、稀疏匹配关键词。两者不是替代关系，而是**互补**关系。

### 8.4 Collection 与 Schema 示例

使用 `pymilvus.MilvusClient` 创建包含稠密、稀疏、标量字段的 Collection：

```python
from pymilvus import MilvusClient, DataType, Function, FunctionType

client = MilvusClient(uri="http://localhost:19530")
collection_name = "my_collection"

schema = client.create_schema(auto_id=False, enable_dynamic_field=False)

# 主键
schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
# 稠密向量
schema.add_field(field_name="dense", datatype=DataType.FLOAT_VECTOR, dim=1024)
# 稀疏向量
schema.add_field(field_name="sparse", datatype=DataType.SPARSE_FLOAT_VECTOR)
# 标量字段（用于过滤）
schema.add_field(field_name="h2", datatype=DataType.VARCHAR, max_length=128)
# 原始文本，开启分词器，供 BM25 自动生成稀疏向量
schema.add_field(
    field_name="content",
    datatype=DataType.VARCHAR,
    max_length=2048,
    enable_analyzer=True,
    analyzer_params={"type": "chinese"},
)

# BM25 函数：content -> sparse
schema.add_function(Function(
    name="text_bm25_emb",
    input_field_names=["content"],
    output_field_names=["sparse"],
    function_type=FunctionType.BM25,
))

# 文本 Embedding 函数：content -> dense（服务端调用 DashScope）
schema.add_function(Function(
    name="ali",
    function_type=FunctionType.TEXTEMBEDDING,
    input_field_names=["content"],
    output_field_names=["dense"],
    params={"provider": "dashscope", "model_name": "text-embedding-v3", "dim": "1024"},
))

index_params = client.prepare_index_params()
index_params.add_index(field_name="dense", index_type="AUTOINDEX", metric_type="COSINE")
index_params.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
index_params.add_index(field_name="h2", index_type="AUTOINDEX")

client.create_collection(
    collection_name=collection_name,
    schema=schema,
    index_params=index_params,
)
```

插入数据：

```python
data = [
    {"id": i, "h2": doc.metadata.get("h2"), "content": doc.page_content}
    for i, doc in enumerate(docs, start=1)
]
client.insert(collection_name, data)

# 按 id upsert / delete
client.upsert(collection_name, [data[0]])
client.delete(collection_name, [88])
```

> 如果不用服务端 Embedding Function，就需要自己在客户端用 `embeddings.embed_documents(...)` 算好向量，并显式写进 `dense` 字段。

### 8.5 检索（Search）

常用参数：

| 参数 | 说明 |
| :--- | :--- |
| `collection_name` | 目标集合 |
| `data` | 查询向量或查询文本（配合 Embedding Function 时可直接传文本） |
| `anns_field` | 用哪个向量字段检索：`dense` 或 `sparse` |
| `limit` | Top-K |
| `search_params` | `metric_type`（IP / L2 / COSINE）、`offset`、`radius` / `range_filter` 等 |
| `filter` | 标量过滤表达式，先过滤再做向量检索 |
| `output_fields` | 返回哪些字段 |
| `ids` | 用已有主键 ID 代替 `data`，与 `data` 互斥 |

> 注意：`limit + offset` 不能超过 16384；`metric_type` 必须与建索引时一致。

**稠密检索**（语义相似）：

```python
res = client.search(
    collection_name=collection_name,
    data=[query],          # 配合服务端 Embedding Function 可直接传文本
    anns_field="dense",
    limit=3,
    output_fields=["h2", "content"],
    filter="h2 like '%中外教育家%'",   # 可选：标量过滤
)
```

**稀疏检索**（关键词匹配）：

```python
res = client.search(
    collection_name=collection_name,
    data=[query],
    anns_field="sparse",
    limit=3,
    output_fields=["content", "h2"],
)
```

### 8.6 混合检索与融合

流程：**多路召回 → 融合重排**。

```python
from pymilvus import AnnSearchRequest, WeightedRanker, RRFRanker

dense_req = AnnSearchRequest(data=[query], anns_field="dense", param={}, limit=3)
sparse_req = AnnSearchRequest(data=[query], anns_field="sparse", param={}, limit=3)

res = client.hybrid_search(
    collection_name=collection_name,
    reqs=[dense_req, sparse_req],
    ranker=WeightedRanker(0.6, 0.4),   # 或 RRFRanker()
    limit=2,
    output_fields=["content", "h2"],
)
```

常见融合方式：

| 方式 | 原理 | 优点 | 缺点 |
| :--- | :--- | :--- | :--- |
| **加权融合（WeightedRanker）** | 先归一化各检索器分数，再按权重求和 | 简单，可调权重 | 不同检索器分数量纲不同，必须归一化 |
| **RRF（RRFRanker）** | `score(d) = Σ 1 / (k + rank_r(d))`，通常 k=60 | 只看排名、不用归一化、对离群值不敏感 | 忽略原始分数；靠后的文档不敏感；各源权重相同 |
| **Cross-Encoder 重排** | query 和 doc 一起送入模型打分 | 精度最高 | 慢，适合对 Top-N 精排，不适合全量 |

加权融合前常见归一化：Min-Max、Z-Score、Softmax；Milvus 的 `WeightedRanker` 内部会对分数做归一化（课程资料中提到 arctan 映射）。

### 8.7 Cross-Encoder 重排

- **Bi-Encoder**：query 和 doc 分别编码成向量再比相似度（稠密检索、稀疏检索都属于这类）——快，适合初筛。
- **Cross-Encoder**：query 和每个候选 doc 拼在一起送进模型打分——慢但准，适合精排。

常见 Reranker 模型：`bge-reranker-v2-m3`、`Qwen3-Reranker-4B`、`ms-marco-MiniLM-L6-v2`、`jina-reranker-v3` 等。

Milvus 中的两种用法：

- **服务端 Ranker Function**（自托管 Milvus 可配置；Zilliz Cloud 不支持 DashScope 作为内置 reranker）：

```python
from pymilvus import Function, FunctionType

ranker = Function(
    name="dashscope_semantic_ranker",
    input_field_names=["content"],
    function_type=FunctionType.RERANK,
    params={
        "reranker": "model",
        "provider": "ali",
        "model_name": "gte-rerank-v2",
        "queries": [query],
        "max_client_batch_size": 5,
    },
)
res = client.hybrid_search(..., ranker=ranker, ...)
```

- **客户端重排**（Zilliz Cloud 推荐）：先用混合检索召回候选，再在 Python 客户端调用 DashScope 的 `gte-rerank-v2` 对候选打分，按分数排序。

### 8.8 标量过滤

在向量检索前用 `filter` / `expr` 缩小范围：

```python
res = client.search(
    collection_name=collection_name,
    data=[query],
    anns_field="dense",
    limit=3,
    filter="h2 like '%代表人物%'",
    output_fields=["content", "h2"],
)
```

常见用于过滤的字段：租户 ID、文档类型、时间、权限、分类、标题层级。把常用过滤条件设计成标量字段并建索引（`INVERTED` / `BITMAP`）。

### 8.9 LangChain-Milvus

```python
from langchain_milvus import Milvus, BM25BuiltInFunction
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter

# 1. 文档切分
docs = MarkdownHeaderTextSplitter(
    [("#", "h1"), ("##", "h2"), ("###", "h3")], strip_headers=False
).split_text(doc_text)

# 2. 向量模型
embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b", dimensions=1024)

# 3. 创建 Milvus VectorStore（稠密 + 稀疏）
vectorstore = Milvus(
    embeddings,
    collection_name="langchain_collection",
    builtin_function=BM25BuiltInFunction(analyzer_params={"type": "chinese"}),
    vector_field=["dense", "sparse"],
    connection_args={"uri": "http://localhost:19530"},
    drop_old=True,   # 演示用：删除旧 collection；生产慎用
)

# 4. 写入
vectorstore.add_documents(docs)

# 5. 加权融合混合检索
result = vectorstore.similarity_search_with_score(
    query="给教师的建议是谁写的",
    ranker_type="weighted",
    ranker_params={"weights": [0.4, 0.6]},   # 顺序对应 vector_field: [dense, sparse]
)

# 6. RRF 融合
result = vectorstore.similarity_search_with_score(
    query="给教师的建议是谁写的",
    ranker_type="rrf",
    ranker_params={"k": 60},
)

# 7. 带标量过滤
result = vectorstore.similarity_search_with_score(
    query="给教师的建议是谁写的",
    ranker_type="rrf",
    ranker_params={"k": 60},
    expr="h3 like '%代表人物%'",
)
```

带 Cross-Encoder 的 LangChain-Milvus 重排：

```python
from pymilvus import Function, FunctionType

def create_cross_encoder_ranker(queries: list[str]):
    return Function(
        name="dashscope_semantic_ranker",
        input_field_names=["text"],
        function_type=FunctionType.RERANK,
        params={
            "reranker": "model",
            "provider": "ali",
            "model_name": "gte-rerank-v2",
            "queries": queries,
            "max_client_batch_size": 5,
        },
    )

result = vectorstore.similarity_search_with_score(
    query="给教师的建议是谁写的？",
    reranker=create_cross_encoder_ranker(["给教师的建议是谁写的？"]),
    expr="h3 like '%代表人物%'",
)
```

---

## 9. 检索评测与常见问题

### 9.1 评测指标

| 环节 | 指标 | 工具/方法 |
| :--- | :--- | :--- |
| 检索 | Recall@k、MRR、nDCG、命中率 | 自己写脚本 / Ranx |
| 生成 | Faithfulness（忠实度）、Answer Relevance、Context Precision/Recall | Ragas、TruLens、LLM-as-judge |
| 端到端 | 答案正确率、引用准确率、拒答准确率 | 人工标注 + LLM-as-judge |
| 线上 | 采纳率、追问率、P95 延迟、单次成本 | Langfuse / 自建看板 |

> 说明：课程目录里的 `resources/评估.md` 是作为切分示例的**教育学笔记语料**，不是 RAG 评测框架；真正做评测时建议单独建评测集并选择 Ragas 等工具。

### 9.2 常见失败点与排查

| 现象 | 可能原因 | 排查/改进 |
| :--- | :--- | :--- |
| 检索不到正确文档 | 解析乱、切分太碎/太大、embedding 不匹配、问题改写过少 | 检查召回率；调整 chunk、加 mixed 检索、查询改写 |
| 正确文档在但没排前面 | 只用稠密/只用稀疏、排序差 | 混合检索 + RRF / Cross-Encoder 重排 |
| 检索到了但模型没用 | 上下文太长被忽略、提示词约束弱 | 控制 Top-K、把关键片段放前面、要求引用原文 |
| 模型编造答案 | 召回缺失、提示词没要求“资料不足就说不知道” | 拒答策略、引用约束、评测回归 |
| 全部文档返回 | 分数尺度不合适、阈值没设 | 调整 `score_threshold`、检查 metric_type |
| 精确编号/专有名词搜不到 | 稠密检索不擅长精确词 | 加稀疏/BM25 检索，混合融合 |
| 引用不到来源 | chunk 没保留 metadata | 切分时保留标题/页码/文档 ID |

### 9.3 常见坑

- **Embedding 模型不一致**：建库和查询必须用同一个模型/版本；
- **chunk_overlap 太大**：检索结果大量重复，浪费上下文；
- **只做稠密检索**：产品型号、疾病名称、条款编号等精确词容易丢；
- **加权融合不归一化**：BM25 分数 0~10+、余弦 0~1，直接加权会被大尺度分数主导；
- **RRF 忽略顺序**：`operator.add` 收集的并行结果顺序不确定，需要按业务要求带 index 排序；
- **`drop_old=True` 用在生产**：会丢数据；
- **`limit + offset > 16384`**：Milvus 会拒绝。

---

## 10. 自测题

1. RAG 的离线阶段和在线阶段各包含哪些步骤？
2. 为什么知识库不能直接全部塞给模型？至少说三个原因。
3. chunk size 和 overlap 如何影响检索精度与语义完整度？
4. `RecursiveCharacterTextSplitter` 的递归切分流程是什么？
5. `MarkdownHeaderTextSplitter` 返回什么？如何保留标题信息？
6. 稠密向量和稀疏向量各擅长什么？为什么需要混合检索？
7. 加权融合前为什么必须归一化？RRF 为什么不用？
8. Bi-Encoder 和 Cross-Encoder 的区别是什么？各自在 RAG 的什么阶段使用？
9. 2-Step RAG 和 Agentic RAG 各自的优缺点？如何实现？
10. Milvus 的 Collection / Field / Entity / Schema / Index 对应 MySQL 的什么？
11. Milvus 的 `filter`、`anns_field`、`limit`、`output_fields` 分别是什么作用？
12. 如何用 LangChain-Milvus 做一次加权混合检索、RRF 检索和带过滤的检索？

---

## 11. 一句话总结

> **RAG 的本质是“先把知识切好、向量化、存起来；提问时只取最相关的几块，再让模型基于它们回答”。检索质量决定上限，生成约束决定下限。**
