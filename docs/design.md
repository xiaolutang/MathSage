# 高中数学 RAG 问答系统 - 系统设计文档

> 本文档详细描述系统的架构设计、模块划分、核心数据流和关键技术决策。

---

## 1. 系统概述

### 1.1 目标

构建一个面向高中数学教材的智能问答系统，支持：

- 基于教材内容的精准语义检索
- 数学公式（LaTeX）的正确解析与渲染
- 多轮对话与上下文记忆
- 答案溯源引用（定位到教材页码）
- SSE 流式输出，提升交互体验

### 1.2 目标用户

- 高中数学学习者：查询概念定义、定理推导、解题方法
- 教师：快速定位教材内容、辅助备课

### 1.3 系统边界

- **范围内**：高中数学教材（人教版 A 版）相关知识的问答
- **范围外**：非数学问题、超纲内容（Agent 通过 intent 节点过滤）

---

## 2. 架构设计

### 2.1 整体架构

系统采用前后端分离架构，通过 Docker Compose 编排部署：

```
[浏览器] <--> [Nginx (:80)] <--> [FastAPI (:8000)] <--> [LLM / Embedding / Reranker]
                                         |
                                    [ChromaDB + SQLite]
```

- **前端层**：React SPA，负责用户交互、Markdown/LaTeX 渲染、SSE 事件处理
- **网关层**：Nginx 反向代理，静态资源服务，SSE 流式代理
- **应用层**：FastAPI 异步 API，LangGraph Agent 编排
- **数据层**：ChromaDB（向量存储）、SQLite（会话持久化 + Agent Checkpoint）
- **外部服务**：LLM（glm-5.1）、多模态（glm-4v）、Embedding（text-embedding-v4）、Reranker（gte-rerank）

### 2.2 部署架构

```yaml
services:
  backend:
    build: ./backend
    ports: ["8000:8000"]
    volumes: ["./backend/data:/app/data"]
    healthcheck: /api/health

  frontend:
    build: ./frontend
    ports: ["80:80"]
    depends_on: backend (healthy)
```

- 后端数据目录 bind-mount，容器复用本地状态
- 前端多阶段构建（Node build -> Nginx serve）
- 健康检查确保前端启动时后端已就绪

---

## 3. 模块设计

### 3.1 数据入库模块（Ingestion Pipeline）

#### 3.1.1 PDF 解析：双通道策略

```
PDF 页面 --> [formula_detect.is_formula_heavy_page()]
                |
        +-------+--------+
        |                |
   文本页             公式密集页
        |                |
   PyMuPDF 提取     glm-4v 多模态 API
   char_map 清理    Markdown + LaTeX
   空白规范化
```

**设计决策**：数学教材包含大量公式（如积分符号、矩阵等），PyMuPDF 文本提取会导致公式乱码。通过 `is_formula_heavy_page()` 检测公式占比超过阈值的页面，改用多模态模型将整页转为结构化文本。

#### 3.1.2 文本分块：Parent-Child 双层策略

```
页面文本 --> [parse_sections()] --> 章节边界
                |
        [level=2 小节作为 Parent]
                |
        +-------+--------+
        |                |
   Parent Chunk      Child Chunks
   (完整小节)      (~512 token + 50 overlap)
```

**设计决策**：

- **Parent**：保留完整小节文本，为答案生成提供完整上下文
- **Child**：在小节内按 ~512 token 切割（以句子边界为切分点），50 token overlap，用于精确检索
- 检索时匹配 Child chunk，生成时利用 Parent chunk 的上下文
- 元数据包含 `parent_id` 关联，支持回溯

**Chunk 元数据结构**：

```json
{
  "book": "必修第一册",
  "chapter": "第一章 集合与函数概念",
  "section": "1.2 函数及其表示",
  "page": 52,
  "chunk_type": "child",
  "has_formula": true,
  "parent_id": "必修第一册::1.2::parent",
  "child_index": 0,
  "image_path": "/data/images/必修第一册/page_52.png"
}
```

#### 3.1.3 向量化与存储

```
Chunks --> [DashScope text-embedding-v4, 1024维] --> ChromaDB
```

- 使用 DashScope text-embedding-v4 生成 1024 维嵌入向量
- ChromaDB 本地持久化存储，cosine 相似度检索
- 幂等入库：重复入库先删除旧数据再重新插入
- Embedding 调用带指数退避重试（3 次，base backoff 1s）

#### 3.1.4 入库流水线编排

```
IngestionPipeline.ingest_book(book_name):
  1. 查找 PDF 文件
  2. MathPDFReader 读取（双通道解析）
  3. 提取页面图片到临时目录
  4. MathChunker Parent-Child 切割
  5. 为 chunk 元数据填充 image_path
  6. DashScope Embedding 向量化
  7. ChromaDB 存储（幂等：先删旧数据）
  8. 原子提交图片（同文件系统 rename）
```

**原子性保障**：图片提取到临时目录，向量存储成功后才通过 rename 原子提交。失败时回滚，旧图片保持不变。

### 3.2 检索模块（Retrieval）

#### 3.2.1 混合检索：Dense + BM25 + RRF 融合

```
用户查询
    |
    +--> [Dense 检索] ChromaDB cosine 相似度 top-20
    |         |
    +--> [BM25 检索] jieba 分词 + BM25 top-20
    |         |
    +--> [RRF 融合] score = Σ 1/(60 + rank_i)
              |
         融合结果 top-20
```

**RRF 融合公式**：

```
score(chunk) = Σ_{retrievers} 1/(k + rank_i)
```

其中 `k=60`，`rank_i` 从 1 开始。

**设计决策**：
- Dense 擅长语义相似度匹配（"什么是函数" 匹配 "函数的定义"）
- BM25 擅长关键词精确匹配（"等差数列通项公式" 精确命中）
- RRF 融合无需归一化，两个检索器结果天然互补

#### 3.2.2 DashScope Reranker 重排

```
融合结果 top-20 --> [gte-rerank] --> 语义重排 top-5
```

- 调用 DashScope TextReRank API（gte-rerank 模型）
- 返回 top-5 高质量片段，附带 relevance_score
- Fallback 策略：API 失败时返回输入前 5 个结果，标记 `_fallback: true`

### 3.3 Agent 模块（LangGraph）

#### 3.3.1 StateGraph 结构

```
START --> rewrite --> retrieve --> assess --(条件路由)--> intent --(条件路由)--> generate/reject --> END
```

**节点职责**：

| 节点 | 职责 | 输入 | 输出 |
|------|------|------|------|
| `rewrite` | 查询改写/优化，结合对话历史上下文 | original_query, messages | rewritten_query |
| `retrieve` | 混合检索 + Reranker 重排 | rewritten_query | retrieved_chunks, retrieval_score |
| `assess` | 检索质量评估 | retrieval_score | should_retry, route (proceed/retry/fail) |
| `intent` | 意图分类 | rewritten_query, retrieved_chunks | intent, intent_confidence |
| `generate` | 流式答案生成 + 引用提取 | retrieved_chunks, intent | answer, citations |
| `reject` | 超出范围/检索失败提示 | intent | answer |

**条件路由逻辑**：

```python
# assess 后路由
if retrieval_score >= threshold:
    route = "proceed"  # --> intent
elif retry_count < MAX_RETRY_COUNT:
    route = "retry"    # --> rewrite（改写查询后重新检索）
else:
    route = "fail"     # --> reject

# intent 后路由
if intent in [MATH_CONCEPT, MATH_REASONING, MATH_IMAGE]:
    route = "generate"
else:  # OUT_OF_SCOPE
    route = "reject"
```

#### 3.3.2 AgentState 定义

```python
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]   # 对话历史（reducer 自动合并）
    original_query: str                        # 原始查询
    rewritten_query: str                       # 改写后查询
    retrieved_chunks: Annotated[list, "transient"]  # 检索结果（瞬态，不持久化）
    retrieval_score: float                     # 检索相关度得分
    intent: Optional[IntentEnum]               # 意图分类
    intent_confidence: float                   # 意图置信度
    should_retry: bool                         # 是否需要重试
    retry_count: int                           # 已重试次数
    answer: str                                # 生成的答案
    citations: List[Citation]                  # 引用信息
```

**设计决策**：
- `retrieved_chunks` 标记为 `transient`，不写入 Checkpointer，避免大量文本持久化
- `messages` 使用 `add_messages` reducer，新消息自动追加到历史
- `retry_count` 限制为 2，避免无限重试循环

#### 3.3.3 对话持久化

```
SqliteSaver (checkpoints.db)  --- Agent 状态持久化
        +
conversations.db              --- 会话元数据 + 消息记录
```

- **LangGraph Checkpointer**：持久化 AgentState，支持多轮对话上下文恢复
- **Conversations DB**：独立的会话元数据和消息记录，用于前端展示会话列表和消息历史

### 3.4 API 模块（FastAPI）

#### 3.4.1 路由设计

| 路由 | 方法 | 功能 | 响应类型 |
|------|------|------|----------|
| `/api/chat` | POST | SSE 流式对话 | text/event-stream |
| `/api/conversations` | GET | 会话列表 | application/json |
| `/api/conversations/{id}/messages` | GET | 会话消息历史 | application/json |
| `/api/conversations/{id}` | DELETE | 删除会话 | application/json |
| `/api/health` | GET | 健康检查 | application/json |
| `/api/images/{book}/{page}` | GET | 页面图片 | image/png |

#### 3.4.2 Chat SSE 协议

```
事件序列：
  1. event: token   data: {"type":"token","content":"根据"}      (多次)
  2. event: citation data: {"type":"citation","citations":[...]} (一次)
  3. event: done     data: {"type":"done","rewritten_query":".."} (一次)
  异常时：
  4. event: error    data: {"type":"error","message":"..","code":".."}
```

**设计决策**：
- SSE 协议选择：相比 WebSocket，SSE 更简单、兼容性更好，且天然支持 HTTP/2
- 流式生成：generate 节点使用 generator 逐 token yield，前端实时渲染
- 错误码：`AGENT_ERROR`（Agent 执行失败）、`GENERATE_ERROR`（生成失败）、`INTERNAL_ERROR`（内部错误）

#### 3.4.3 Lifespan 管理

```python
@asynccontextmanager
async def lifespan(app):
    # Startup
    app.state.embedding = DashScopeEmbeddingWrapper()
    app.state.vector_store = ChromaVectorStore()
    yield
    # Shutdown
    app.state.embedding = None
    app.state.vector_store = None
```

- Embedding 和 VectorStore 在启动时初始化，避免每次请求重新创建
- Health 端点使用 lifespan 管理的实例，反映真实运行时状态

### 3.5 前端模块（React）

#### 3.5.1 组件架构

```
App
 +-- AppLayout
      +-- Header（顶部导航）
      +-- Sidebar（会话列表）
      +-- ChatPage
           +-- ChatWindow
                +-- MessageList
                     +-- MessageItem
                          +-- MathRenderer（LaTeX 公式）
                          +-- CodeBlock（代码高亮）
                          +-- CitationCard（引用卡片）
                          +-- ImageModal（页面图片弹窗）
                +-- TypingIndicator（加载动画）
```

#### 3.5.2 核心交互

1. **SSE 流式接收**：通过 `fetch` + `ReadableStream` 解析 SSE 事件，逐 token 更新 UI
2. **Markdown 渲染**：react-markdown + remark-gfm 渲染答案
3. **数学公式**：better-react-mathjax 渲染行内和块级 LaTeX
4. **引用交互**：点击 CitationCard 弹出 ImageModal 展示原始页面图片
5. **会话管理**：侧边栏显示历史会话列表，支持切换和删除

---

## 4. 数据模型

### 4.1 ChromaDB 文档结构

```json
{
  "id": "必修第一册::1.2.1::child::0",
  "text": "函数是一种特殊的对应关系。设 A、B 是非空的数集...",
  "embedding": [0.012, -0.034, ...],  // 1024维
  "metadata": {
    "book": "必修第一册",
    "chapter": "第一章 集合与函数概念",
    "section": "1.2 函数及其表示",
    "page": 52,
    "chunk_type": "child",
    "has_formula": true,
    "parent_id": "必修第一册::1.2.1::parent",
    "child_index": 0,
    "image_path": "/data/images/必修第一册/page_52.png"
  }
}
```

### 4.2 SQLite 表结构

**conversations 表**：

| 字段 | 类型 | 说明 |
|------|------|------|
| id | TEXT PK | UUID |
| title | TEXT | 会话标题（首条消息前 20 字符） |
| created_at | TEXT | 创建时间 |
| updated_at | TEXT | 更新时间 |
| message_count | INTEGER | 消息数量 |

**messages 表**：

| 字段 | 类型 | 说明 |
|------|------|------|
| id | INTEGER PK | 自增 ID |
| conversation_id | TEXT FK | 关联会话 ID |
| role | TEXT | user / assistant |
| content | TEXT | 消息内容 |
| citations | TEXT | JSON 格式引用列表（assistant 消息） |
| created_at | TEXT | 创建时间 |

---

## 5. 配置管理

### 5.1 配置架构

使用 `pydantic-settings` 统一管理所有配置项：

```python
class Settings(BaseSettings):
    # API 配置
    NEWAPI_API_KEY: str         # 必填
    NEWAPI_BASE_URL: str        # LLM API 地址
    LLM_MODEL: str              # 生成模型
    LLM_VISION_MODEL: str       # 多模态模型

    # DashScope 配置
    DASHSCOPE_API_KEY: str      # 必填
    EMBEDDING_MODEL: str        # Embedding 模型
    EMBEDDING_DIMENSION: int    # 向量维度

    # Agent 配置
    MAX_HISTORY_TURNS: int      # 对话历史轮数
    RETRIEVAL_TOP_K: int        # 初始检索数量
    RERANK_TOP_K: int           # Rerank 后保留数量
    MAX_RETRY_COUNT: int        # 检索重试次数
    RETRIEVAL_SCORE_THRESHOLD: float  # 检索质量阈值
```

### 5.2 验证规则

- 所有路径字段自动解析为绝对路径（基于 backend/ 目录）
- `CHUNK_OVERLAP` 必须小于 `CHUNK_SIZE`
- `RERANK_TOP_K` 不得超过 `RETRIEVAL_TOP_K`
- `LLM_TEMPERATURE` 范围 [0.0, 2.0]
- `API_PORT` 范围 [1, 65535]

---

## 6. 安全设计

- **路径遍历防护**：图片接口通过 `resolve().relative_to()` 防止路径遍历攻击
- **API Key 保护**：密钥通过环境变量注入，不硬编码在代码中
- **输入验证**：Pydantic 模型验证请求体，FastAPI 全局异常处理器统一错误格式
- **CORS 限制**：仅允许配置的白名单域名跨域访问

---

## 7. 可观测性

### 7.1 健康检查

`GET /api/health` 检测三个维度：
- **ChromaDB 连接**：使用 lifespan 管理的实例查询文档数量
- **LLM 可达性**：发送一个 max_tokens=1 的轻量请求，5s 超时
- **整体状态**：`healthy`（全部正常）或 `degraded`（部分异常）

### 7.2 日志

- Python logging 模块，按模块分级记录
- 关键节点输出进度日志（入库百分比、检索耗时等）

---

## 8. 测试策略

### 8.1 测试分层

| 层级 | 覆盖范围 | 示例 |
|------|----------|------|
| 单元测试 | 各模块核心逻辑 | `test_math_chunker.py`, `test_hybrid.py` |
| 集成测试 | API 端到端 | `test_chat_api.py`, `test_conversations_api.py` |
| Agent 测试 | StateGraph 完整流程 | `test_agent_e2e.py`, `test_graph.py` |

### 8.2 Mock 策略

- LLM/Embedding/Reranker API 调用均通过 mock 避免外部依赖
- ChromaDB 使用内存实例进行测试
- SSE 流通过 `TestClient` 模拟

---

## 9. 评估体系

### 9.1 Golden Dataset

`evals/golden_dataset.json` 包含标注问答对：

```json
{
  "id": "q001",
  "question": "什么是函数？函数的定义是什么？",
  "ground_truth_answer": "函数是一种特殊的对应关系...",
  "expected_sources": [{"book": "必修第一册", "page_range": [50, 55]}],
  "intent": "math_concept",
  "difficulty": "easy"
}
```

### 9.2 评估指标

通过 Ragas 框架自动评估：

| 指标 | 说明 |
|------|------|
| Faithfulness | 答案是否忠实于检索到的上下文 |
| Answer Relevancy | 答案与问题的相关程度 |
| Context Precision | 检索结果中相关内容的比例 |
| Context Recall | 需要的信息是否都被检索到 |

### 9.3 评估流水线

```bash
python scripts/evaluate.py --dataset evals/golden_dataset.json
```

1. 加载 Golden Dataset
2. 调用 RAG 系统获取回答（解析 SSE 流）
3. Ragas 评估各指标
4. 生成评估报告

---

## 10. 已知限制与未来优化

### 10.1 已知限制

- **单机部署**：ChromaDB 不支持分布式，高并发场景下可能成为瓶颈
- **Embedding 缓存**：未实现 Embedding 结果缓存，重复查询会重新计算
- **图片提取开销**：多模态 API 调用较慢，大量入库时耗时较长

### 10.2 未来优化方向

- 引入 Redis 缓存热门查询的 Embedding 和检索结果
- 支持 streaming 式入库，边解析边存储
- 增加更多教材版本和学科覆盖
- 实现用户反馈闭环（点赞/点踩），优化检索和生成质量
