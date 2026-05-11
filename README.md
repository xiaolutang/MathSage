# 高中数学 RAG 问答系统

> 基于 LangGraph + LlamaIndex + FastAPI + React 构建的智能数学知识问答系统，支持高中数学教材的语义检索、多轮对话、SSE 流式输出和答案溯源引用。

---

## 项目亮点

- **多模态 PDF 解析**：自动识别公式密集页，通过多模态 LLM（glm-4v）将数学公式转为 LaTeX，文本页使用 PyMuPDF + 字符映射清洗
- **Parent-Child 双层分块**：基于章节结构的语义分块策略，Parent 保留完整小节上下文，Child 按 ~512 token 切割带 overlap，兼顾检索精度与上下文完整度
- **混合检索 + RRF 融合**：Dense（Chroma 向量检索）+ Sparse（BM25 关键词检索），通过 Reciprocal Rank Fusion 融合排序
- **DashScope Reranker 重排**：调用 gte-rerank 模型对融合结果语义重排，筛选 Top-K 高质量片段
- **LangGraph Agent 编排**：6 节点 StateGraph（rewrite -> retrieve -> assess -> intent -> generate/reject），支持检索质量评估和自动重试
- **SSE 流式输出**：后端逐 token 推送，前端实时渲染 Markdown + LaTeX 公式
- **答案溯源引用**：每个回答附带引用卡片（来源教材、章节、页码），支持点击查看原始页面图片
- **Ragas 评估体系**：Golden Dataset + 自动化评估流水线，量化 Faithfulness、Relevancy 等指标

---

## 系统截图

<!-- 截图占位：可替换为实际截图 -->
```
[截图占位] 首页对话界面
[截图占位] 数学公式渲染效果
[截图占位] 引用卡片与页面图片
[截图占位] 侧边栏会话历史
```

---

## 技术架构

### 整体架构

```
                          +------------------+
                          |   用户浏览器      |
                          |  React + MathJax |
                          +--------+---------+
                                   |
                              HTTP / SSE
                                   |
                          +--------v---------+
                          |   Nginx (:80)    |
                          |  静态资源 + 反向代理 |
                          +--------+---------+
                                   |
                              /api/* 代理
                                   |
+----------------------------------------------------------------------------------+
|                          FastAPI 后端 (:8000)                                     |
|                                                                                  |
|  +-------------+    +--------------+    +------------+    +-------------------+  |
|  | Chat SSE    |    | Conversations |   | Health     |    | Images            |  |
|  | /api/chat   |    |/api/convers.  |   | /api/health|    | /api/images/*     |  |
|  +------+------+    +--------------+    +------------+    +-------------------+  |
|         |                                                                         |
|  +------v--------------------------------------------------------------+        |
|  |                    LangGraph Agent                                   |        |
|  |                                                                      |        |
|  |  rewrite --> retrieve --> assess --(条件路由)--> intent --> generate  |        |
|  |                           |                       |          |        |        |
|  |                      (质量不达标)              (超出范围)   reject   |        |
|  |                           |                                      END      |        |
|  |                     retry --> rewrite                                      |        |
|  +------|----------------------------------------------|---------------+        |
|         |                                              |                        |
|  +------v-----------+                    +-------------v----------+             |
|  |  Hybrid Retriever |                   |    LLM (glm-5.1)      |             |
|  |  Dense + BM25     |                   |    via OpenAI API     |             |
|  |  RRF Fusion       |                   +------------------------+             |
|  +------|-----------+                                                            |
|         |                    +------------------------+                           |
|  +------v-----------+        |  DashScope Reranker   |                           |
|  |  Chroma Vector DB|        |  (gte-rerank 重排)     |                           |
|  |  + BM25 Index    |        +------------------------+                           |
|  +------------------+                                                            |
+----------------------------------------------------------------------------------+
         |                    |
    +----v-----+        +-----v----+
    | Chroma   |        | SQLite   |
    | Persist  |        | Convers. |
    +----------+        +----------+
```

### Agent 工作流

```
START
  |
  v
[rewrite] ---- 查询改写/优化（含对话历史上下文）
  |
  v
[retrieve] --- 混合检索：Dense(Chroma) + BM25 -> RRF 融合 -> Reranker 重排
  |
  v
[assess] ----- 检索质量评估（相关度得分 >= 阈值？）
  |
  +-- (proceed) --> [intent] --- 意图分类：math_concept / math_reasoning / math_image / out_of_scope
  |                     |
  |                     +-- (generate) --> [generate] --> END（流式生成答案 + 引用）
  |                     |
  |                     +-- (reject) --> [reject] --> END（超出范围提示）
  |
  +-- (retry, count < 2) --> [rewrite]（重试检索）
  |
  +-- (fail, count >= 2) --> [reject] --> END
```

### 数据流（入库流水线）

```
PDF 文件
  |
  v
[MathPDFReader]
  |- 文本页：PyMuPDF 提取 + char_map 清理 + 空白规范化
  |- 公式密集页：glm-4v 多模态 API -> Markdown + LaTeX
  |
  v
[MathChunker] Parent-Child 双层切割
  |- Parent: 完整小节（保留上下文）
  |- Child: ~512 token + 50 token overlap（提高检索精度）
  |
  v
[DashScope Embedding] text-embedding-v4, 1024 维
  |
  v
[Chroma VectorStore] 持久化存储
```

---

## 技术栈

| 层级 | 技术 | 说明 |
|------|------|------|
| **前端** | React 19 + TypeScript + Vite | SPA 单页应用 |
| **UI** | Tailwind CSS 4 | 原子化样式 |
| **数学渲染** | better-react-mathjax | LaTeX 公式渲染 |
| **Markdown** | react-markdown + remark-gfm | 答案 Markdown 渲染 |
| **后端** | FastAPI + uvicorn | 异步 API 服务 |
| **Agent** | LangGraph + LangChain | 状态图 Agent 编排 |
| **RAG** | LlamaIndex | 文档解析与向量化 |
| **向量数据库** | ChromaDB | 本地持久化向量存储 |
| **Embedding** | DashScope text-embedding-v4 | 1024 维中文嵌入模型 |
| **LLM** | glm-5.1 (via OpenAI 兼容协议) | 问答生成 |
| **多模态** | glm-4v | 公式密集页 PDF 解析 |
| **Reranker** | DashScope gte-rerank | 检索结果语义重排 |
| **关键词检索** | jieba + BM25 | 稀疏检索 |
| **持久化** | SQLite | 会话消息 + LangGraph Checkpoint |
| **容器化** | Docker + Docker Compose | 一键部署 |
| **前端服务** | Nginx | 静态资源 + API 反向代理 + SSE 支持 |
| **评估** | Ragas | RAG 系统自动化评估 |

---

## 快速开始

### 环境要求

- Docker & Docker Compose
- 至少 4GB 可用内存
- API Keys：
  - `NEWAPI_API_KEY`：LLM API 密钥（OpenAI 兼容协议，支持 glm-5.1 和 glm-4v）
  - `DASHSCOPE_API_KEY`：DashScope API 密钥（Embedding + Reranker）

### 1. 克隆项目

```bash
git clone <repository-url> ragDemo
cd ragDemo
```

### 2. 配置环境变量

```bash
# 复制环境变量模板（如果存在 .env.example）或直接创建
cp backend/.env.example backend/.env 2>/dev/null || touch backend/.env

# 编辑 backend/.env，填入 API Keys
# NEWAPI_API_KEY=your-api-key-here
# DASHSCOPE_API_KEY=your-dashscope-key-here
# NEWAPI_BASE_URL=http://host.docker.internal:3000/v1   # Docker 环境
# LLM_MODEL=glm-5.1
# LLM_VISION_MODEL=glm-4v
```

### 3. 准备数据

将高中数学 PDF 教材放入 `backend/data/raw/` 目录：

```bash
mkdir -p backend/data/raw
# 将 PDF 文件复制到该目录
cp /path/to/your/textbooks/*.pdf backend/data/raw/
```

### 4. 一键启动

```bash
# 构建并启动所有服务
docker compose up -d --build

# 查看服务状态
docker compose ps

# 查看后端日志
docker compose logs -f backend
```

启动完成后：
- 前端访问：http://localhost
- 后端 API：http://localhost:8000
- 健康检查：http://localhost:8000/api/health

### 5. 数据入库

首次使用需要将 PDF 教材入库到向量数据库：

```bash
# 入库全部书籍
docker compose exec backend python scripts/ingest.py --all

# 或入库单本书
docker compose exec backend python scripts/ingest.py --book "必修第一册"
```

### 6. 运行评估（可选）

```bash
docker compose exec backend python scripts/evaluate.py --dataset evals/golden_dataset.json
```

---

## API 文档

### Chat 对话接口

**POST** `/api/chat`

SSE 流式对话接口，支持多轮对话。

**请求体：**

```json
{
  "message": "什么是函数？函数的定义是什么？",
  "conversation_id": "uuid-string | null"
}
```

**SSE 响应事件：**

| 事件类型 | 说明 | 数据格式 |
|----------|------|----------|
| `token` | 逐 token 推送 | `{"type": "token", "content": "根据"}` |
| `citation` | 引用信息（批量） | `{"type": "citation", "citations": [{...}]}` |
| `done` | 生成完成 | `{"type": "done", "rewritten_query": "..."}` |
| `error` | 错误信息 | `{"type": "error", "message": "...", "code": "..."}` |

**Citation 结构：**

```json
{
  "source_book": "必修第一册",
  "chapter": "第一章 集合与函数概念",
  "section": "1.2 函数及其表示",
  "page": 52,
  "chunk_type": "child",
  "preview": "函数是一种特殊的对应关系..."
}
```

### 会话管理接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/conversations` | 获取会话列表（按更新时间降序） |
| GET | `/api/conversations/{id}/messages` | 获取会话消息历史 |
| DELETE | `/api/conversations/{id}` | 删除会话 |

### 健康检查

**GET** `/api/health`

```json
{
  "status": "healthy",
  "chroma_connected": true,
  "llm_available": true,
  "chunk_count": 1234
}
```

### 图片接口

**GET** `/api/images/{book}/{page}`

返回指定书籍指定页码的 PNG 图片。

---

## 项目结构

```
ragDemo/
├── docker-compose.yml          # Docker Compose 编排配置
├── README.md                   # 本文件
│
├── backend/                    # Python 后端
│   ├── Dockerfile              # 后端容器构建
│   ├── requirements.txt        # Python 依赖
│   ├── .env                    # 环境变量（API Keys 等）
│   ├── app/
│   │   ├── main.py             # FastAPI 应用入口 + Lifespan 管理
│   │   ├── config.py           # pydantic-settings 统一配置管理
│   │   ├── agent/              # LangGraph Agent 模块
│   │   │   ├── graph.py        # StateGraph 组装（6 节点 + 条件路由）
│   │   │   ├── state.py        # AgentState 类型定义 + 意图枚举
│   │   │   ├── nodes/
│   │   │   │   ├── rewrite.py  # 查询改写节点
│   │   │   │   ├── retrieve.py # 混合检索节点
│   │   │   │   ├── assess.py   # 检索质量评估节点
│   │   │   │   ├── intent.py   # 意图分类节点
│   │   │   │   └── generate.py # 答案生成节点（流式 + reject）
│   │   │   └── prompts/        # Prompt 模板
│   │   │       ├── system.py
│   │   │       ├── intent.py
│   │   │       └── rewrite.py
│   │   ├── api/routes/         # API 路由层
│   │   │   ├── chat.py         # /api/chat（SSE 流式）
│   │   │   ├── conversations.py# /api/conversations（会话管理）
│   │   │   ├── health.py       # /api/health（健康检查）
│   │   │   └── images.py       # /api/images（页面图片）
│   │   ├── rag/                # RAG 核心模块
│   │   │   ├── embeddings.py   # DashScope Embedding 封装
│   │   │   ├── vector_store.py # Chroma 向量存储封装
│   │   │   ├── readers/
│   │   │   │   └── math_pdf_reader.py  # 双通道 PDF 解析器
│   │   │   ├── parsers/
│   │   │   │   ├── char_map.py         # 字符映射清洗
│   │   │   │   ├── text_cleaner.py     # 文本规范化
│   │   │   │   └── formula_detect.py   # 公式密集页检测
│   │   │   ├── chunkers/
│   │   │   │   ├── math_chunker.py     # Parent-Child 双层分块
│   │   │   │   └── structure_parser.py # 章节结构解析
│   │   │   └── retrievers/
│   │   │       ├── bm25.py             # BM25 关键词检索
│   │   │       ├── hybrid.py           # Dense + BM25 + RRF 融合
│   │   │       ├── reranker.py         # DashScope Reranker
│   │   │       └── eval_retrieval.py   # 检索效果评估
│   │   ├── ingestion/          # 入库流水线
│   │   │   ├── pipeline.py     # 入库编排（read -> chunk -> embed -> store）
│   │   │   ├── image_extractor.py      # PDF 页面图片提取
│   │   │   └── validator.py   # 数据验证
│   │   └── models/             # 数据模型
│   ├── scripts/                # CLI 工具
│   │   ├── ingest.py           # 入库命令行入口
│   │   ├── prepare_pdfs.py     # PDF 预处理
│   │   └── evaluate.py         # Ragas 评估入口
│   ├── evals/                  # 评估相关
│   │   ├── golden_dataset.json # Golden Dataset（标注问答对）
│   │   ├── rag_evaluator.py   # Ragas 评估器
│   │   └── report_generator.py # 评估报告生成
│   ├── tests/                  # 测试（30+ 测试文件）
│   │   ├── test_agent_e2e.py  # Agent 端到端测试
│   │   ├── test_graph.py      # Graph 组装测试
│   │   ├── test_hybrid.py     # 混合检索测试
│   │   ├── test_reranker.py   # Reranker 测试
│   │   ├── test_math_chunker.py # 分块策略测试
│   │   ├── test_chat_api.py   # Chat API 测试
│   │   └── ...
│   └── data/                   # 数据目录（gitignored）
│       ├── raw/                # 原始 PDF 文件
│       ├── chroma_db/          # Chroma 向量数据库
│       ├── images/             # 页面图片
│       └── conversations.db    # 会话消息数据库
│
└── frontend/                   # React 前端
    ├── Dockerfile              # 多阶段构建（Node build + Nginx serve）
    ├── nginx.conf              # Nginx 配置（静态资源 + API 代理 + SSE）
    ├── package.json            # 前端依赖
    ├── vite.config.ts          # Vite 配置
    ├── index.html              # HTML 入口
    └── src/
        ├── App.tsx             # 路由配置
        ├── main.tsx            # 应用入口
        ├── index.css           # 全局样式（Tailwind）
        ├── components/
        │   ├── Chat/           # 对话组件
        │   │   ├── ChatPage.tsx      # 对话主页面
        │   │   ├── ChatWindow.tsx    # 对话窗口
        │   │   ├── MessageList.tsx   # 消息列表
        │   │   ├── MessageItem.tsx   # 单条消息
        │   │   ├── CitationCard.tsx  # 引用卡片
        │   │   ├── CodeBlock.tsx     # 代码块高亮
        │   │   ├── ImageModal.tsx    # 页面图片弹窗
        │   │   └── TypingIndicator.tsx # 加载动画
        │   ├── Layout/         # 布局组件
        │   │   ├── AppLayout.tsx     # 整体布局
        │   │   ├── Header.tsx        # 顶部导航
        │   │   └── Sidebar.tsx       # 侧边栏（会话列表）
        │   └── Math/           # 数学渲染组件
        │       ├── MathDisplay.tsx    # MathJax 渲染
        │       └── MathRenderer.tsx   # LaTeX 公式渲染
        ├── hooks/              # React Hooks
        │   ├── useChat.ts      # 对话逻辑 Hook
        │   └── useConversations.ts # 会话管理 Hook
        ├── services/
        │   └── api.ts          # API 服务层（SSE 解析）
        └── types/
            └── index.ts        # TypeScript 类型定义
```

---

## 本地开发指南

### 后端开发

```bash
# 1. 创建 Python 虚拟环境
cd backend
python -m venv .venv
source .venv/bin/activate  # macOS/Linux

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置环境变量
cp .env.example .env
# 编辑 .env 填入 API Keys
# NEWAPI_BASE_URL=http://localhost:3000/v1   # 本地开发

# 4. 启动开发服务器（热重载）
python -m app.main
# 或
uvicorn app.main:app --reload --port 8000

# 5. 运行测试
pytest tests/ -v

# 6. 数据入库
python scripts/ingest.py --all
```

### 前端开发

```bash
# 1. 安装依赖
cd frontend
npm install

# 2. 启动开发服务器
npm run dev
# 访问 http://localhost:5173

# 3. 构建生产版本
npm run build

# 4. 预览生产构建
npm run preview
```

### 关键配置项

在 `backend/.env` 中配置：

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `NEWAPI_API_KEY` | (必填) | LLM API 密钥 |
| `NEWAPI_BASE_URL` | `http://localhost:3000/v1` | LLM API 地址 |
| `LLM_MODEL` | `glm-5.1` | 生成模型名称 |
| `LLM_VISION_MODEL` | `glm-4v` | 多模态模型名称 |
| `DASHSCOPE_API_KEY` | (必填) | DashScope API 密钥 |
| `EMBEDDING_MODEL` | `text-embedding-v4` | Embedding 模型 |
| `EMBEDDING_DIMENSION` | `1024` | 向量维度 |
| `CHUNK_SIZE` | `512` | Child chunk 目标大小 |
| `CHUNK_OVERLAP` | `50` | Child chunk 重叠大小 |
| `RETRIEVAL_TOP_K` | `20` | 初始检索数量 |
| `RERANK_TOP_K` | `5` | Rerank 后保留数量 |
| `MAX_RETRY_COUNT` | `2` | 检索重试次数 |
| `RETRIEVAL_SCORE_THRESHOLD` | `0.6` | 检索质量阈值 |
| `MAX_HISTORY_TURNS` | `10` | 对话历史轮数 |
| `API_PORT` | `8000` | 后端端口 |
| `CORS_ORIGINS` | `["http://localhost:5173", ...]` | CORS 允许来源 |

---

## 核心设计决策

### 1. 双通道 PDF 解析

数学教材包含大量公式和图表，传统文本提取会导致公式乱码。系统采用双通道策略：
- **文本页**：PyMuPDF 提取文本 + 字符映射清洗（修复编码问题）+ 空白规范化
- **公式密集页**：通过 `is_formula_heavy_page()` 检测，使用 glm-4v 多模态模型将整页转为 Markdown + LaTeX

### 2. Parent-Child 双层分块

传统固定窗口分块会破坏章节语义完整性。系统采用 Parent-Child 策略：
- **Parent**：保留完整小节文本（level=2 章节边界），提供完整上下文用于生成
- **Child**：在 Parent 内按 ~512 token 切割，50 token overlap，用于精确检索
- 检索时匹配 Child，生成时使用对应 Parent 的上下文

### 3. 混合检索 + Reranker 两阶段排序

单一检索方式无法覆盖所有查询场景：
- **第一阶段**：Dense（语义相似度）+ BM25（关键词精确匹配）并行检索，RRF 融合
- **第二阶段**：DashScope Reranker 语义重排，筛选 Top-5 高质量片段
- Reranker 失败时自动 fallback，保证系统可用性

### 4. LangGraph Agent 带重试的检索闭环

简单的 retrieve-then-generate 模式无法保证检索质量：
- `assess` 节点评估检索结果相关度，不达标时触发 `rewrite` 节点改写查询后重试
- 最大重试 2 次，避免无限循环
- `intent` 节点过滤超出范围的问题（非数学相关），避免无意义 LLM 调用

### 5. SSE 流式输出 + 引用溯源

- 后端通过 SSE 逐 token 推送生成内容，前端实时渲染
- 每个回答附带结构化引用卡片（来源教材、章节、页码）
- 前端支持点击引用卡片查看原始页面图片，实现完整的知识溯源链路

---

## 测试

项目包含 30+ 测试文件，覆盖各核心模块：

```bash
# 运行全部测试
cd backend
pytest tests/ -v

# 运行特定模块测试
pytest tests/test_hybrid.py -v      # 混合检索
pytest tests/test_reranker.py -v    # Reranker
pytest tests/test_math_chunker.py -v # 分块策略
pytest tests/test_agent_e2e.py -v   # Agent 端到端
pytest tests/test_chat_api.py -v    # Chat API
```

---

## License

MIT
