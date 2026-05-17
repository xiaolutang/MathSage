# 架构宪法

## 系统拓扑

```
React+Vite+MathJax (前端)
       │ SSE
  FastAPI (API 层)
       │
  LangGraph StateGraph (Agent 编排)
    ├── LlamaIndex (RAG 管道: Reader → Chunker → Retriever → Reranker)
    ├── glm-5.1 via newapi (LLM: 推理/生成/rewrite/intent)
    ├── glm-4v via newapi (多模态: 公式页解析)
    ├── Langfuse (可观测性: trace/cost/feedback)
    ├── Video Matcher (预制教学视频匹配: keyword + chapter)
    └── Harness (运行时防护: 输入拦截 + 输出校验)
       │
  Chroma (向量) + SQLite (对话/checkpoint/反馈) + 文件系统 (PDF/图片/视频)
```

通信方向：前端 → API → Agent → RAG/LLM → 数据层。单向依赖，无循环。

例外路径：评估专用 `/api/retrieve` 可绕过 Agent 层直接调用 `rag/retrievers/`，但必须复用唯一 HybridRetriever pipeline（共享 config.RRF_K / config.RERANK_TOP_K）。此路径仅限评估场景，不在前端 API client 中导出。

## 权威边界

- **LlamaIndex** 拥有数据入库和检索的唯一职责，Agent 不直接操作 Chroma
- **LangGraph** 拥有对话状态和决策流的唯一职责，API 层不管理状态。流式路径（`streaming=True`）因 SqliteSaver 不支持 async 方法而禁用 checkpointer，对话历史由 API 层从 conversations DB 手动注入 AgentState.messages，此为已知架构偏差，非流式路径仍使用 SqliteSaver
- **FastAPI** 拥有请求路由和 SSE 流管理的唯一职责，不包含业务逻辑。流式场景下，API 层通过 `graph.astream_events()` 消费 LangGraph 事件流，将 `on_chat_model_stream` 映射为 SSE token 事件、`on_chain_end` 映射为 citation/done 事件；非流式终止节点（chitchat/reject）通过 `on_chain_end` 一次性返回完整消息 + done 事件。SSE 协议封装（event/data framing、断连清理）由 API 层负责。评估专用 `/api/retrieve` 路由可直连 `rag/retrievers/`，绕过 Agent 层，此为例外路径
- **config.py** 拥有所有外部配置（API key、模型名、路径）的唯一职责，其他模块通过它读取
- **Video Matcher** 拥有视频匹配的唯一职责，基于关键词+章节匹配预制视频元数据，不调 LLM，匹配失败不影响主流程。Video Renderer 负责按需模板化视频渲染和缓存，独立于匹配逻辑
- **Harness** 拥有运行时安全防护的唯一职责，作为 generate 之后的独立节点，检测输入注入和输出幻觉，防护失败路由到安全回复，不影响正常流程延迟

## 不变量

- 所有 LLM 调用必须通过 newapi（OpenAI 兼容协议），不直接调用厂商 API
- 所有 Embedding 必须使用 text-embedding-v4（1024 维），不混用模型
- 回答必须包含引用来源（书名+章节+页码），不允许无引用回答（拒答和检索失败提示除外）
- 超纲/非数学问题必须被意图分类拦截，不允许硬编回答
- AgentState 中 retrieved_chunks 为瞬态字段，不写入 Checkpointer 持久化存储；对话历史中只存 user/assistant 文本
- 会话持久化采用双模型设计：SqliteSaver 存原始 Agent 状态（messages，仅非流式路径），独立的 conversations 表存会话元数据（id/title/created_at/updated_at/message_count）；assistant 消息的 citations 以 JSON 字段存在 messages 表中，供历史消息查询时使用。流式路径通过 API 层直接读写 conversations DB 管理状态，SSE `done` 事件保证在 assistant 消息持久化之后发出
- 检索重试最多 2 次，不允许无限重试
- 入库数据必须包含完整元数据（book/chapter/section/page/chunk_type）

## 禁止模式

- 禁止在前端渲染用户输入的原始 HTML（XSS 风险）
- 禁止在 API 层直接拼接 SQL 或 Chroma 查询参数（注入风险）
- 禁止跳过意图分类直接生成回答
- 禁止在对话历史中存储 API key 或敏感信息
- 禁止单任务超过 30 分钟的工作量，超出则拆分

## 关键决策与理由

| 决策 | 理由 |
|------|------|
| LangGraph + LlamaIndex 分工 | Agent 编排和 RAG 管道解耦，各自独立演进 |
| 双通道 PDF 解析 | 文本页成本低，公式页用多模态保证质量 |
| Dense+BM25+RRF+Reranker | 数学场景需兼顾语义和关键词（公式符号） |
| DashScope Embedding+Reranker | 同平台减少 key 管理，中文效果好 |
| SqliteSaver Checkpointer | LangGraph 内置，零额外依赖 |
| SSE 流式输出 | 单向推送足够，比 WebSocket 简单 |
| Langfuse 可观测性 | 成本监控内置，@observe 装饰器覆盖图节点和 LLM 调用 |
| Evidence Pack 分组覆盖 | rerank 后按 book|chapter 分组、覆盖优先选择，替代纯 score topN |
| format_chunks 元数据输出 | 参考资料携带来源信息，修复 LLM 引用断裂 |
| 预制+按需混合视频 | 预制视频用于常见概念（关键词匹配），按需模板渲染覆盖长尾知识点（缓存去重） |
| Video Matcher 纯规则匹配 | 关键词+章节匹配，不调 LLM，匹配失败不影响主流程 |
| Harness 运行时防护 | generate 后独立节点，输入注入检测+输出幻觉校验，失败走安全回复 |
| 按需视频模板渲染 | 参数化 Manim 模板+缓存，首次渲染后秒级返回 |
| SSE step 事件 | astream_events 映射 on_chain_start 为步骤进度，不增加 LLM 调用 |

## 模块职责

| 模块 | 职责 |
|------|------|
| `rag/readers/` | PDF 解析（双通道） |
| `rag/parsers/` | 字符映射、文本清洗、公式检测 |
| `rag/chunkers/` | 结构识别、双层切割 |
| `rag/retrievers/` | 混合检索、RRF 融合、Reranker、Evidence Pack（分组覆盖优先选择） |
| `agent/` | LangGraph 状态图、节点、Prompt |
| `api/` | FastAPI 路由、SSE、依赖注入 |
| `video/` | 视频元数据定义、关键词匹配、静态文件服务、模板化渲染、缓存管理 |
| `ingestion/` | 入库流水线编排 |
| `evals/` | Golden Dataset、Ragas 评估、报告 |
