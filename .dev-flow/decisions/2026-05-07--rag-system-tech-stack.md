---
date: 2026-05-07
type: tech_selection
status: decided
requirement_cycle: R001
architecture_impact: false
supersedes: null
---

# 高中数学 RAG 系统技术选型

## 背景

构建高中数学教材 RAG 问答系统，数据源为人教版 A 版高中数学 5 册教材（必修第一册、必修第二册、选择性必修第一~三册）。目标用户为高中生/教师，核心交互为自然语言提问数学概念/推理问题，系统返回带公式渲染和教材引用的回答。项目作为 AI/大模型应用开发岗位的面试作品，需要展示完整的 RAG 工程能力。

## PDF 质量（已验证）

- 文本型 PDF（非扫描件），由 Adobe Acrobat Pro 11.0.0 创建
- 0 个书签，无 TOC
- 中文文本可提取，数学符号出现乱码（狀→n, 犿→m 等），有字符映射规律
- 公式以内联文本形式存在，非 LaTeX
- 含几何图形、函数图像等插图
- 必修第一册被拆为 .pdf.1 和 .pdf.2 两个分卷文件，需合并

## 方案决策

### 决策 1：PDF 解析策略

- 选择：双通道（PyMuPDF 文本提取 + 字符映射清理 / glm-4v 多模态处理公式页）
- 理由：纯文本通道处理大部分页面成本低、速度快；公式密集页通过多模态 LLM 转 Markdown+LaTeX 保证公式质量
- 页面判定：单页公式符号占比 > 15% → 走多模态通道

### 决策 2：Agent 框架

- 选择：LangGraph（Agent 编排）
- 理由：状态图模式适合 Agent 多步推理，条件分支支持意图分类和重试机制，内置 Checkpointer 支持对话持久化

### 决策 3：RAG 框架

- 选择：LlamaIndex（数据管道 + 检索）
- 理由：RAG 场景专精，内置 Reader、NodeParser、Retriever、Reranker 封装，与 LangGraph 互补——LlamaIndex 管数据入库和检索，LangGraph 管对话流程

### 决策 4：LLM

- 选择：glm-5.1 via newapi（OpenAI 兼容协议），256K 上下文窗口
- 理由：本地代理，256K 上下文充裕，支持 4 通道上下文工程无需压缩

### 决策 5：Embedding

- 选择：阿里 text-embedding-v4（DashScope API，1024 维）
- 理由：中文数学文本效果好，DashScope API 稳定

### 决策 6：Reranker

- 选择：DashScope Reranker API
- 理由：与 Embedding 同平台，减少 API key 管理，中文效果好

### 决策 7：向量存储

- 选择：Chroma（MVP 阶段）
- 理由：轻量级，LlamaIndex 原生支持，本地文件持久化

### 决策 8：文本切割

- 选择：正则匹配章节标题（无书签）+ 结构化切割 + Parent-Child 双层
- 理由：无书签只能用正则，双层切割支持精确检索 + 上下文回溯
- 参数：Child ~512 token，overlap 50

### 决策 9：检索策略

- 选择：Dense + BM25 混合检索 + RRF 融合 + Reranker
- 理由：Dense 擅长语义相似、BM25 擅长关键词匹配（公式符号），RRF 融合两者优势

### 决策 10：对话存储

- 选择：LangGraph SqliteSaver（Checkpointer）
- 理由：LangGraph 内置，自动管理 Agent 状态和对话历史，零额外依赖

### 决策 11：流式输出

- 选择：SSE（Server-Sent Events）
- 理由：单向推送足够，比 WebSocket 简单，前端原生支持

### 决策 12：后端框架

- 选择：FastAPI
- 理由：异步支持好，SSE 原生支持，与 Python 生态（LlamaIndex/LangGraph）无缝衔接

### 决策 13：前端

- 选择：React + Vite + MathJax 3
- 理由：主流选择，MathJax 渲染 LaTeX 公式，SSE 流式对接

### 决策 14：评估框架

- 选择：Ragas（faithfulness, answer_relevancy, context_precision, context_recall）
- 理由：RAG 评估标准框架，4 指标覆盖生成质量和检索质量

### 决策 15：部署

- 选择：Docker Compose（Frontend Nginx + Backend Uvicorn + Data Volumes）
- 理由：部署到自有服务器，面试官可直接访问体验

### 决策 16：交互场景范围

- 选择：场景 1-3（概念查询 + 数学推理 + 看图理解）
- 理由：覆盖核心学习场景，技术可行性高，面试展示效果好

## 开放问题

- glm-5.1 数学推理准确性需要实测验证
- 公式渲染全链路（PDF→LaTeX→MathJax）质量需要端到端验证
- 图文关联切割策略需要实际数据验证

## 后续动作

- 深入讨论 Agent 设计细节
- 进入 xlfoundry-plan 拆解任务
- 创建 architecture.md
