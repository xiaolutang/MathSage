# R002 arch-optimization 归档

- 归档时间: 2026-05-12
- 状态: completed
- 总任务: 55
- 分支: feat/R002-arch-optimization
- workflow: mode=B / runtime=skill_orchestrated
- providers: review=codex_plugin / audit=codex_plugin / risk=codex_plugin

## 仓库提交
- HEAD: 5631d86 on feat/R002-arch-optimization
- 共 87 个 commit（main..HEAD）

## Phase P1-foundation (12 tasks)
| 任务 | 描述 | commit |
|------|------|--------|
| S001 | 项目初始化与配置管理 | dd2d588 |
| B001 | PDF 文件预处理 | — |
| B002 | 字符映射表与文本清洗工具 | — |
| B003 | 公式密集页检测 | — |
| B004 | 自定义 MathPDFReader | — |
| B005 | 章节结构识别器 | — |
| B006 | 文本切割器（Parent-Child 双层） | — |
| B007 | Embedding 封装（DashScope text-embedding-v4） | — |
| B008 | Chroma VectorStore 封装 | — |
| B009 | 入库流水线编排 | — |
| B010 | 数据入库验证 | 7c1d404 |
| B031 | PDF 页面图片提取与存储 | — |

## Phase P2-retrieval (4 tasks)
| 任务 | 描述 | commit |
|------|------|--------|
| B011 | BM25 Retriever（jieba 分词） | — |
| B012 | 混合检索 + RRF 融合 | — |
| B013 | DashScope Reranker 集成 | — |
| B014 | 检索质量验证 | f9b64f0 |

## Phase P3-agent (9 tasks)
| 任务 | 描述 | commit |
|------|------|--------|
| B015 | AgentState 类型定义 | 8f6d0ec |
| B016 | Prompt 模板（System + Rewrite + Intent） | — |
| B017 | Query Rewrite 节点 | 71e8a90 |
| B018 | Retrieve 节点（对接 LlamaIndex） | 60f6001 |
| B019 | 检索质量评估与重试机制 | 2a48d8a |
| B020 | 意图分类节点 | — |
| B021 | Generate 节点（4通道 Prompt + 引用提取） | — |
| B022 | LangGraph StateGraph 组装与测试 | — |
| B023 | Agent 端到端测试 | — |

## Phase P4-api (5 tasks)
| 任务 | 描述 | commit |
|------|------|--------|
| B024 | FastAPI 应用骨架 | — |
| B025 | Chat API（SSE 流式） | — |
| B026 | 会话管理 API | — |
| B027 | Health Check API | — |
| B032 | 页面图片 API | — |

## Phase P5-frontend (8 tasks)
| 任务 | 描述 | commit |
|------|------|--------|
| F001 | React + Vite 项目初始化 | — |
| F002 | ChatWindow 主对话组件 | — |
| F003 | MathJax 公式渲染组件 | — |
| F004 | CitationCard 引用卡片 | — |
| F005 | SSE 流式对接 | — |
| F006 | Sidebar 历史会话 | — |
| F007 | 原文图片弹窗 | — |
| F008 | 前端整体联调 | — |

## Phase P6-eval-deploy (6 tasks)
| 任务 | 描述 | commit |
|------|------|--------|
| B028 | Golden Dataset 构建复查 | — |
| B029 | Ragas 评估流水线 | — |
| B030 | 评估报告生成 | — |
| S002 | Docker Compose 配置 | — |
| S003 | README 与部署文档 | — |
| S004 | 全链路验收 | — |

## Phase P7-arch-optimization (11 tasks)
| 任务 | 描述 | commit |
|------|------|--------|
| B035 | is_follow_up 结果缓存到 state | f11aba4 |
| B036 | SQLite 连接池化优化 | 721a556 |
| B037 | chat.py AgentState DTO 解耦 | f7f8371 |
| B038 | retrieve.py 资源统一到 lifespan 注入 | 9ac1a85 |
| B039 | get_hybrid_retriever 移入 rag/registry.py | dd7ca47 |
| B040 | SSE 伪流式 → 真流式 | 714580b |
| B041 | SSE 断连生存与首条消息守卫 | a8fdd59 |
| B042 | SSE 跨层回归验证 | c9b0471 |
| B043 | SSE 并发持久化一致性 | 9733404 |
| F009 | ChatWindow 组件拆分 | 71cae44 |
| F010 | CustomEvent → useOutletContext | 3984137 |

## 关键交付

1. **SSE 伪流式 → 真流式**：graph.astream_events 异步流式，LLM token 实时推送，首 token 延迟 < 500ms
2. **SSE 断连生存**：独立 asyncio.Task + asyncio.Queue，断连后 graph 继续运行并持久化
3. **SQLite 连接池化**：threading.local 持久连接 + 全局写锁 + WAL 模式，单请求 4 次 DB 连接 → 0 次
4. **AgentState DTO 解耦**：extract_agent_output 边界，API 层不再直接读 AgentState 内部字段
5. **前端组件拆分**：useUrlConversationLoader hook + useOutletContext 替代 CustomEvent + sanitizeCitations 防御
6. **Docker 集成测试 21/21 通过**：SSE 真流式、断连持久化、citation 链路、追问回归、chitchat 分支
