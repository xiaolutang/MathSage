---
date: 2026-05-13
type: architecture_discussion
status: decided
requirement_cycle: R003
architecture_impact: true
supersedes: null
---

# 评估专用检索 API 绕过 Agent 层

## 背景

L1 检索质量评估需要快速调用检索管道（~90 题 × <1s/题 = <2min），但当前唯一检索入口在 Agent 层内部（LangGraph retrieve_node），需要完整图执行（rewrite → retrieve → assess → intent → generate/reject），单次请求 15-20s，全量评估需 20+ 分钟。

## 方案

新增 POST /api/retrieve 评估专用路由，直接调用 `rag/retrievers/` 的 HybridRetriever + DashScopeReranker + parent_promote pipeline，绕过 Agent 层。无 LLM 调用、无状态、无对话历史。

## 决策

- 选择：允许评估专用 API 绕过 Agent 层直连 RAG 组件
- 理由：评估场景不需要 LLM、意图分类、rewrite 等功能，走完整 Agent 链路是 15-20x 的性能浪费
- 前提条件：
  1. 必须复用唯一 HybridRetriever pipeline（共享 config.RRF_K / config.RERANK_TOP_K / config.COLLECTION_NAME），不另建 pipeline，确保 B14 基线与 B07/B09/B10 产出可比
  2. 仅限评估场景，不在前端 API client 中导出
  3. 失败契约完整：503（vector store 不可用）、200+fallback chunks（reranker 超时）、500（retriever 未初始化）
- 风险：架构拓扑新增一条 API→RAG 直连路径，例外边界仅通过本决策记录和 CONTRACT-006 管控，不修改 architecture.md

## 架构影响

1. 评估场景新增一条 API→RAG 直连例外路径，由本决策记录约束适用范围
2. 不改变 Agent 层内部逻辑，不影响正常 chat 流程
3. 前端 API client 维持现状，不暴露该评估接口
