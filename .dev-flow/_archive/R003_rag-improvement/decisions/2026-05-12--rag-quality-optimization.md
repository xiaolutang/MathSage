---
date: 2026-05-12
type: tech_selection
status: decided
requirement_cycle: R003
architecture_impact: false
supersedes: null
---

# RAG 质量系统性优化方案

## 背景

R003 评估周期三轮评估跑完后，暴露以下核心瓶颈：

| 指标 | 当前值 | 目标 |
|------|--------|------|
| L1 HitRate@5 | 5.9% | >60% |
| L2 Faithfulness | 26.6% | >70% |
| L2 Answer Correctness | 47.6% | >70% |
| L5 Citation Accuracy | 11.8% | >60% |

根因分析：Parent/Child 双层切割已实现但检索链路未利用父子关系，导致上下文断裂；Golden Dataset 页码标注不准导致引用评估虚低。

## 方案对比

### 方案 A: Auto-merging Retriever（完整版）

- 思路：检索 Child，命中后自动提升到 Parent，Reranker 在 Parent 级别工作
- 优势：业界成熟模式，LlamaIndex 原生支持
- 劣势：改动量大，需要改 retriever + reranker

### 方案 B: Child→Parent 后处理（快速版）

- 思路：检索不变，Rerank 后做后处理，Child 命中时回溯到 Parent
- 优势：改动最小，只改 retrieve_node
- 劣势：没解决 Child 重复命中浪费 top_k 的问题

## 决策

- 选择：方案 B 先行快速验证 → 方案 A 后续升级
- 理由：先快速验证 faithfulness 提升，确认有效后再做完整版
- 前提条件：Parent/Child 元数据已齐全（parent_id, chunk_type 字段）

## 执行分批

### 第一批（高影响 + 低投入）

1. Child→Parent 回溯后处理（方案 B）
2. Golden Dataset 页码标注修正
3. RRF k 参数从 60 调到 10-30
4. Reranker top_n 从 5 扩大到 8

### 第二批（验证后推进）

5. BM25 参数调优（b=0.5, k1=1.2）
6. 检索候选池扩容（20→30）
7. Auto-merging Retriever（方案 A）
8. Generate Prompt 优化
9. 意图分类稳定性优化

## 架构影响

无。所有优化均在现有 RAG 管线内调整，不改变架构拓扑和不变量。
