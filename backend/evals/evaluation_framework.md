# RAG 系统评估框架

> 版本: v1.0
> 更新时间: 2026-05-14
> 状态: L2 检索命中层已建成，其余层级待建设

## 全链路总览

```
用户输入
  │
  ├─ L1: 数据集质量 — 评估用的真值本身是否可信？
  │
  ├─ L2: 检索命中 — 检索能不能把正确 source 找回来？
  │     ├─ Dense 召回
  │     ├─ BM25 召回
  │     └─ RRF 融合
  │
  ├─ L3: 重排与上下文组装 — reranker、chunk 合并、上下文裁剪是否保留了正确证据？
  │
  ├─ L4: 答案正确性 — 最终回答是否数学上正确、覆盖题目要求？
  │
  ├─ L5: 引用与可追溯 — 回答能否被检索证据支撑？
  │
  └─ L6: 系统级体验与稳定性 — 真实使用时是否可靠、快、稳定、可运营？
```

---

## L1：数据集质量层

**目标：** 保证 golden dataset 本身可信，否则后面指标都没有意义。

**关键洞察：** golden dataset 不靠谱，所有指标都是空中楼阁。项目实际踩过这个坑——q141 标了真值但教材无焦点弦内容，q140 evidence 只覆盖排列数缺组合。没有这一层校验，L2 的"未命中"会被错误归因到检索能力。

### 指标

| 指标 | 说明 | 当前状态 |
|------|------|---------|
| 结构合法率 | JSON/schema/id/source/evidence 是否合法 | 已建成（schema_retrieval.json + validate_retrieval_truth.py） |
| 证据覆盖度 proxy | 每个 source 是否有 evidence 覆盖 | 已建成（eval_l1_quality.py 自动化） |
| 真值完整度 proxy | must_include_facts 非空率 + evidence 覆盖率 | 已建成（eval_l1_quality.py 自动化） |
| ANY/ALL 标注正确率 | 单来源必须 ANY，ALL 必须 >=2 required | 已建成（eval_l1_quality.py 自动化） |
| 教材外标注正确率 | not_in_textbook 标注 + out_of_scope 交叉检查 | 已建成（153 条全量校验通过） |

### 验证手段

- Schema 校验脚本（`scripts/validate_retrieval_truth.py`）
- L1 质量度量脚本（`scripts/eval_l1_quality.py`，5 个指标自动化）
- 人工抽检 evidence 页码与 PDF 原文对应
- 20 条试点 + 全量 153 条的逐条审核

---

## L2：检索命中层

**目标：** 评估 retrieval 能不能把正确 source 找回来。

**当前状态：** 已建成完整评估管线。

- 评估脚本：`scripts/eval_l1.py`
- 评估端点：`POST /api/retrieve`
- 数据集：`evals/golden_dataset_retrieval_v1.json`（153 条，35 条 not_in_textbook，118 条有效）
- 默认参数：concurrency=2, timeout=30s

### 指标

| 指标 | 说明 | 当前基线 |
|------|------|---------|
| HitRate@5 | 前 K 条里是否命中任一正确 source | 0.6949（118 条） |
| Precision@5 | 前 K 里有多少是正确 source | 0.4237 |
| Recall@5 | 多 source 时，前 K 覆盖了多少 required source | 0.7288 |
| MRR@5 | 第一个正确 source 排得多靠前 | 0.5775 |
| nDCG@5 | 正确结果排序质量 | 0.5988 |

### 按模式分

| 模式 | HitRate@5 | 数量 |
|------|-----------|------|
| ANY | 0.7429 | 105 |
| ALL | 0.3077 | 13 |

### 待补充指标

- **MMR 后 HitRate@K**：开启 MMR 后是否仍命中正确 source
- **多样性/去重率**：MMR 是否减少同页/同 chunk 重复
- **Dense vs BM25 各自召回贡献**：RRF 融合前的独立评估

### 运行命令

```bash
cd backend
python3 scripts/eval_l1.py --dataset evals/golden_dataset_retrieval_v1.json --timeout 30 --concurrency 2
```

---

## L3：重排与上下文组装层

**目标：** 评估 reranker、chunk 合并、上下文裁剪是否保留了正确证据。

**关键洞察：** 检索负责"找到"（recall），重排负责"排好"（precision），上下文组装负责"装进去"（budget）。三者的优化方向不同，需要独立评估。

### 指标

| 指标 | 说明 | 当前状态 |
|------|------|---------|
| Rerank HitRate@K | 重排后正确 source 是否还在前 K | 未独立评估 |
| Context Recall | 最终塞进 prompt 的上下文是否包含 required source | 未建设 |
| Evidence Coverage | 多来源题是否所有 required source 都进入上下文 | 未建设 |
| Context Noise Ratio | 上下文中无关内容比例 | 未建设 |
| Chunk Merge Correctness | 页码、book、相邻 chunk 合并是否正确 | 未建设 |
| Token Budget Retention | 裁剪后是否丢掉关键证据 | 未建设 |

### 已知问题

- ALL 模式 HitRate@5 仅 0.31，很可能多来源 evidence 没全部进入上下文
- top_k=20 过 reranker 后取 8，中间 12 条被丢弃，但进入 LLM 的 8 条里有多少噪声没量过
- parent-promote 机制可能引入上下文冗余

---

## L4：答案正确性层

**目标：** 评估最终回答是否数学上正确、是否覆盖题目要求。

**关键洞察：** 本项目是数学教材场景，通用 Ragas 指标对数学公式和推理步骤的评估能力有限，需要定制化评估。

### 指标

| 指标 | 说明 | 当前状态 |
|------|------|---------|
| Answer Correctness | 结论/公式/计算是否正确 | 未建设 |
| Must Include Facts Coverage | must_include_facts 覆盖率 | 数据集字段已预留 |
| Reasoning Correctness | 推理步骤是否合理 | 未建设 |
| Formula Correctness | 公式、符号、代入是否正确 | 未建设 |
| Completeness | 是否完整回答 question | 未建设 |
| No Hallucination Rate | 是否没有编造教材外内容 | 未建设 |

### 难点

- 数学公式和推理步骤需要专门的评估模型或规则
- 通用 LLM-as-judge 对数学正确性的判断能力有限
- 可能需要结合符号计算引擎验证公式

---

## L5：引用与可追溯层

**目标：** 评估回答是否能被检索证据支撑。它依赖检索，但不等同于检索。

**关键洞察：** 检索命中了正确 chunk ≠ 回答中正确引用了它。这一层评估的是"引用是否有用"，而不是"有没有引用"。

### 指标

| 指标 | 说明 | 当前状态 |
|------|------|---------|
| Citation Accuracy | 引用页是否真的支持对应回答 | 未建设 |
| Citation Coverage | 关键结论是否都有引用支撑 | 未建设 |
| Citation Faithfulness | 回答是否没有超出引用内容 | 未建设 |
| Source Attribution Correctness | book/page 是否标对 | 未建设 |
| Unsupported Claim Rate | 无证据断言比例 | 未建设 |
| Citation-Answer Alignment | 引用位置和回答句子是否对应 | 未建设 |

### 前置条件

- golden_dataset 需要 citation 真值（当前只有 retrieval 真值）
- 回答格式需要结构化的引用标注

---

## L6：系统级体验与稳定性层

**目标：** 评估真实使用时系统是否可靠、快、稳定、可运营。

### 指标

| 指标 | 说明 | 当前状态 |
|------|------|---------|
| End-to-End Success Rate | 从提问到回答整体成功率 | 未系统化 |
| Out-of-Scope Rejection Accuracy | 教材外问题是否正确拒答/转向 | 未系统化 |
| Intent Accuracy | 概念、推理、闲聊、边界识别是否正确 | 旧 evaluate.py 有覆盖 |
| Latency P50/P95/P99 | 响应耗时 | 未系统化 |
| Cost per Query | 单次查询成本 | 未建设 |
| Error Rate | 检索、rerank、LLM、服务异常率 | Reranker fallback 有统计 |
| Regression Rate | 新版本相比旧版本退化多少 | 未建设 |
| User Acceptance Rate | 人工或用户验收通过率 | 未建设 |

---

## 建设优先级

1. **L1 数据集质量** — 已建成（5 个指标自动化，153 条全量通过）
2. **L2 检索命中** — 已建成，持续优化
3. **L3 重排与上下文组装** — 下一阶段重点，直接影响 L4
4. **L4 答案正确性** — 需要 citation 真值和定制化评估
5. **L5 引用与可追溯** — 需要 answer 真值
6. **L6 系统级** — 运营阶段建设
