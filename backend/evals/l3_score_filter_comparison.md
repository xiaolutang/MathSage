# L3 Score Filter 优化效果对比报告

> 优化配置: PROMOTE_SCORE_RATIO 调参实验
> 基线 L3: evals/l3_post_optimization_report.json (R004, 2026-05-14T14:18:52)
> 基线 L1: evals/l1_results_v10.json

## 1. 调参实验结果

### ratio=0.15（初步尝试）

| 指标 | 基线 | ratio=0.15 | Delta | 方向 |
|------|------|-----------|-------|------|
| Context Noise Ratio | 0.6243 | 0.6243 | 0.0000 | → |
| Context Recall | 0.8284 | 0.8284 | 0.0000 | → |
| ALL Evidence Coverage | 0.5385 | 0.5385 | 0.0000 | → |

**结论**: ratio=0.15 阈值太低，无任何过滤效果。Reranker score 分布集中在 0.4-0.6，threshold=0.09 远低于所有 score。

### ratio=0.5（中等阈值）

| 指标 | 基线 | ratio=0.5 | Delta | 方向 |
|------|------|-----------|-------|------|
| Context Noise Ratio | 0.6243 | 0.6208 | -0.0035 | ↓ |
| Context Recall | 0.8284 | 0.8284 | 0.0000 | → |
| Rerank HitRate@K | 0.8475 | 0.8475 | 0.0000 | → |
| ALL Evidence Coverage | 0.5385 | 0.5385 | 0.0000 | → |
| ALL Noise Ratio | 0.5172 | 0.5172 | 0.0000 | → |

**结论**: 极微小的 Noise 改善（-0.0035），Context Recall 不退步。但效果可忽略。

### ratio=0.7（激进阈值）

| 指标 | 基线 | ratio=0.7 | Delta | 方向 | 判定 |
|------|------|-----------|-------|------|------|
| Context Noise Ratio | 0.6243 | 0.6160 | -0.0083 | ↓ | 改善 |
| Context Recall | 0.8284 | 0.8157 | -0.0127 | ↓ | **退步** |
| Rerank HitRate@K | 0.8475 | 0.8475 | 0.0000 | → | - |
| Promote Effect | -1.1525 | -1.3814 | -0.2289 | ↓ | 恶化 |
| ANY Noise Ratio | 0.6375 | 0.6290 | -0.0085 | ↓ | 改善 |
| ANY Context Recall | 0.8381 | 0.8286 | -0.0095 | ↓ | 退步 |
| ALL Noise Ratio | 0.5172 | 0.5110 | -0.0062 | ↓ | 改善 |
| ALL Context Recall | 0.7500 | 0.7115 | -0.0385 | ↓ | **严重退步** |
| ALL Evidence Coverage | 0.5385 | 0.4615 | -0.0770 | ↓ | **严重退步** |

**结论**: Noise 改善极有限（-0.0083），但 Context Recall 退步，ALL EVC 从 0.54 暴跌到 0.46。过滤了低分的正确 chunk。

## 2. 根因分析

### Score 分布高度重叠

通过 retrieve API 检查典型查询的 score 分布：

```
q001 "什么是函数？函数的定义是什么？"
  [0] score=0.6056  ← correct (必修第一册 p67-75)
  [1] score=0.5174  ← correct
  [2] score=0.5065  ← noise (其他章节)
  [3] score=0.4919  ← noise
  ...
  [8] score=0.4279  ← noise
```

Correct chunk 和 noise chunk 的 score 在同一区间（0.4-0.6），无法通过相对阈值区分。

### 为什么 score filter 收效甚微

1. **噪声来源不在 promote 阶段**: L3 diagnosis 显示 promote_drop=0%，promote 阶段不丢失正确 source
2. **Noise 是 retrieval/rerank 带入的**: 48.4% hybrid_miss + 51.6% rerank_drop
3. **Score 不区分 source 正确性**: reranker score 反映的是 query-chunk 相关性，不反映 source 是否匹配 golden dataset 要求

## 3. 验收检查

| 验收标准 | 结果 | 状态 |
|----------|------|------|
| L2 HitRate@5 >= 0.709 | N/A（未重跑 L1） | - |
| Noise Ratio 下降 | -0.0083（ratio=0.7） | PASS |
| Context Recall >= 0.828 | 0.8157（ratio=0.7） | **FAIL** |
| ALL EVC >= 0.538 | 0.4615（ratio=0.7） | **FAIL** |
| final_context_count 平均 >= 8 | 未统计 | - |

## 4. 结论

**Score 相对阈值过滤（PROMOTE_SCORE_RATIO）对本项目的 Noise Ratio 优化效果极其有限。**

| ratio | Noise 改善 | Recall 退步 | 综合判定 |
|-------|-----------|------------|---------|
| 0.15 | 0 | 0 | 无效 |
| 0.5 | -0.0035 | 0 | 可忽略 |
| 0.7 | -0.0083 | -0.0127 | 得不偿失 |

**原因**: reranker 的 score 分布无法区分 correct chunk 和 noise chunk（分数高度重叠）。

**建议**: 保持 PROMOTE_SCORE_RATIO=0.0（关闭），Noise Ratio 的优化应在 retrieval 或 rerank 阶段着手，而非 promote 阶段。具体方向：
1. **Reranker 模型升级**: 更强的 reranker 可能产生更分散的 score 分布
2. **Source-level diversity**: 在 retrieval 后按 book+section 分组，避免单一 section 垄断
3. **Hybrid 权重调优**: 调整 BM25/向量检索的融合权重
