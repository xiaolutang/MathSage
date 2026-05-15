# R006 pipeline-diversity-experiment 归档

- 归档时间: 2026-05-15
- 状态: completed
- 总任务: 3
- 分支: feat/R006-pipeline-diversity
- workflow: B / skill_orchestrated
- providers: codex_plugin (review/audit/risk)

## 仓库提交
- ragDemo: 7aae342 (HEAD on feat/R006-pipeline-diversity)

## Phase 1 (B19-B21)
| 任务 | 描述 | commit |
|------|------|--------|
| B19 | Pipeline source_key diversity 实现 | bd8451c |
| B20 | L3 实验矩阵运行脚本 | e9b4dc7 |
| B21 | 运行 5 组实验 + 选最优配置 | f238c24 |
| (收敛) | run_l3_experiments 代码收敛 + 二轮调参 | 7aae342 |

## 关键交付
- **Pipeline diversity 后处理**：ensure_source_diversity() 按 book|chapter|section 粒度控制结果分布（SOURCE_KEY_MAX_PER=0 禁用）
- **L3 实验矩阵脚本**：run_l3_experiments.py 支持 5 组实验自动循环部署+评估+对比+选型（select_best_config）
- **5+5 二轮调参实验**：第一轮 diversity 实验（B/C/D CR 不达标），第二轮 RATIO 和 TOP_K 调参
- **最优配置**：RERANK_TOP_K=18, PROMOTE_SCORE_RATIO=0.7, SOURCE_KEY_MAX_PER=0
- **L4 最终成绩**：Faithfulness=0.642, Answer Correctness=0.900, CR=0.854, ALL EVC=0.615

## 实验结论
- diversity 后处理（SOURCE_KEY_MAX_PER>0）在当前 golden dataset 上造成证据丢失，不启用
- PROMOTE_SCORE_RATIO 从 0.4 提升到 0.7 对 L3 核心指标无显著影响
- RERANK_TOP_K=16 相比 18 的 L3 指标相同但 L4 Faithfulness 大幅下降（0.642→0.555），18 是甜点
- 噪声（Noise=0.67）是当前瓶颈，根因在 rerank 阶段而非 promote 过滤
