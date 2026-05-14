# R005 promote-score-filter 归档

- 归档时间: 2026-05-14
- 状态: completed
- 总任务: 2
- 分支: feat/R005-promote-score-filter
- workflow: mode=B / runtime=skill_orchestrated
- providers: review=codex_plugin / audit=codex_plugin / risk=codex_plugin

## 仓库提交
- ragDemo: 9a846b1 (HEAD on feat/R005-promote-score-filter)

## Phase 1 (Promote score 过滤实验)
| 任务 | 描述 | commit |
|------|------|--------|
| B18 | Promote 阶段 score 相对阈值过滤 | d6580b1 |
| S14 | L3 复评 + score 过滤效果验证 | f5deca4 |

## 关键交付
- 新增 PROMOTE_SCORE_RATIO 配置项（默认 0.0 关闭，向后兼容）
- promote_children_to_parents() 新增 promote_score_ratio 参数，支持 non-fallback 结果按 score 相对阈值过滤
- 三组 ratio 实验（0.15/0.5/0.7）结论：score filter 对 Noise 优化效果极其有限，根因是 reranker score 中 correct 和 noise 分布重叠
- 评估了 text-embedding-v4 和 tongyi-embedding-vision-flash-2026-03-06 两个候选 embedding 模型，均不及旧版 vision-flash，最终保持原配置
