# R003 rag-improvement 归档

- 归档时间: 2026-05-14
- 状态: completed
- 总任务: 26（24 completed, 2 cancelled）
- 分支: feat/R003-rag-improvement
- workflow: A / skill_orchestrated
- providers: local / local / local

## 仓库提交
- ragDemo: 5c93251 (HEAD on feat/R003-rag-improvement)

## Phase 1 (基础能力)
| 任务 | 描述 | commit |
|------|------|--------|
| B01 | Prompt 格式重构为标准多轮 messages | 8552a2a |
| B02 | Langfuse 可观测性集成 | 5868826 |

## Phase 2 (评估体系)
| 任务 | 描述 | commit |
|------|------|--------|
| B03 | 检索质量指标补充 Precision/Recall/NDCG | 426ce39 |
| B04 | 引用准确率评估实现 | d5ddf9e |
| B05 | Answer Correctness 评估实现 | 8642086 |
| B06 | 用户反馈 API（点赞/踩） | 169b640 |
| F001 | 用户反馈 UI（消息气泡点赞/踩按钮） | 8597b53 |
| S001 | 评估框架文档 + golden dataset 定义 | (cancelled) |

## Phase 3 (RAG 优化)
| 任务 | 描述 | commit |
|------|------|--------|
| B07 | 第一批 RAG 质量优化 | e9d052e |
| B08 | 评估标注修正 + 引用评估收敛 | 96b0db0 |

## Phase 4 (检索真值体系)
| 任务 | 描述 | commit |
|------|------|--------|
| B09 | 修正检索标注数据 | 76c7aba |
| B10 | golden_dataset 审核修正 + 并发改造 | 327e8d0 |
| B11 | 统一检索管道职责 | 480b20c |
| B12 | 检索专用 API | 1145af2 |
| S01 | 评估数据修正 | (cancelled) |

## Phase 5 (检索真值标注)
| 任务 | 描述 | commit |
|------|------|--------|
| S02 | 检索真值规则文档 + JSON Schema | 66e46de |
| S03 | 20 条检索真值试点 + 校验脚本 | b536ff1 |
| S04 | 全量检索真值标注 | 5608c95 |
| S05-S08 | 扩展题目设计 + 深度验证 | 5608c95 |

## Phase 6 (L1 质量度量)
| 任务 | 描述 | commit |
|------|------|--------|
| S09 | L1 数据集质量校验确认 | 52054ef |
| S10 | L1 质量度量脚本实现 | db5c49e |
| S11 | L1 可信基线复评 | 5c93251 |

## 关键交付
1. **6 层 RAG 评估框架** — L1-L6 全链路定义，L1/L2 已建成自动化
2. **检索真值体系** — labeling_guide + schema + 153 条全量真值标注 + 校验脚本
3. **L1 质量度量脚本** — 5 个指标自动化（结构合法率/证据覆盖度/真值完整度/ANYALL/教材外），29 测试全通过
4. **检索评估管线** — eval_l1.py 并发改造 + 检索专用 API + HitRate@5 基线 0.69
5. **Reranker timeout 修复** — 传递 request_timeout 解决 300s 卡死问题
