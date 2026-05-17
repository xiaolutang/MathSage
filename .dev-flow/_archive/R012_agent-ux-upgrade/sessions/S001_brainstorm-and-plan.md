# S001: 头脑风暴与规划

**日期**: 2026-05-16
**类型**: brainstorm + plan

## 需求来源

用户提出 4 个方向的需求：
1. 根据实际内容生成视频（按需，非每次）
2. 升级智能体定位（有趣学生友好 + 评估 + Harness）
3. 实时看到 AI 在做什么（步骤展示 + 视频制作中）
4. References 整体折叠/展开

## 头脑风暴决策

- 方向 1：双路径触发（AI 判断 + 用户主动）+ 模板组装 + 缓存
- 方向 2：Prompt 改造 + 发布前自动化评估 + 运行时 Harness 三层
- 方向 3：SSE step 事件 + StepIndicator 组件
- 方向 4：CitationList 外包折叠容器

决策记录：`.dev-flow/decisions/2026-05-16--agent-ux-upgrade.md`

## 规划产出

- workflow: mode=A, runtime=skill_orchestrated, evaluate_provider=local, risk_provider=local
- 3 phases, 15 tasks
- Phase 1 (ui-polish): F01, B01, F02, S01
- Phase 2 (agent-persona): B02, B03, B04, B05
- Phase 3 (on-demand-video): S02, B06, B07, B08, B09, F03, S03

## 待确认

- 无
