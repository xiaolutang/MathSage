# R008 evidence-pack-builder 归档

- 归档时间: 2026-05-16
- 状态: abandoned（实验失败，代码未合并到 main）
- 总任务: 4（B01-B04）
- 分支: feat/R008-evidence-pack-builder（已删除）
- workflow: B / skill_orchestrated / codex_plugin

## 失败原因

Evidence Pack Builder（按 book|chapter 分组轮询选择）导致 avg_chunks 从 15 降至 4.4-5.8，
L3 context_recall 从 0.858 降至 0.75，L4 answer_correctness 从 0.892 降至 0.376。
format_chunks metadata 改动也导致 L4 退化（0.892 → 0.824）。全部改动已放弃。

## 仓库提交（未合并，仅存于已删除分支）

| 任务 | 描述 | commit |
|------|------|--------|
| B01 | evidence_pack.py 模块 + config 配置项 + 19 个测试 | d8c8e11 |
| B02 | pipeline 集成 evidence_pack 替代 ensure_source_diversity | a901d66 |
| B03 | format_chunks 元数据输出修复引用断裂 | db3a646 |
| B04 | 部署 smoke 验证 + 参数调参实验 | 7f0e857, 37fc17f |

## 关键交付

- 无（全部放弃）
- 保留教训：Evidence Pack 分组轮询过于激进，avg_chunks 下降直接导致全链路退化
- 保留教训：format_chunks 增加 metadata 行改变 LLM prompt 格式，影响 answer_correctness
