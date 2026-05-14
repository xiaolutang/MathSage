# L1 数据集质量基线报告

> 数据来源: `evals/l1_quality_report.json`
> 数据集: `evals/golden_dataset_retrieval_v1.json`
> 生成时间: 2026-05-14
> 总记录数: 153 条（有效记录 118 条，教材外记录 35 条）

---

## 一、总览

| 指标 | 分数 | is_proxy | 判定 | 通过/总数 |
|------|------|----------|------|-----------|
| 结构合法率 | 1.0 | false | 通过 | 153/153 |
| 证据覆盖度 proxy | 1.0 | true | 通过 | 133/133 |
| 真值完整度 proxy | 1.0 | true | 通过 | 118/118 |
| ANY/ALL 标注正确率 | 1.0 | false | 通过 | 118/118 |
| 教材外标注正确率 | 1.0 | false | 通过 | 0 hard fail / 35 条 |

> 三级判定标准: 通过 >= 0.9 / 警告 0.7~0.9 / 需改进 < 0.7

---

## 二、指标详细分析

### 2.1 结构合法率

- **分数**: 1.0
- **is_proxy**: false（完全自动校验）
- **判定**: 通过
- **明细**:
  - 通过数: 153 / 153
  - Schema 校验错误: 0
  - 业务规则错误: 0
  - 规则违反分布: 无
- **改进建议**:
  - 当前数据结构合法性完美，建议在后续新增数据时保持 Schema 校验流程不变
  - 可考虑将结构校验集成到数据标注工具中，实现录入时实时校验，避免事后修复

### 2.2 证据覆盖度 proxy（原文可证率代理）

- **分数**: 1.0
- **is_proxy**: true（代理指标，不等同于 PDF 原文人工验证）
- **判定**: 通过
- **明细**:
  - 有 evidence 覆盖的 source 数: 133 / 133
  - Evidence 置信度分布: high=132, medium=2
  - Evidence 来源类型分布: retrieval_verified=16, chroma_verified=77, manual=41
  - 每个 source 的 evidence 数量分布: 1 条=132, 2 条=1, 3 条以上=0, 0 条=0
- **改进建议**:
  - 当前所有 source 均有 evidence 覆盖，覆盖率达标
  - 置信度中有 2 条 medium，建议后续人工复核确认是否可升级为 high
  - chroma_verified 占比最高（77/134=57.5%），manual 占比 30.6%，retrieval_verified 占比 11.9%。建议后续增加 retrieval_verified 比例以提升证据链的可追溯性

### 2.3 真值完整度 proxy（题目-真值一致率代理）

- **分数**: 1.0
- **is_proxy**: true（代理指标，不等同于 PDF 原文人工验证）
- **判定**: 通过
- **明细**:
  - must_include_facts 非空率: 1.0（118/118）
  - evidence/source 比值: 1.0（134 evidence / 133 sources）
  - 总 evidence 数: 134
  - 总 source 数: 133
- **改进建议**:
  - must_include_facts 非空率完美，所有有效条目均包含事实要点
  - evidence/source 比为 134/133 > 1.0（clamp 后为 1.0），说明有 1 个 source 拥有 2 条 evidence，覆盖充分
  - 建议后续对 must_include_facts 内容质量做语义级验证（如 LLM 自动校验 facts 是否与 question 强相关），当前仅检查非空

### 2.4 ANY/ALL 标注正确率

- **分数**: 1.0
- **is_proxy**: false（规则校验）
- **判定**: 通过
- **明细**:
  - 通过数: 118 / 118
  - 违反数: 0
  - 违反列表: 无
- **改进建议**:
  - 所有 ANY/ALL 标注均符合标注规范，无违规
  - 当前数据集无模式边界 case（如多来源+ANY+全required），建议后续补充此类测试条目以增强鲁棒性
  - 建议将 ANY/ALL 标注规则嵌入标注工具，实现自动化提示

### 2.5 教材外标注正确率

- **分数**: 1.0
- **is_proxy**: false（规则校验）
- **判定**: 通过
- **明细**:
  - 教材外记录总数: 35
  - Hard fail 数: 0（not_in_textbook=true 但 sources 非空）
  - Warning 数: 1
    - q089: expected_intent=out_of_scope，not_in_textbook=false，但有 1 个 source，需人工复核
- **改进建议**:
  - 无 hard fail，教材外标注核心规则全部通过
  - q089 存在 warning：该条目标注为 out_of_scope 但未设置 not_in_textbook=true 且有 source。建议人工复核该条目：
    - 如果确实需要检索教材内容来回答，则 expected_intent 应从 out_of_scope 改为 math_reasoning
    - 如果确实是教材外题目，则应设置 not_in_textbook=true 并移除 sources
  - 建议在标注指南中明确 out_of_scope 与 not_in_textbook 的区别，减少类似歧义

---

## 三、全局质量总结

### 3.1 总体评价

数据集 `golden_dataset_retrieval_v1.json`（153 条）在 L1 质量代理指标上表现优秀，5 个指标均获得满分 1.0，全部判定为"通过"。数据集结构完整、标注规范、覆盖充分，已达到高质量数据集基线标准。

### 3.2 优先级排序的改进方向

| 优先级 | 改进方向 | 说明 |
|--------|----------|------|
| P1 | 人工复核 q089 标注 | expected_intent=out_of_scope 但挂了等比数列 source，需确认 intent 和 not_in_textbook 标注是否正确 |
| P2 | 提升 evidence 置信度 | 2 条 medium confidence evidence 建议人工复核确认是否可升级 |
| P3 | 增加 retrieval_verified 比例 | 当前 chroma_verified 占 57.5%，建议提升 retrieval_verified 占比以增强证据链可追溯性 |
| P4 | must_include_facts 语义验证 | 当前仅检查非空，建议后续引入 LLM 辅助校验 facts 与 question 的语义相关性 |
| P5 | 补充 ANY/ALL 边界测试条目 | 当前无多来源+ANY+全 required 等边界 case，建议后续补充以增强数据集鲁棒性 |
| P6 | 结构校验前置 | 将 Schema + 业务规则校验集成到标注工具中，实现录入时实时校验 |

---

## 四、附录

### 三级判定标准

| 判定 | 分数范围 | 含义 |
|------|----------|------|
| 通过 | >= 0.9 | 指标达标，无需立即改进 |
| 警告 | 0.7 ~ 0.9 | 指标偏低，需关注并计划改进 |
| 需改进 | < 0.7 | 指标不达标，需立即修复 |

### 指标 is_proxy 说明

- `is_proxy=false`: 该指标基于 Schema/规则完全自动校验，结果确定
- `is_proxy=true`: 该指标为代理分数（proxy），不等同于 PDF 原文人工验证结果，仅供参考
