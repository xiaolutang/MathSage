# 检索真值标注规则 (Labeling Guide for Retrieval Truth)

> 版本: v2.0 | 适用范围: golden_dataset_retrieval_v1.json | 更新日期: 2026-05-13

## 1. 目的

本文档定义检索评估真值（retrieval_truth）的标注规则，是所有标注人员和自动化校验的唯一行为准则。
**本轮检索评估只认 `retrieval_truth` 字段**，旧字段（expected_sources / source_pages / relevant_chunk_ids / citation_accuracy_rule）标记为 legacy，不作为检索评估依据。

---

## 2. 页码口径

| 项目 | 规则 |
|------|------|
| 页码来源 | PDF 文件页码（从 PDF 阅读器显示的页码） |
| 起始页 | `page_start` 为包含目标内容的第一个 PDF 页 |
| 结束页 | `page_end` 为包含目标内容的最后一个 PDF 页 |
| 一致性 | 页码必须与 Chroma chunk metadata 中的 `page` 字段一致 |
| 范围 | `page_start <= page_end`，允许 `page_start == page_end`（单页命中） |

**注意**：不使用印刷页码（书中标注的页码），仅使用 PDF 文件中的实际页码编号。

---

## 3. 教材法定书名

以下 5 本教材为本次评估覆盖的全部范围，书名必须与 Chroma 数据中的 book metadata 完全一致：

| 序号 | 法定书名 | Chroma book 字段值 |
|------|----------|-------------------|
| 1 | 人教A版高中数学必修第一册 | `必修第一册` |
| 2 | 人教A版高中数学必修第二册 | `必修第二册` |
| 3 | 人教A版高中数学选择性必修第一册 | `选择性必修第一册` |
| 4 | 人教A版高中数学选择性必修第二册 | `选择性必修第二册` |
| 5 | 人教A版高中数学选择性必修第三册 | `选择性必修第三册` |

在 `retrieval_truth.sources` 中，`book` 字段必须严格使用上述 Chroma book 字段值（短名）。

---

## 4. 命中粒度

- **最小粒度**：页范围（page_start ~ page_end）
- **不允许**：单独指定某个 chunk ID 作为命中目标
- **粒度选择原则**：
  - 概念定义类：标注定义出现的页面范围
  - 公式推导类：标注推导过程涉及的页面范围
  - 例题讲解类：标注例题及其解答所在的页面范围
- **范围宽窄**：
  - 宁可多标 1~2 页，不可漏标关键页
  - **最佳范围 ≤ 15 页**，能小就不要大
  - 最大范围不超过 30 页（超出需要 review_notes 说明理由）
- **范围必须精确覆盖核心知识**，不允许为了保险而拉宽到"整个相关章节"

---

## 5. 多来源语义

### 5.1 本轮支持的 mode

| mode | 含义 |
|------|------|
| `ANY` | 检索结果命中 sources 中 **任意一个** 即视为成功 |
| `ALL` | 检索结果必须命中 **所有 required=true** 的 source 才视为成功 |

### 5.2 `PRIMARY_FALLBACK`（后续扩展，本轮不实现）

- 本轮 schema 中不包含 `PRIMARY_FALLBACK` mode
- 后续版本可能引入，表示"优先命中 primary source，未命中时可接受 fallback source"
- 本轮标注时，若某个问题存在主/次来源区分，统一使用 `ALL` mode 并将次要来源设为 `required=false`

### 5.3 ANY 模式举例

**例 1：单来源概念题**
```json
{
  "mode": "ANY",
  "sources": [
    {"book": "必修第一册", "page_start": 50, "page_end": 55, "required": true}
  ]
}
```
说明：函数定义在必修第一册 50~55 页，命中这页范围即可。

**例 2：跨册综合题（任一来源即可）**
```json
{
  "mode": "ANY",
  "sources": [
    {"book": "必修第一册", "page_start": 50, "page_end": 60, "required": true},
    {"book": "必修第二册", "page_start": 120, "page_end": 135, "required": true}
  ]
}
```
说明：该问题涉及函数与概率的关联，命中其中任一来源即算检索成功。

**例 3：概念在不同章节重复出现**
```json
{
  "mode": "ANY",
  "sources": [
    {"book": "必修第一册", "page_start": 1, "page_end": 8, "required": true},
    {"book": "必修第一册", "page_start": 90, "page_end": 95, "required": true}
  ]
}
```
说明：集合概念在两个章节均有详细论述，命中任一处即可。

### 5.4 ALL 模式举例

**例 1：跨册综合题（必须同时命中两册）**
```json
{
  "mode": "ALL",
  "sources": [
    {"book": "选择性必修第一册", "page_start": 73, "page_end": 74, "required": true},
    {"book": "选择性必修第一册", "page_start": 109, "page_end": 123, "required": true},
    {"book": "必修第二册", "page_start": 1, "page_end": 45, "required": true}
  ]
}
```
说明：该推理题必须同时参考三处来源，缺少任一处都无法完整回答。

**例 2：需要定理+例证配合的题**
```json
{
  "mode": "ALL",
  "sources": [
    {"book": "选择性必修第二册", "page_start": 12, "page_end": 20, "required": true},
    {"book": "选择性必修第二册", "page_start": 35, "page_end": 40, "required": true}
  ]
}
```
说明：等差数列定义在 12~20 页，相关应用例题在 35~40 页，两处都需要命中。

**例 3：包含 optional source 的 ALL 模式**
```json
{
  "mode": "ALL",
  "sources": [
    {"book": "必修第一册", "page_start": 160, "page_end": 170, "required": true},
    {"book": "必修第一册", "page_start": 175, "page_end": 180, "required": false}
  ]
}
```
说明：核心定义在 160~170 页（required），补充知识在 175~180 页（optional），ALL 模式下只考核 required=true 的 source。

---

## 6. 教材外规则

当问题不属于教材内容（`not_in_textbook = true`）时：

| 字段 | 值 |
|------|-----|
| `not_in_textbook` | `true` |
| `retrieval_truth.sources` | 空数组 `[]` |
| `retrieval_truth.mode` | `"ANY"`（默认值，无实际意义） |
| `evidence` | `边界` 类问题：`source` 标记为 `"manual"`，说明标注依据；`chitchat` 类问题：空数组 `[]`（无实际 source 可关联） |

**适用场景**：
- category 为 `边界` 且 expected_intent 为 `out_of_scope` 的问题
- category 为 `chitchat` 的问题（evidence 为空数组，因为无 source 可关联）
- 任何教材中确实不存在的内容

**不适用场景**：
- 教材中有相关内容但不在 5 本法定教材中（应标注为 `not_in_textbook = false` 并标记缺失的 source）

---

## 7. 主真值规则

### 7.1 唯一真值来源

```
检索评估的唯一真值来源 = schema_retrieval.json 定义的 retrieval_truth 结构
```

- `validate_retrieval_truth.py` 等校验脚本只消费 `schema_retrieval.json`
- 不从 `schema_retrieval.md` 或其他文档重复手写校验规则
- `schema_retrieval.md` 仅为人类可读文档

### 7.2 数据归属

| 文件 | 角色 | 内容 |
|------|------|------|
| `golden_dataset.json` | 权威来源 | question / category / expected_intent 等基础字段 |
| `golden_dataset_retrieval_v1.json` | v1 overlay | 在 golden_dataset.json 基础上追加 `retrieval_truth` 字段 |
| `schema_retrieval.json` | 机器可读 schema | JSON Schema 格式，校验工具的唯一消费文件 |

- `golden_dataset_retrieval_v1.json` 的 id 与 `golden_dataset.json` 1:1 对齐
- 基础字段（question / category / expected_intent）以 `golden_dataset.json` 为权威
- v1 仅追加 `retrieval_truth` / `evidence` / `must_include_facts` 字段

### 7.3 旧字段处理

以下字段标记为 **legacy**，不作为检索评估依据：

| 旧字段 | 状态 | 替代字段 |
|--------|------|----------|
| `expected_sources` | legacy | `retrieval_truth.sources` |
| `source_pages` | legacy | `retrieval_truth.sources[].page_start/page_end` |
| `relevant_chunk_ids` | legacy | `retrieval_truth.sources`（以页范围替代 chunk ID） |
| `citation_accuracy_rule` | legacy | `retrieval_truth` + `must_include_facts` |

旧字段保留在 `golden_dataset.json` 中不删除，但校验脚本不消费这些字段。

---

## 8. ANY/ALL 指标映射定义

> 以下为唯一指标映射定义，所有评估脚本必须严格遵循。

### 8.1 通用定义

- **chunk 命中 source 的判定**：chunk 的 `(book, page)` 落在 source 的 `{book, page_start <= page <= page_end}` 范围内
- **前 5 chunks**：检索系统返回的前 5 个结果
- **required source**：`sources` 数组中 `required = true` 的 source

### 8.2 ANY 模式指标

| 指标 | 公式 | 含义 |
|------|------|------|
| HitRate@5 | `1 if 至少1个前5chunk命中任一source else 0` | 前 5 chunk 是否命中任一 source（二值） |
| P@5 | `命中source数 / 5` | 前 5 chunk 中命中 source 的比例（不去重） |
| R@5 | `命中source数 / 总source数` | 命中的 source 占全部 source 的比例 |
| MRR | `1 / 第一个命中source的排名` | 第一个命中 source 的排名倒数 |
| NDCG@5 | `DCG@5 / IDCG@5` | 归一化折损累积增益 |

**ANY 模式 HitRate@5 说明**：只要前 5 个 chunk 中有任意一个命中了 sources 中的任意一个 source，即为 1。

**ANY 模式 R@5 说明**：分子是"被至少一个 chunk 命中的 source 数量"（去重后），分母是 sources 数组长度。

### 8.3 ALL 模式指标

| 指标 | 公式 | 含义 |
|------|------|------|
| HitRate@5 | `1 if 前5chunk命中所有required_source else 0` | 前 5 chunk 是否命中所有 required source（二值） |
| P@5 | `命中required_source数 / 5` | 前 5 chunk 中命中 required source 的比例 |
| R@5 | `命中required_source数 / 总required_source数` | 命中的 required source 占全部 required source 的比例 |
| MRR | `1 / 第一个命中required_source的排名` | 第一个命中 required source 的排名倒数 |
| NDCG@5 | `DCG@5 / IDCG@5` | 归一化折损累积增益 |

**ALL 模式 HitRate@5 说明**：前 5 个 chunk 必须命中所有 `required=true` 的 source 才为 1。

**ALL 模式 R@5 说明**：分母仅为 `required=true` 的 source 数量，`required=false` 的 source 不计入分母。

### 8.4 MRR 跨模式统一

MRR 的定义在 ANY 和 ALL 模式下统一：
- **ANY 模式**：MRR = 1 / 第一个命中任一 source 的 chunk 排名
- **ALL 模式**：MRR = 1 / 第一个命中任一 required source 的 chunk 排名

### 8.5 NDCG@5 详细定义

```
DCG@5 = sum( rel_i / log2(i + 1) ) for i = 1..5

其中:
- rel_i = 1 if chunk_i 命中了尚未被更早 chunk 命中的 required source（去重）
- rel_i = 0 otherwise

IDCG@5 = 理想排序的 DCG
- 理想排序：每个 required source 各被一个 chunk 命中，排在最前面
- IDCG = sum( 1 / log2(i + 1) ) for i = 1..min(required_source_count, 5)

NDCG@5 = DCG@5 / IDCG@5

特殊处理：
- 当 required source 数 > 5 时，IDCG 按 5 位理想归一化
- 当所有 required source 都未命中（DCG=0），NDCG=0
- 当没有 required source（空集），NDCG=1（完美，无需命中）
```

---

## 9. 标注流程

1. **确认问题**：读取 question 和 expected_intent
2. **确认教材范围**：问题涉及哪些教材、哪些页码。**如果问题主题不在 5 本教材范围内，标记 not_in_textbook=true**
3. **选择 mode**：
   - 单来源 → `ANY`
   - 多来源但任一即可 → `ANY`
   - 多来源且都必需 → `ALL`
4. **填写 sources**：逐一标注每个 source 的 book / page_start / page_end / required
   - 跨册题必须为**每个来源**独立标注 source，不能遗漏
   - 每个 source 必须有自己的 evidence 页
5. **填写 evidence**：为每个来源标注证据页码、置信度、来源类型
6. **填写 must_include_facts**：列出问题涉及的核心事实关键词
   - facts 必须与 question 所问的方面精确对应
   - 问"基本性质"不能写"表示方法"；问"定义"不能写"应用"
7. **自查**：确保页码范围与 Chroma metadata 一致

---

## 10. 质量检查清单

- [ ] 所有页码为 PDF 页码，非印刷页码
- [ ] 书名严格使用法定短名
- [ ] page_start <= page_end
- [ ] page 范围不超过 30 页（超出需 review_notes）
- [ ] mode 为 ANY 或 ALL
- [ ] not_in_textbook=true 时 sources 为空
- [ ] evidence.source_index 可关联到对应 source
- [ ] evidence.page 落在对应 source 的 page_start~page_end 范围内
- [ ] required 字段已明确设置
- [ ] 旧字段已保留但标注为 legacy

---

## 11. 证据页选择规则

evidence.page 是质量审核的核心检查点。选择证据页时必须遵守以下规则：

### 11.1 证据页必须是正文内容页

**可作 evidence 的页面类型**：
- 概念定义页（包含"定义""规定""一般地"等关键词）
- 定理证明页（包含"定理""证明""推导"）
- 例题讲解页（包含例题及完整解答过程）
- 公式总结页（列出核心公式并说明含义）

**不可作 evidence 的页面类型**：
- 目录页（只有章节名称和页码）
- 章首页/节首页（只有章节标题和导引语）
- 习题页（只有题目没有解答）
- 章节小结页（只有知识框架图）
- 图表数据页（只有数据表/图表碎片，无正文讲解）

### 11.2 证据页必须指向核心知识

- 证据页必须在讲这个问题所问的核心知识，而非仅"沾边"
- 如果只把这页给别人看，别人必须能理解为什么它是证据
- "相关"≠"可证"——证据页必须直接支撑问题，不能只是"同一章节的内容"

### 11.3 一致性要求

- question / must_include_facts / evidence 三者必须语义一致
- 问"基本性质" → facts 必须约束性质相关关键词 → evidence 必须指向性质所在页面
- 问"定义" → facts 约束定义要素 → evidence 指向定义页
- 常见错法示例：

| 错误类型 | 具体表现 |
|---------|---------|
| 问A写B | 问"基本性质"，facts 写"表示方法" |
| 问A证B | 问"连续型期望"，evidence 落在"离散型期望"页 |
| 只是相关 | question 问具体公式，evidence 落在该章引言页 |

---

## 12. 全量数据构建方法论

> 基于 20 条试点数据的 5 轮收敛经验总结。

### 12.1 试点发现的错误模式

| 错误类型 | 根因 | 检出层 |
|---------|------|--------|
| evidence 指向目录页/章首页/习题页 | 未区分内容页和导航页 | 证据页检查 |
| source 范围 20+ 页 | 给保守范围而非精确范围 | 范围检查 |
| 问"基本性质"，facts 写"表示方法" | 未理解语义边界 | 一致性检查 |
| 超纲问题（积分不在高中教材） | 不清楚教材范围 | 一致性检查 |
| 跨册题缺少某个 source | 多 source 拆分不全 | 跨册专项检查 |
| evidence 指向不相关内容 | 多册关联判断错误 | 证据页+跨册检查 |

### 12.2 高效构建流程

```
Step 1: AI 批量生成 retrieval_truth
        ↓ （生成时注入 11 节约束）
Step 2: 自动化校验（Layer A 结构 + Layer B 规则）
        → validate_retrieval_truth.py
        → 不通过直接打回重生成
        ↓
Step 3: 人工复核（Layer C-H）
        → 按 review_checklist_retrieval.md 逐条检查
        → C 证据页：对照 Chroma/PDF 判断是否正文页
        → D 范围：是否覆盖核心知识、是否过宽
        → E 一致性：question/truth/facts 三者对齐
        → F 跨册：每个 source 是否有独立证据
        → G 红灯信号：目录页/习题页/只是"相关"/问A证B
        → H 过线标准：结构合法 + 原文可证 + 可稳定支撑 hit/miss
        ↓
Step 4: 修复不通过条目
        ↓
Step 5: 抽样复验（随机 15-20 条），通过率 ≥ 90% → 整体可信
```

### 12.3 AI 生成约束

AI 批量生成 retrieval_truth 时，prompt 中应明确注入以下约束以减少下游错误：

1. evidence.page 必须指向正文内容页，排除目录/章首/习题/总结页
2. source 范围 ≤ 15 页，能小就不要大
3. must_include_facts 必须与 question 所问的方面精确对应
4. 跨册题必须为每个来源提供独立 evidence
5. 问题主题不在 5 本教材范围内的，标记 not_in_textbook=true

### 12.4 人工复核效率原则

- Layer A+B 全自动化，人工不花时间
- 人工 100% 时间花在 Layer C/D/E/F（内容判断）
- 复核标准只有一个：**这条数据能不能稳定支撑 hit/miss 判断**
- 拿不准时用这个标准一卡就清楚：不能稳定支撑 → 不通过

### 12.5 参考文档

| 文件 | 用途 |
|------|------|
| `evals/quality_standard_retrieval.md` | 质量标准定义（4 层，什么是"正确"） |
| `evals/review_checklist_retrieval.md` | 操作清单（A-H，怎么逐条检查） |
| `evals/labeling_guide_retrieval.md`（本文件） | 标注规则（怎么标） |

三者关系：本文件教你"怎么标"，quality standard 定义"什么算对"，checklist 告诉你"怎么验"。

---

## 13. 版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.0 | 2026-05-13 | 初始版本 |
| v2.0 | 2026-05-13 | 新增第 11 节（证据页选择规则）、第 12 节（全量构建方法论）；第 4 节补充范围精确性要求；第 9 节补充跨册题和一致性约束 |
