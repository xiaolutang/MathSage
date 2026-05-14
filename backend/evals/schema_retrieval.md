# 检索评估数据 Schema 文档 (Retrieval Schema Documentation)

> 版本: v1.0 | 配套文件: schema_retrieval.json（机器可读 JSON Schema） | 更新日期: 2026-05-13

## 1. 概述

本文档是 `schema_retrieval.json` 的人类可读版本，描述检索评估数据集的完整数据结构。
**机器可读校验的唯一来源是 `schema_retrieval.json`**，本文档仅作参考。

---

## 2. 顶层结构

每条数据记录包含以下字段：

| 字段 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `id` | string | 是 | - | 问题唯一标识，格式 `qXXX` |
| `question` | string | 是 | - | 问题文本 |
| `category` | string | 是 | - | 问题分类，枚举值见下文 |
| `expected_intent` | string | 是 | - | 期望意图分类，枚举值见下文 |
| `difficulty` | string | 是 | - | 难度等级 |
| `retrieval_truth` | object | 是 | - | 检索真值（核心字段） |
| `evidence` | array | 是 | - | 标注证据列表 |
| `must_include_facts` | array | 否 | [] | AI 草稿辅助用的核心事实关键词 |
| `not_in_textbook` | boolean | 是 | false | 是否教材外问题 |
| `status` | string | 否 | "active" | 数据状态 |
| `review_notes` | string | 否 | null | 人工复核备注 |

### 2.1 category 枚举

| 值 | 含义 |
|----|------|
| `概念` | 数学概念定义题 |
| `推理` | 推理计算题 |
| `看图` | 图像识别题 |
| `跨册` | 跨多册教材的综合题 |
| `chitchat` | 闲聊题 |
| `边界` | 教材外/边界测试题 |

### 2.2 expected_intent 枚举

| 值 | 含义 |
|----|------|
| `math_concept` | 数学概念查询 |
| `math_reasoning` | 数学推理 |
| `math_image` | 图像相关查询 |
| `chitchat` | 闲聊意图 |
| `out_of_scope` | 教材范围外 |

### 2.3 difficulty 枚举

| 值 | 含义 |
|----|------|
| `easy` | 简单 |
| `medium` | 中等 |
| `hard` | 困难 |

### 2.4 status 枚举

| 值 | 含义 |
|----|------|
| `active` | 活跃，参与评估 |
| `deprecated` | 已废弃 |
| `draft` | 草稿，待确认 |

---

## 3. retrieval_truth 结构

`retrieval_truth` 是检索评估的核心字段，定义了检索结果的期望命中标准。

```json
{
  "mode": "ANY | ALL",
  "sources": [
    {
      "book": "string (法定书名)",
      "page_start": "integer (PDF页码)",
      "page_end": "integer (PDF页码)",
      "required": "boolean"
    }
  ]
}
```

### 3.1 mode 字段

| 值 | 含义 |
|----|------|
| `ANY` | 命中 sources 中任一即算成功 |
| `ALL` | 必须命中所有 required=true 的 source |

**注意**：`PRIMARY_FALLBACK` 不在本轮 schema 中定义，后续版本扩展。

### 3.2 sources 数组

每个 source 元素：

| 字段 | 类型 | 必填 | 约束 | 说明 |
|------|------|------|------|------|
| `book` | string | 是 | 必须为 5 本法定书名之一 | 教材名（短名） |
| `page_start` | integer | 是 | >= 1 | 起始 PDF 页码 |
| `page_end` | integer | 是 | >= page_start | 结束 PDF 页码 |
| `required` | boolean | 是 | - | 是否为必要来源 |

#### 3.2.1 法定书名（book 枚举）

- `必修第一册`
- `必修第二册`
- `选择性必修第一册`
- `选择性必修第二册`
- `选择性必修第三册`

#### 3.2.2 约束规则

- 当 `not_in_textbook = true` 时，`sources` 必须为空数组
- 当 `not_in_textbook = false` 时，`sources` 至少包含 1 个元素
- `page_end - page_start + 1` 原则上不超过 30（超出需 review_notes 说明）
- ALL 模式下至少有 1 个 `required = true` 的 source

---

## 4. evidence 结构

`evidence` 数组记录标注的证据信息，每个元素：

```json
{
  "page": 50,
  "source_index": 0,
  "confidence": "high",
  "source": "pdf_verified"
}
```

| 字段 | 类型 | 必填 | 约束 | 说明 |
|------|------|------|------|------|
| `page` | integer | 是 | >= 1 | 证据所在的 PDF 页码 |
| `source_index` | integer | 是 | >= 0, < sources.length | 对应 `sources` 数组的下标 |
| `confidence` | string | 是 | 枚举: high / medium / low | 标注置信度 |
| `source` | string | 是 | 枚举: pdf_verified / ai_draft / manual / retrieval_verified / chroma_verified | 证据来源 |

### 4.1 source_index 关联规则

- `source_index` 指向 `retrieval_truth.sources` 数组的下标（0-based）
- `evidence.page` 必须落在对应 source 的 `page_start ~ page_end` 范围内
- 一个 source 可以有多个 evidence（多处证据）

### 4.2 confidence 含义

| 值 | 含义 |
|----|------|
| `high` | 人工在 PDF 中确认过该页确实包含目标内容 |
| `medium` | 大概率包含目标内容，但未逐一确认 |
| `low` | 粗略估计的页码范围 |

### 4.3 source 类型含义

| 值 | 含义 |
|----|------|
| `pdf_verified` | 从 PDF 中人工验证 |
| `ai_draft` | AI 辅助生成的草稿标注 |
| `manual` | 纯人工标注（无 AI 辅助） |
| `retrieval_verified` | 基于检索结果验证 |
| `chroma_verified` | 基于 Chroma chunk 内容验证 |

---

## 5. must_include_facts 结构

`must_include_facts` 是字符串数组，用于 AI 草稿辅助标注：

```json
"must_include_facts": ["函数定义", "y=f(x)", "定义域", "值域"]
```

| 规则 | 说明 |
|------|------|
| 类型 | `string[]` |
| 默认值 | `[]` |
| 用途 | 列出问题涉及的核心事实关键词，辅助 AI 草稿标注和后续质量检查 |
| 非必填 | 仅供辅助参考，不参与自动化评估指标计算 |

---

## 6. 旧字段（Legacy）

以下字段存在于 `golden_dataset.json` 中，但标记为 legacy，不作为检索评估依据：

| 字段 | 类型 | 替代 |
|------|------|------|
| `expected_sources` | array | `retrieval_truth.sources` |
| `source_pages` | array | `retrieval_truth.sources[].page_start/page_end` |
| `relevant_chunk_ids` | array | `retrieval_truth.sources` |
| `citation_accuracy_rule` | string | `retrieval_truth` + `must_include_facts` |
| `formula_correctness_rule` | string | 不属于检索评估范围 |
| `ground_truth_answer` | string | 不属于检索评估范围 |
| `intent` | string | 使用 `expected_intent` |

---

## 7. 数据归属与版本

| 文件 | 角色 | 说明 |
|------|------|------|
| `golden_dataset.json` | 权威来源 | question / category / expected_intent 等基础字段 |
| `golden_dataset_retrieval_v1.json` | v1 overlay | 在 golden_dataset.json 基础上追加 retrieval_truth 字段，id 1:1 对齐 |

v1 数据生成规则：
1. 读取 `golden_dataset.json` 全部记录
2. 为每条记录追加 `retrieval_truth` / `evidence` / `must_include_facts` / `not_in_textbook` 字段
3. 保留旧字段不删除（标记为 legacy）
4. 输出到 `golden_dataset_retrieval_v1.json`
