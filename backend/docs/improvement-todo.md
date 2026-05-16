# RAG 系统改进待办清单

> 基于 RAG 系统性学习过程中发现的问题和缺失功能
> 创建时间：2026-05-11

---

## 一、LLM 调用问题

### 1.1 Prompt 格式：应使用标准多轮 messages 格式

**当前问题**：

`generate.py` 的 `_build_prompt()` 把所有内容（角色定义 + Context + 历史 + 问题）拼成一条巨型字符串，作为单条 user message 发给 LLM。

```python
# 当前做法 (llm.py:83)
messages=[{"role": "user", "content": prompt}]  # 一条巨型 user message
```

**问题影响**：
- LLM 分不清哪些是指令、哪些是参考资料、哪些是历史对话
- 丢失了 system/user/assistant 角色区分能力（LLM 对 system 指令遵循更强）
- 对话历史越长，prompt 越大，LLM 注意力被稀释

**改进方案**：

```python
messages=[
    {"role": "system", "content": "角色定义 + 引用规范 + 场景约束"},         # 不变的指令
    {"role": "system", "content": f"检索到的教材内容：{chunks}"},           # 每轮变化的 Context
    {"role": "user", "content": "等比数列求和公式是什么？"},                 # 真实历史
    {"role": "assistant", "content": "等比数列前n项和公式为..."},
    {"role": "user", "content": "它怎么推导的？"},                          # 当前问题
]
```

**涉及文件**：
- `app/agent/llm.py` — `call_llm()` 和 `async_call_llm_stream()`
- `app/agent/nodes/generate.py` — `_build_prompt()` 和 `_build_messages()`
- `app/agent/prompts/system.py` — `system_prompt()` 需要拆分为 system 指令和 context 部分
- `app/agent/prompts/rewrite.py` — rewrite 节点同理
- `app/agent/prompts/intent.py` — intent 节点同理

---

## 二、评估缺失功能

### 2.0 离线评估（入库前验证数据质量）

| 指标 | 说明 | 优先级 |
|------|------|--------|
| 解析完整性检查 | 检查解析后文本的覆盖率、丢页率（当前人工抽检） | P1 |
| 切割质量检查 | 检查切点是否合理、有无句子断裂（当前人工抽检） | P1 |

**当前状态**：清洗验证有实验数据（必修第二册2026处乱码全消除），三层测试覆盖有单元测试。但解析完整性和切割质量依赖人工抽检，没有自动化脚本。

**改进方案**：
- 解析完整性：入库后统计每页提取文本长度，低于阈值的自动告警
- 切割质量：随机抽样 chunk，检查是否包含完整句子（首尾不是断句中间）

**实现位置**：新增 `scripts/check_data_quality.py`

### 2.1 检索质量指标（L1 缺失）

| 指标 | 说明 | 优先级 |
|------|------|--------|
| Precision@K | 前K个结果里有多少是相关的（查准率） | P1 |
| Recall@K | 所有相关文档里找到了多少（查全率） | P1 |
| NDCG@K | 考虑排序位置的综合指标，比 HitRate 更细粒度 | P2 |

**当前状态**：只有 HitRate@5 和 MRR，缺少查准率和查全率

**实现位置**：`evals/rag_evaluator.py` 的 `evaluate_retrieval()` 方法

### 2.2 生成质量指标（L2 缺失）

| 指标 | 说明 | 优先级 |
|------|------|--------|
| Answer Correctness | 答案和标准答案的接近程度（语义+事实） | P0 |
| Answer Similarity | 答案和标准答案的 embedding 余弦相似度 | P2 |

**当前状态**：有 Faithfulness、ContextRecall、Answer Relevancy、Context Precision，缺少答案正确性

**实现位置**：`evals/rag_evaluator.py` 的 `evaluate_rag()` 方法

### 2.3 决策质量指标（L3 缺失）

| 指标 | 说明 | 优先级 |
|------|------|--------|
| 引用准确率 | 检查 citation 的书名/章节/页码是否正确 | P0 |

**当前状态**：Golden Dataset 里有 `citation_accuracy_rule` 字段，但没有单独跑引用准确率评估

**实现位置**：`evals/rag_evaluator.py` 的 `evaluate_decisions()` 方法

### 2.4 多轮对话评估（L4 已完成）

| 指标 | 说明 | 状态 |
|------|------|------|
| 追问意图准确率 | 追问是否被正确识别 | ✅ 100% |
| 追问路由准确率 | 是否走了追问路径 | ✅ 100% |
| LLM-as-Judge | LLM给回答打分(1-5) | ✅ 综合均分4.38/5 |

**当前状态**：L4 评估已全部完成，无缺失项。

**评估脚本**：`evals/run_followup_eval.py`

### 2.5 持续监控（生产必备）

| 功能 | 说明 | 优先级 |
|------|------|--------|
| 用户反馈收集 | 点赞/踩，持续优化数据源 | P1 |
| A/B 测试 | 对比不同检索策略的线上效果 | P1 |
| 延迟监控 | 检索/生成各阶段耗时（P50/P95/P99） | P1 |
| 成本监控 | API 调用次数和费用追踪 | P2 |
| 可观测性平台 | LangSmith / Arize Phoenix 集成 | P2 |

**当前状态**：完全没有监控能力，上线后无法发现退化

---

## 三、优先级排序

| 优先级 | 改进项 | 预估工作量 |
|--------|--------|-----------|
| P0 | Prompt 格式改为标准多轮 messages | 中（涉及 llm.py + generate.py + prompts/） |
| P0 | 引用准确率评估 | 小（golden_dataset 已有规则） |
| P0 | Answer Correctness 指标 | 小（Ragas 内置支持） |
| P1 | 解析完整性检查脚本 | 小（新增 check_data_quality.py） |
| P1 | 切割质量检查脚本 | 小 |
| P1 | Precision@K / Recall@K | 小 |
| P1 | 延迟监控 | 中 |
| P1 | 用户反馈收集 | 中（前端+后端） |
| P2 | NDCG@K | 小 |
| P2 | 可观测性平台集成 | 中 |
