---
date: 2026-05-12
type: tech_selection
status: decided
requirement_cycle: R003
architecture_impact: false
supersedes: null
---

# Prompt 格式重构方案

## 背景

`generate.py` 的 `_build_prompt()` 将指令、参考资料、历史对话、用户问题全部拼成一个巨型字符串，放入单条 user message。需要重构为标准多轮 messages 格式（system/user/assistant 角色）。

## 方案对比

### 方案 A: Content array (多 text part)

```python
{"role": "user", "content": [
    {"type": "text", "text": "参考资料：\n{chunks}"},
    {"type": "text", "text": "问题：{query}"},
]}
```

- 优势：结构化数据，代码层面易维护
- 劣势：模型是否能识别 text part 边界取决于具体模型实现
- 适用条件：模型明确支持 text part 边界识别

### 方案 B: XML 标签 in string

```python
{"role": "user", "content": "<context>\n{chunks}\n</context>\n\n<question>\n{query}\n</question>"}
```

- 优势：模型可见 token 边界，跨模型通用
- 劣势：字符串拼接，代码可读性不如结构化数据
- 适用条件：模型不支持 text part 边界时的备选方案

### 方案 C: 分开多条 message

```python
{"role": "system", "content": "参考资料：\n{chunks}"},
{"role": "user", "content": "{query}"},
```

- 优势：role 层面区分
- 劣势：system 权重过高，模型会过度依赖检索结果；多轮对话时 chunks 更新不自然
- 适用条件：不推荐

## 决策

- 选择：方案 A（Content array），结合 system message 承载指令
- 理由：
  1. glm-5.1 via newapi 已验证支持 text part 边界识别
  2. 结构化数据从代码维护角度更优（客户端开发视角）
  3. 与 Claude Code 等 AI 应用的实践一致
  4. 不需要额外 XML 标签
- 前提条件：glm-5.1 + newapi 环境下 content array text part 可被模型识别
- 风险：若后续切换模型不支持 text part 边界，需回退到方案 B（XML string）

## 最终结构

```python
messages = [
    {"role": "system", "content": "你是一个高中数学教学助手。只根据参考资料回答..."},
    # 历史对话（如果有）
    {"role": "user", "content": "之前的问题"},
    {"role": "assistant", "content": "之前的回答"},
    # 当前请求：上下文和问题通过 content array 分开
    {"role": "user", "content": [
        {"type": "text", "text": f"参考资料：\n{chunks}"},
        {"type": "text", "text": f"问题：{query}"},
    ]},
]
```

## 架构影响

无。只修改 `generate.py` 内部 prompt 构建逻辑，不影响 API 接口和 LangGraph 图结构。

## 后续动作

- 进入 xlfoundry-plan 时，作为第一个优化任务拆解
