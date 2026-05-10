"""
Intent Prompt 模板模块。

生成意图分类提示，用于判断用户查询的意图类型。
支持 {query}, {chunks} 变量替换。
"""

INTENT_CATEGORIES = {
    "math_concept": "数学概念查询，包括定义、定理、公式说明等。用户想要了解某个数学概念的含义或定义。",
    "math_reasoning": "数学推理/证明查询，包括解题步骤、公式推导、证明过程等。用户需要具体的解题或推理帮助。",
    "math_image": "数学图像/图形查询，包括函数图像绘制、几何图形描述、图形变换等。用户关心数学对象的视觉表示。",
    "chitchat": "问候、能力询问、身份询问等非知识性交互。如你好、hi、你会什么、你是谁、你能做什么等。",
    "out_of_scope": "超出范围的查询，包括非数学问题、超纲内容、与高中数学无关的话题等。",
}


def intent_prompt(query: str, chunks: str, history: str = "") -> str:
    """生成 Intent Prompt。

    根据用户查询、对话历史和检索到的内容，判断查询的意图类别。

    Args:
        query: 用户查询文本。
        chunks: 检索到的文档片段（可选，用于辅助判断）。
        history: 对话历史文本（可选，用于理解追问语境）。

    Returns:
        格式化后的 Intent Prompt 字符串。
    """
    categories_text = "\n".join(
        f"- **{key}**: {desc}"
        for key, desc in INTENT_CATEGORIES.items()
    )

    chunks_section = ""
    if chunks.strip():
        chunks_section = f"""
## 检索到的参考内容

{chunks}"""

    history_section = ""
    if history.strip():
        history_section = f"""
## 对话历史（重要上下文）

{history}

**注意**：如果对话历史中包含数学讨论，用户当前查询是对之前回答的追问、质疑、补充说明或要求展开（如"确认一下""再详细说说""你确定吗""举个例子"等），应归为 math_concept 或 math_reasoning，而不是 chitchat 或 out_of_scope。"""

    prompt = f"""你是一个意图分类器。请根据用户查询和上下文判断其意图类别。

## 意图类别

{categories_text}

## 用户查询

{query}
{chunks_section}{history_section}

## 分类规则（优先级从高到低）

1. **追问识别**：如果对话历史中有数学讨论，且当前查询是对之前回答的追问、确认、补充要求，应归为对应的数学意图（math_concept / math_reasoning / math_image）。
2. **独立判断**：如果没有对话历史，或当前查询与历史讨论无关，则仅根据查询本身判断。
3. **chitchat 仅限问候**：只有问候语（你好、hi 等）和能力/身份询问（你是谁、你能做什么等）才归为 chitchat。
4. **out_of_scope 仅限无关话题**：只有明确与高中数学无关的话题才归为 out_of_scope。

## 输出要求

请返回一个 JSON 对象，格式如下：

```json
{{
  "intent": "类别名称",
  "confidence": 0.95,
  "reasoning": "分类理由的简要说明"
}}
```

其中：
- `intent` 必须是以下之一：math_concept、math_reasoning、math_image、chitchat、out_of_scope
- `confidence` 是 0 到 1 之间的浮点数，表示分类置信度
- `reasoning` 是简要的分类理由

只输出 JSON，不要包含其他内容。"""
    return prompt
