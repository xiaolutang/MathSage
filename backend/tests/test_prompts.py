"""
Prompt 模板单元测试。

测试覆盖：
1. System Prompt 包含角色定义、输出格式、引用规范、场景边界约束
2. System Prompt 支持变量替换 ({history}, {query}, {chunks})
3. Rewrite Prompt 能处理代词消解（'它' → 具体名词）
4. Rewrite Prompt 支持 {history}, {query} 变量替换
5. Intent Prompt 支持 4 种分类 (math_concept/math_reasoning/math_image/out_of_scope)
6. Intent Prompt 要求 LLM 返回 JSON {intent, confidence, reasoning}
7. Intent Prompt 支持 {query}, {chunks} 变量替换
8. 所有 Prompt 函数返回格式化后的字符串
"""

import sys
import os
import json

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestSystemPrompt:
    """System Prompt 模板测试。"""

    def test_system_prompt_returns_string(self):
        """system_prompt() 应返回字符串。"""
        from app.agent.prompts.system import system_prompt

        result = system_prompt(
            history="",
            query="什么是极限？",
            chunks="教材内容片段",
        )
        assert isinstance(result, str)
        assert len(result) > 0

    def test_system_prompt_contains_role_definition(self):
        """System Prompt 应包含角色定义（高中数学教材 AI 助教）。"""
        from app.agent.prompts.system import system_prompt

        result = system_prompt(
            history="",
            query="测试",
            chunks="测试片段",
        )
        assert "高中数学" in result
        assert "助教" in result

    def test_system_prompt_contains_output_format(self):
        """System Prompt 应包含输出格式说明（Markdown + LaTeX）。"""
        from app.agent.prompts.system import system_prompt

        result = system_prompt(
            history="",
            query="测试",
            chunks="测试片段",
        )
        assert "Markdown" in result
        assert "LaTeX" in result
        assert "$" in result or "$$" in result

    def test_system_prompt_contains_citation_rule(self):
        """System Prompt 应包含引用规范（标注引用来源 [1] [2]，文末引用列表）。"""
        from app.agent.prompts.system import system_prompt

        result = system_prompt(
            history="",
            query="测试",
            chunks="测试片段",
        )
        assert "引用" in result
        assert "[1]" in result or "[2]" in result or "来源" in result

    def test_system_prompt_contains_boundary_constraint(self):
        """System Prompt 应包含场景边界约束（拒绝回答超纲问题等）。"""
        from app.agent.prompts.system import system_prompt

        result = system_prompt(
            history="",
            query="测试",
            chunks="测试片段",
        )
        # 应包含某种边界/范围约束关键词
        assert "数学" in result
        has_boundary = any(
            kw in result for kw in ["超纲", "超出范围", "边界", "约束", "限制", "仅限", "拒绝"]
        )
        assert has_boundary, "System Prompt 缺少场景边界约束"

    def test_system_prompt_variable_replacement_query(self):
        """System Prompt 应替换 {query} 变量。"""
        from app.agent.prompts.system import system_prompt

        result = system_prompt(
            history="",
            query="什么是椭圆的标准方程？",
            chunks="",
        )
        assert "什么是椭圆的标准方程？" in result
        # 未替换的占位符不应出现
        assert "{query}" not in result

    def test_system_prompt_variable_replacement_history(self):
        """System Prompt 应替换 {history} 变量。"""
        from app.agent.prompts.system import system_prompt

        history_text = "用户：什么是椭圆？\n助手：椭圆是圆锥曲线的一种。"
        result = system_prompt(
            history=history_text,
            query="它有哪些性质？",
            chunks="",
        )
        assert history_text in result
        assert "{history}" not in result

    def test_system_prompt_variable_replacement_chunks(self):
        """System Prompt 应替换 {chunks} 变量。"""
        from app.agent.prompts.system import system_prompt

        chunks_text = "【来源：数学教材 第3章 P45】椭圆的标准方程为..."
        result = system_prompt(
            history="",
            query="测试",
            chunks=chunks_text,
        )
        assert chunks_text in result
        assert "{chunks}" not in result

    def test_system_prompt_empty_history_handled(self):
        """当 history 为空时，Prompt 不应包含空对话标记。"""
        from app.agent.prompts.system import system_prompt

        result = system_prompt(
            history="",
            query="什么是函数？",
            chunks="片段",
        )
        # 不应有残留的 {history} 占位符
        assert "{history}" not in result

    def test_system_prompt_citation_format_with_book_chapter_page(self):
        """System Prompt 应要求引用格式包含书名+章节+页码。"""
        from app.agent.prompts.system import system_prompt

        result = system_prompt(
            history="",
            query="测试",
            chunks="测试片段",
        )
        # 引用规范应提及书名、章节、页码相关信息
        has_citation_detail = any(
            kw in result for kw in ["书名", "章节", "页码", "书", "章", "页"]
        )
        assert has_citation_detail, "System Prompt 引用规范缺少书名/章节/页码要求"


class TestRewritePrompt:
    """Rewrite Prompt 模板测试。"""

    def test_rewrite_prompt_returns_string(self):
        """rewrite_prompt() 应返回字符串。"""
        from app.agent.prompts.rewrite import rewrite_prompt

        result = rewrite_prompt(
            history="用户：什么是椭圆？",
            query="它有哪些性质？",
        )
        assert isinstance(result, str)
        assert len(result) > 0

    def test_rewrite_prompt_contains_history(self):
        """Rewrite Prompt 应包含对话历史。"""
        from app.agent.prompts.rewrite import rewrite_prompt

        history_text = "用户：什么是椭圆？\n助手：椭圆是到两定点距离之和为常数的点的轨迹。"
        result = rewrite_prompt(
            history=history_text,
            query="它有哪些性质？",
        )
        assert history_text in result
        assert "{history}" not in result

    def test_rewrite_prompt_contains_query(self):
        """Rewrite Prompt 应包含当前查询。"""
        from app.agent.prompts.rewrite import rewrite_prompt

        result = rewrite_prompt(
            history="用户：什么是椭圆？",
            query="它的标准方程是什么？",
        )
        assert "它的标准方程是什么？" in result
        assert "{query}" not in result

    def test_rewrite_prompt_mentions_pronoun_resolution(self):
        """Rewrite Prompt 应提及代词消解或指代消解。"""
        from app.agent.prompts.rewrite import rewrite_prompt

        result = rewrite_prompt(
            history="用户：什么是椭圆？",
            query="它有哪些性质？",
        )
        has_pronoun_hint = any(
            kw in result for kw in ["代词", "指代", "消解", "替换", "上下文", "指代词"]
        )
        assert has_pronoun_hint, "Rewrite Prompt 缺少代词消解相关指导"

    def test_rewrite_prompt_handles_pronoun_example(self):
        """Rewrite Prompt 应能处理代词消解场景（如'它' → '椭圆'）。"""
        from app.agent.prompts.rewrite import rewrite_prompt

        # 给出含有代词的上下文，Prompt 应指导 LLM 进行消解
        result = rewrite_prompt(
            history="用户：什么是椭圆？\n助手：椭圆是圆锥曲线的一种。",
            query="它有哪些性质？",
        )
        # Prompt 应包含历史上下文和当前查询，以便 LLM 进行代词消解
        assert "椭圆" in result
        assert "它有哪些性质？" in result

    def test_rewrite_prompt_no_unreplaced_placeholders(self):
        """Rewrite Prompt 不应有未替换的占位符。"""
        from app.agent.prompts.rewrite import rewrite_prompt

        result = rewrite_prompt(
            history="用户：什么是函数？",
            query="它的图像怎么画？",
        )
        assert "{history}" not in result
        assert "{query}" not in result

    def test_rewrite_prompt_instructs_rewrite_task(self):
        """Rewrite Prompt 应明确要求重写/改写任务。"""
        from app.agent.prompts.rewrite import rewrite_prompt

        result = rewrite_prompt(
            history="用户：什么是椭圆？",
            query="它有哪些性质？",
        )
        has_rewrite_instruction = any(
            kw in result for kw in ["重写", "改写", "改述", "重述", "rewrite", "重写为"]
        )
        assert has_rewrite_instruction, "Rewrite Prompt 缺少重写任务指令"


class TestIntentPrompt:
    """Intent Prompt 模板测试。"""

    def test_intent_prompt_returns_string(self):
        """intent_prompt() 应返回字符串。"""
        from app.agent.prompts.intent import intent_prompt

        result = intent_prompt(
            query="什么是极限？",
            chunks="",
        )
        assert isinstance(result, str)
        assert len(result) > 0

    def test_intent_prompt_mentions_four_categories(self):
        """Intent Prompt 应提及 4 种意图分类。"""
        from app.agent.prompts.intent import intent_prompt

        result = intent_prompt(
            query="什么是极限？",
            chunks="",
        )
        assert "math_concept" in result
        assert "math_reasoning" in result
        assert "math_image" in result
        assert "out_of_scope" in result

    def test_intent_prompt_requires_json_output(self):
        """Intent Prompt 应要求返回 JSON 格式 {intent, confidence, reasoning}。"""
        from app.agent.prompts.intent import intent_prompt

        result = intent_prompt(
            query="测试",
            chunks="",
        )
        assert "JSON" in result or "json" in result
        assert "intent" in result
        assert "confidence" in result
        assert "reasoning" in result

    def test_intent_prompt_variable_replacement_query(self):
        """Intent Prompt 应替换 {query} 变量。"""
        from app.agent.prompts.intent import intent_prompt

        result = intent_prompt(
            query="请证明勾股定理",
            chunks="",
        )
        assert "请证明勾股定理" in result
        assert "{query}" not in result

    def test_intent_prompt_variable_replacement_chunks(self):
        """Intent Prompt 应替换 {chunks} 变量。"""
        from app.agent.prompts.intent import intent_prompt

        chunks_text = "检索到的数学内容片段"
        result = intent_prompt(
            query="测试",
            chunks=chunks_text,
        )
        assert chunks_text in result
        assert "{chunks}" not in result

    def test_intent_prompt_no_unreplaced_placeholders(self):
        """Intent Prompt 不应有未替换的占位符。"""
        from app.agent.prompts.intent import intent_prompt

        result = intent_prompt(
            query="什么是导数？",
            chunks="相关内容",
        )
        assert "{query}" not in result
        assert "{chunks}" not in result

    def test_intent_prompt_classifies_math_concept(self):
        """Intent Prompt 应包含对 math_concept 分类的描述。"""
        from app.agent.prompts.intent import intent_prompt

        result = intent_prompt(
            query="什么是极限？",
            chunks="",
        )
        # 应包含对数学概念查询的描述
        has_concept_desc = any(
            kw in result for kw in ["概念", "定义", "定理", "公式"]
        )
        assert has_concept_desc, "Intent Prompt 缺少 math_concept 分类描述"

    def test_intent_prompt_classifies_math_reasoning(self):
        """Intent Prompt 应包含对 math_reasoning 分类的描述。"""
        from app.agent.prompts.intent import intent_prompt

        result = intent_prompt(
            query="测试",
            chunks="",
        )
        has_reasoning_desc = any(
            kw in result for kw in ["推理", "证明", "解题", "推导", "步骤"]
        )
        assert has_reasoning_desc, "Intent Prompt 缺少 math_reasoning 分类描述"

    def test_intent_prompt_classifies_math_image(self):
        """Intent Prompt 应包含对 math_image 分类的描述。"""
        from app.agent.prompts.intent import intent_prompt

        result = intent_prompt(
            query="测试",
            chunks="",
        )
        has_image_desc = any(
            kw in result for kw in ["图像", "图形", "画图", "几何", "函数图"]
        )
        assert has_image_desc, "Intent Prompt 缺少 math_image 分类描述"

    def test_intent_prompt_classifies_out_of_scope(self):
        """Intent Prompt 应包含对 out_of_scope 分类的描述。"""
        from app.agent.prompts.intent import intent_prompt

        result = intent_prompt(
            query="测试",
            chunks="",
        )
        has_oos_desc = any(
            kw in result for kw in ["超出", "超纲", "非数学", "无关", "范围外"]
        )
        assert has_oos_desc, "Intent Prompt 缺少 out_of_scope 分类描述"


class TestPromptIntegration:
    """Prompt 模块集成测试。"""

    def test_all_modules_importable(self):
        """三个 Prompt 模块应均可导入。"""
        from app.agent.prompts.system import system_prompt
        from app.agent.prompts.rewrite import rewrite_prompt
        from app.agent.prompts.intent import intent_prompt

        assert callable(system_prompt)
        assert callable(rewrite_prompt)
        assert callable(intent_prompt)

    def test_full_pipeline_prompt_chain(self):
        """模拟完整 Prompt 链路：Intent → Rewrite → System。"""
        from app.agent.prompts.intent import intent_prompt
        from app.agent.prompts.rewrite import rewrite_prompt
        from app.agent.prompts.system import system_prompt

        query = "它有哪些性质？"
        history = "用户：什么是椭圆？\n助手：椭圆是圆锥曲线的一种。"
        chunks = "【数学教材 第三章 P45】椭圆的基本性质..."

        # Step 1: 意图分类
        intent_result = intent_prompt(query=query, chunks=chunks)
        assert isinstance(intent_result, str)
        assert "math_concept" in intent_result

        # Step 2: 查询重写
        rewrite_result = rewrite_prompt(history=history, query=query)
        assert isinstance(rewrite_result, str)
        assert "椭圆" in rewrite_result

        # Step 3: 系统提示生成
        system_result = system_prompt(
            history=history,
            query=query,
            chunks=chunks,
        )
        assert isinstance(system_result, str)
        assert "高中数学" in system_result
