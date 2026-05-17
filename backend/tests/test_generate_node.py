"""
generate_node 和 reject_node 单元测试。

测试覆盖：
1. 标准 messages 格式组装（system / history / user content array）
2. 引用提取和格式化（从 retrieved_chunks 生成 Citation 列表）
3. LLM 调用超时/异常时的降级策略
4. 空检索结果时的回答
5. reject_node 输出固定拒绝消息
6. 输出更新 AgentState（messages、answer、citations）
7. RerankResult 真实数据格式（metadata dict 嵌套结构）
"""

import sys
import os
from unittest.mock import patch, MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from langchain_core.messages import HumanMessage, AIMessage

from app.agent.state import AgentState, Citation, IntentEnum, default_agent_state


def _make_state_with_chunks(
    query: str = "什么是导数？",
    chunks: list | None = None,
    history_messages: list | None = None,
) -> dict:
    """构造包含检索结果的测试状态。"""
    state = default_agent_state(query=query)

    if chunks is None:
        chunks = [
            {
                "source_book": "高中数学（必修一）",
                "chapter": "第三章 函数",
                "section": "3.1 导数的概念",
                "page": 45,
                "chunk_type": "text",
                "text": "导数是函数在某一点处的瞬时变化率。",
            },
            {
                "source_book": "高中数学（必修一）",
                "chapter": "第三章 函数",
                "section": "3.2 导数的运算",
                "page": 52,
                "chunk_type": "formula",
                "text": "常用导数公式: $(x^n)' = nx^{n-1}$",
            },
        ]
    state["retrieved_chunks"] = chunks

    if history_messages:
        state["messages"] = history_messages + state["messages"]

    return state


# ---------------------------------------------------------------------------
# generate_node 测试
# ---------------------------------------------------------------------------


class TestGenerateNodePromptAssembly:
    """标准 messages 格式组装测试。"""

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_messages_contain_system_role(self, mock_llm):
        """messages 应包含 system role 的角色定义内容。"""
        from app.agent.nodes.generate import generate_node

        mock_llm.return_value = "导数是函数在某一点处的瞬时变化率。"

        state = _make_state_with_chunks()
        generate_node(state)

        # 验证 LLM 收到的 messages 包含 system 消息
        call_args = mock_llm.call_args
        messages = call_args[0][0]
        system_msg = messages[0]
        assert system_msg["role"] == "system"
        assert "高中数学" in system_msg["content"]

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_messages_contain_retrieved_context(self, mock_llm):
        """user message 的 content array 应包含检索到的教材内容。"""
        from app.agent.nodes.generate import generate_node

        mock_llm.return_value = "导数是函数在某一点处的瞬时变化率。"

        state = _make_state_with_chunks()
        generate_node(state)

        call_args = mock_llm.call_args
        messages = call_args[0][0]
        # 最后一条 user message 的 content array
        user_msg = messages[-1]
        content_text = str(user_msg["content"])
        assert "导数是函数在某一点处的瞬时变化率" in content_text
        assert "$(x^n)' = nx^{n-1}$" in content_text

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_messages_contain_current_query(self, mock_llm):
        """user message 的 content array 应包含当前用户查询。"""
        from app.agent.nodes.generate import generate_node

        mock_llm.return_value = "导数的定义如下。"

        state = _make_state_with_chunks(query="什么是导数？")
        generate_node(state)

        call_args = mock_llm.call_args
        messages = call_args[0][0]
        user_msg = messages[-1]
        content_text = str(user_msg["content"])
        assert "什么是导数？" in content_text

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_messages_contain_conversation_history(self, mock_llm):
        """messages 应包含对话历史（user/assistant 交替）。"""
        from app.agent.nodes.generate import generate_node

        mock_llm.return_value = "根据之前的讨论，导数..."

        history = [
            HumanMessage(content="什么是函数？"),
            AIMessage(content="函数是一种映射关系。"),
        ]
        state = _make_state_with_chunks(query="那导数呢？", history_messages=history)
        generate_node(state)

        call_args = mock_llm.call_args
        messages = call_args[0][0]
        # system + 历史(2) + 当前user = 4
        assert len(messages) == 4
        assert messages[1]["role"] == "user"
        assert messages[1]["content"] == "什么是函数？"
        assert messages[2]["role"] == "assistant"
        assert messages[2]["content"] == "函数是一种映射关系。"

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_messages_history_truncated_to_last_10_turns(self, mock_llm):
        """对话历史应截断为最近 10 轮。"""
        from app.agent.nodes.generate import generate_node

        mock_llm.return_value = "回答"

        # 构建 15 轮历史（30 条消息）
        history = []
        for i in range(15):
            history.append(HumanMessage(content=f"问题{i}"))
            history.append(AIMessage(content=f"回答{i}"))

        state = _make_state_with_chunks(query="最新问题", history_messages=history)
        generate_node(state)

        call_args = mock_llm.call_args
        messages = call_args[0][0]
        # system + 20 条历史(10轮) + 当前user = 22
        assert len(messages) == 22
        # 最近的第 14 轮应该存在
        history_contents = [m["content"] for m in messages if m["role"] in ("user", "assistant")]
        assert any("问题14" in str(c) for c in history_contents)
        # 早期历史应被截断
        assert not any("问题0" in str(c) for c in history_contents)

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_messages_no_history_only_system_and_user(self, mock_llm):
        """无对话历史时，messages 仅包含 system + user 两条。"""
        from app.agent.nodes.generate import generate_node

        mock_llm.return_value = "导数是瞬时变化率。"

        state = _make_state_with_chunks(query="什么是导数？")
        generate_node(state)

        call_args = mock_llm.call_args
        messages = call_args[0][0]
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"


class TestGenerateNodeCitationExtraction:
    """引用信息提取测试。"""

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_citations_extracted_from_chunks(self, mock_llm):
        """应从 retrieved_chunks 提取 citation 信息。"""
        from app.agent.nodes.generate import generate_node

        mock_llm.return_value = "导数是函数在某一点处的瞬时变化率 [1]。"

        state = _make_state_with_chunks()
        result = generate_node(state)

        assert "citations" in result
        citations = result["citations"]
        assert len(citations) == 2

        # 验证第一条引用
        assert isinstance(citations[0], Citation)
        assert citations[0].source_book == "高中数学（必修一）"
        assert citations[0].chapter == "第三章 函数"
        assert citations[0].section == "3.1 导数的概念"
        assert citations[0].page == 45
        assert citations[0].chunk_type == "text"

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_citations_empty_when_no_chunks(self, mock_llm):
        """无检索结果时 citations 应为空列表。"""
        from app.agent.nodes.generate import generate_node

        mock_llm.return_value = "抱歉，没有找到相关内容。"

        state = _make_state_with_chunks(chunks=[])
        result = generate_node(state)

        assert result["citations"] == []

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_citation_preview_field(self, mock_llm):
        """citation 的 preview 字段应包含 chunk 的文本预览。"""
        from app.agent.nodes.generate import generate_node

        mock_llm.return_value = "回答内容。"

        state = _make_state_with_chunks()
        result = generate_node(state)

        assert "瞬时变化率" in result["citations"][0].preview


class TestGenerateNodeLLMFailure:
    """LLM 调用异常时的降级策略。"""

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_llm_exception_returns_friendly_error(self, mock_llm):
        """LLM 调用异常时应返回友好的错误消息。"""
        from app.agent.nodes.generate import generate_node, _ERROR_FALLBACK_ANSWER

        mock_llm.side_effect = Exception("LLM service unavailable")

        state = _make_state_with_chunks()
        result = generate_node(state)

        assert result["answer"] == _ERROR_FALLBACK_ANSWER

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_llm_timeout_returns_friendly_error(self, mock_llm):
        """LLM 超时时应返回友好的错误消息。"""
        from app.agent.nodes.generate import generate_node

        mock_llm.side_effect = TimeoutError("Request timed out")

        state = _make_state_with_chunks()
        result = generate_node(state)

        assert "answer" in result
        assert len(result["answer"]) > 0

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_llm_connection_error_returns_friendly_error(self, mock_llm):
        """LLM 连接错误时应返回友好的错误消息。"""
        from app.agent.nodes.generate import generate_node, _ERROR_FALLBACK_ANSWER

        mock_llm.side_effect = ConnectionError("Connection refused")

        state = _make_state_with_chunks()
        result = generate_node(state)

        assert result["answer"] == _ERROR_FALLBACK_ANSWER


class TestGenerateNodeEmptyContext:
    """空检索结果时的回答测试。"""

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_empty_chunks_still_calls_llm(self, mock_llm):
        """空检索结果时仍应调用 LLM 生成回答（由 LLM 自行判断内容不足）。"""
        from app.agent.nodes.generate import generate_node

        mock_llm.return_value = "抱歉，目前没有找到相关的教材内容来回答您的问题。"

        state = _make_state_with_chunks(chunks=[])
        result = generate_node(state)

        mock_llm.assert_called_once()
        assert "answer" in result

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_empty_chunks_no_citations(self, mock_llm):
        """空检索结果时不应有引用。"""
        from app.agent.nodes.generate import generate_node

        mock_llm.return_value = "抱歉，目前没有找到相关的教材内容。"

        state = _make_state_with_chunks(chunks=[])
        result = generate_node(state)

        assert result["citations"] == []


class TestGenerateNodeOutputFormat:
    """输出格式验证。"""

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_output_is_dict(self, mock_llm):
        """输出应为 dict 类型。"""
        from app.agent.nodes.generate import generate_node

        mock_llm.return_value = "导数是瞬时变化率。"

        state = _make_state_with_chunks()
        result = generate_node(state)

        assert isinstance(result, dict)

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_output_has_required_fields(self, mock_llm):
        """输出应包含 messages、answer、citations、needs_video、video_description 字段。"""
        from app.agent.nodes.generate import generate_node

        mock_llm.return_value = "导数是瞬时变化率 [1]。"

        state = _make_state_with_chunks()
        result = generate_node(state)

        assert "messages" in result
        assert "answer" in result
        assert "citations" in result
        assert "needs_video" in result
        assert "video_description" in result

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_messages_contains_ai_reply(self, mock_llm):
        """messages 字段应追加 AI 回复。"""
        from app.agent.nodes.generate import generate_node

        mock_llm.return_value = "导数是瞬时变化率。"

        state = _make_state_with_chunks()
        result = generate_node(state)

        assert len(result["messages"]) == 1
        assert isinstance(result["messages"][0], AIMessage)
        assert result["messages"][0].content == "导数是瞬时变化率。"

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_answer_matches_llm_response(self, mock_llm):
        """answer 字段应等于 LLM 返回的文本。"""
        from app.agent.nodes.generate import generate_node

        expected_answer = "导数的定义是函数在某一点处的瞬时变化率。\n\n$$f'(x) = \\lim_{h \\to 0} \\frac{f(x+h) - f(x)}{h}$$"
        mock_llm.return_value = expected_answer

        state = _make_state_with_chunks()
        result = generate_node(state)

        assert result["answer"] == expected_answer

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_markdown_latex_in_response(self, mock_llm):
        """LLM 响应中的 Markdown 和 LaTeX 格式应原样保留。"""
        from app.agent.nodes.generate import generate_node

        llm_response = "## 导数定义\n\n导数的公式为：$f'(x) = \\lim_{h \\to 0} \\frac{f(x+h)-f(x)}{h}$\n\n**注意**: 这是基础概念。"
        mock_llm.return_value = llm_response

        state = _make_state_with_chunks()
        result = generate_node(state)

        assert "$f'(x)" in result["answer"]
        assert "## 导数定义" in result["answer"]
        assert "**注意**" in result["answer"]


class TestGenerateNodeChunkFormats:
    """不同 chunk 格式的处理测试。"""

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_dict_chunks_with_metadata(self, mock_llm):
        """dict 格式的 chunk 包含完整元数据时，应正确提取 citation。"""
        from app.agent.nodes.generate import generate_node

        mock_llm.return_value = "回答。"

        chunks = [
            {
                "source_book": "高中数学（必修二）",
                "chapter": "第一章 三角函数",
                "section": "1.1 任意角",
                "page": 12,
                "chunk_type": "text",
                "text": "三角函数是数学的重要分支。",
            }
        ]
        state = _make_state_with_chunks(chunks=chunks)
        result = generate_node(state)

        assert len(result["citations"]) == 1
        assert result["citations"][0].source_book == "高中数学（必修二）"
        assert result["citations"][0].page == 12

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_chunk_missing_fields_handled_gracefully(self, mock_llm):
        """chunk 缺少部分元数据字段时，应使用默认值而不崩溃。"""
        from app.agent.nodes.generate import generate_node

        mock_llm.return_value = "回答。"

        chunks = [
            {
                "text": "导数是瞬时变化率。",
                # 缺少 source_book, chapter, section 等字段
            }
        ]
        state = _make_state_with_chunks(chunks=chunks)
        result = generate_node(state)

        # 应不崩溃，citations 列表长度为 1
        assert len(result["citations"]) == 1
        # 缺失字段应有默认值
        assert isinstance(result["citations"][0].source_book, str)

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_rerank_result_flat_object_chunks(self, mock_llm):
        """带扁平属性的 RerankResult 对象应能正常处理。"""
        from app.agent.nodes.generate import generate_node
        from dataclasses import dataclass

        @dataclass
        class FakeRerankResult:
            chunk_id: str
            text: str
            score: float
            source_book: str
            chapter: str
            section: str
            page: int
            chunk_type: str

        mock_llm.return_value = "回答内容。"

        chunks = [
            FakeRerankResult(
                chunk_id="c1",
                text="导数是瞬时变化率。",
                score=0.95,
                source_book="高中数学（必修一）",
                chapter="第三章",
                section="3.1",
                page=45,
                chunk_type="text",
            )
        ]
        state = _make_state_with_chunks(chunks=chunks)
        result = generate_node(state)

        assert len(result["citations"]) == 1
        assert result["citations"][0].source_book == "高中数学（必修一）"

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_real_rerank_result_with_metadata_dict(self, mock_llm):
        """真实 RerankResult 格式（metadata 为 dict，字段名为 book）应正确提取 citation。"""
        from app.agent.nodes.generate import generate_node
        from dataclasses import dataclass, field
        from typing import Any, Dict

        @dataclass
        class RealRerankResult:
            chunk_id: str
            text: str
            score: float
            metadata: Dict[str, Any] = field(default_factory=dict)

        mock_llm.return_value = "回答内容。"

        chunks = [
            RealRerankResult(
                chunk_id="c1",
                text="导数是函数在某一点处的瞬时变化率。",
                score=0.95,
                metadata={
                    "book": "高中数学（必修一）",
                    "chapter": "第三章 函数",
                    "section": "3.1 导数的概念",
                    "page": 45,
                    "chunk_type": "text",
                },
            ),
            RealRerankResult(
                chunk_id="c2",
                text="常用导数公式: $(x^n)' = nx^{n-1}$",
                score=0.88,
                metadata={
                    "book": "高中数学（必修一）",
                    "chapter": "第三章 函数",
                    "section": "3.2 导数的运算",
                    "page": 52,
                    "chunk_type": "formula",
                },
            ),
        ]
        state = _make_state_with_chunks(chunks=chunks)
        result = generate_node(state)

        # 验证 citation 正确提取
        assert len(result["citations"]) == 2
        assert result["citations"][0].source_book == "高中数学（必修一）"
        assert result["citations"][0].chapter == "第三章 函数"
        assert result["citations"][0].section == "3.1 导数的概念"
        assert result["citations"][0].page == 45
        assert result["citations"][0].chunk_type == "text"
        assert result["citations"][1].page == 52
        assert result["citations"][1].chunk_type == "formula"

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_rerank_result_with_empty_metadata(self, mock_llm):
        """RerankResult 的 metadata 为空 dict 时，应使用默认值。"""
        from app.agent.nodes.generate import generate_node
        from dataclasses import dataclass, field
        from typing import Any, Dict

        @dataclass
        class RealRerankResult:
            chunk_id: str
            text: str
            score: float
            metadata: Dict[str, Any] = field(default_factory=dict)

        mock_llm.return_value = "回答。"

        chunks = [
            RealRerankResult(
                chunk_id="c1",
                text="导数内容。",
                score=0.9,
                metadata={},  # 空 metadata
            )
        ]
        state = _make_state_with_chunks(chunks=chunks)
        result = generate_node(state)

        # 空 metadata 会被跳过（无法从对象属性直接获取 book/chapter 等）
        assert len(result["citations"]) == 1
        assert result["citations"][0].source_book == "未知来源"

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_dict_chunk_with_book_field(self, mock_llm):
        """dict 格式 chunk 使用 book 字段名（真实 chunker 输出格式）应能正确映射为 source_book。"""
        from app.agent.nodes.generate import generate_node

        mock_llm.return_value = "回答。"

        chunks = [
            {
                "book": "高中数学（必修一）",
                "chapter": "第三章 函数",
                "section": "3.1 导数的概念",
                "page": 45,
                "chunk_type": "text",
                "text": "导数是瞬时变化率。",
            }
        ]
        state = _make_state_with_chunks(chunks=chunks)
        result = generate_node(state)

        assert len(result["citations"]) == 1
        assert result["citations"][0].source_book == "高中数学（必修一）"


# ---------------------------------------------------------------------------
# B06: _evaluate_video_need 视频需求评估测试
# ---------------------------------------------------------------------------


class TestEvaluateVideoNeedForceVideo:
    """force_video=True 强制触发测试。"""

    def test_force_video_true_returns_needs_video_true(self):
        """force_video=True 时 needs_video 必定为 True，无论回答内容。"""
        from app.agent.nodes.generate import _evaluate_video_need

        needs_video, video_description = _evaluate_video_need(
            answer="这是一个简单的回答。",
            query="做个导数视频",
            force_video=True,
        )

        assert needs_video is True
        assert video_description == "做个导数视频"

    def test_force_video_true_ignores_simple_answer(self):
        """force_video=True 时即使回答简单也触发。"""
        from app.agent.nodes.generate import _evaluate_video_need

        needs_video, _ = _evaluate_video_need(
            answer="导数是变化率。",
            query="给我做个视频",
            force_video=True,
        )

        assert needs_video is True

    def test_force_video_description_equals_query(self):
        """force_video=True 时 video_description 等于用户查询。"""
        from app.agent.nodes.generate import _evaluate_video_need

        query = "用动画演示洛必达法则"
        _, video_description = _evaluate_video_need(
            answer="任何回答",
            query=query,
            force_video=True,
        )

        assert video_description == query


class TestEvaluateVideoNeedComplexAnswer:
    """复杂回答自动触发测试。"""

    def test_complex_answer_triggers_video(self):
        """回答包含 >=3 个公式且有关键词时触发 needs_video=True。"""
        from app.agent.nodes.generate import _evaluate_video_need

        answer = (
            "证明洛必达法则：\n"
            "首先，由 $f(x) = \\lim_{x \\to a}$ 和 $g(x) = \\lim_{x \\to a}$\n"
            "然后，我们可以得出 $\\frac{f'(x)}{g'(x)} = L$\n"
            "综上，洛必达法则得证。"
        )
        needs_video, video_description = _evaluate_video_need(
            answer=answer,
            query="证明洛必达法则",
            force_video=False,
        )

        assert needs_video is True
        assert video_description == "证明洛必达法则"

    def test_complex_answer_with_proof_keyword(self):
        """包含'证明'关键词 + 公式密度够高时触发。"""
        from app.agent.nodes.generate import _evaluate_video_need

        answer = (
            "证明如下：\n"
            "$f(x) = x^2$\n"
            "$g(x) = 2x + 1$\n"
            "$h(x) = f(g(x))$"
        )
        needs_video, _ = _evaluate_video_need(
            answer=answer,
            query="证明复合函数",
            force_video=False,
        )

        assert needs_video is True

    def test_complex_answer_with_derivations(self):
        """包含'推导'关键词 + 公式密度够高时触发。"""
        from app.agent.nodes.generate import _evaluate_video_need

        answer = (
            "推导过程：\n"
            "$\\sin(x) + \\cos(x) = 1$\n"
            "$\\tan(x) = \\frac{\\sin(x)}{\\cos(x)}$\n"
            "$\\sec(x) = \\frac{1}{\\cos(x)}$"
        )
        needs_video, _ = _evaluate_video_need(
            answer=answer,
            query="三角恒等式推导",
            force_video=False,
        )

        assert needs_video is True

    def test_complex_answer_with_steps(self):
        """包含'步骤'关键词 + 公式密度够高时触发。"""
        from app.agent.nodes.generate import _evaluate_video_need

        answer = (
            "解题步骤如下：\n"
            "首先，设 $f(x) = x^3 - 2x$\n"
            "然后，求导 $f'(x) = 3x^2 - 2$\n"
            "综上，极值点为 $x = \\pm\\sqrt{2/3}$"
        )
        needs_video, _ = _evaluate_video_need(
            answer=answer,
            query="求函数极值",
            force_video=False,
        )

        assert needs_video is True


class TestEvaluateVideoNeedSimpleAnswer:
    """简单回答不触发测试。"""

    def test_simple_answer_no_video(self):
        """简单回答（无公式无关键词）不触发。"""
        from app.agent.nodes.generate import _evaluate_video_need

        needs_video, video_description = _evaluate_video_need(
            answer="函数极限是函数在某一点附近的变化趋势。",
            query="什么是函数极限",
            force_video=False,
        )

        assert needs_video is False
        assert video_description == ""

    def test_simple_definition_no_video(self):
        """简单定义回答不触发。"""
        from app.agent.nodes.generate import _evaluate_video_need

        needs_video, _ = _evaluate_video_need(
            answer="导数表示函数在某一点的瞬时变化率。",
            query="导数是什么",
            force_video=False,
        )

        assert needs_video is False

    def test_simple_concept_no_video(self):
        """概念解释不触发。"""
        from app.agent.nodes.generate import _evaluate_video_need

        needs_video, _ = _evaluate_video_need(
            answer="连续函数是指在其定义域内没有间断的函数。",
            query="什么是连续函数",
            force_video=False,
        )

        assert needs_video is False


class TestEvaluateVideoNeedBoundaryConditions:
    """边界条件测试。"""

    def test_formulas_below_threshold_with_keyword(self):
        """公式密度 < 3 但有关键词 → 不触发（双条件需同时满足）。"""
        from app.agent.nodes.generate import _evaluate_video_need

        answer = "证明：由 $f(x) = x$ 可得结论。"
        needs_video, _ = _evaluate_video_need(
            answer=answer,
            query="证明f(x)=x",
            force_video=False,
        )

        assert needs_video is False

    def test_formulas_above_threshold_with_latex_match(self):
        """公式密度 >= 3 且含 LaTeX 公式标记($...$ 同时作为公式和关键词) -> 触发。

        _COMPLEXITY_KEYWORDS 包含 $.*?$ 模式，LaTeX 公式本身即为复杂度标记。
        因此公式密度 >= 3 的回答自然满足双条件。
        """
        from app.agent.nodes.generate import _evaluate_video_need

        answer = (
            "常见公式：\n"
            "$a^2 + b^2 = c^2$\n"
            "$S = \\pi r^2$\n"
            "$V = \\frac{4}{3}\\pi r^3$"
        )
        needs_video, _ = _evaluate_video_need(
            answer=answer,
            query="列举常见公式",
            force_video=False,
        )

        # LaTeX 公式同时匹配公式密度和关键词条件
        assert needs_video is True

    def test_empty_answer_no_video(self):
        """空回答不触发。"""
        from app.agent.nodes.generate import _evaluate_video_need

        needs_video, video_description = _evaluate_video_need(
            answer="",
            query="什么是导数",
            force_video=False,
        )

        assert needs_video is False
        assert video_description == ""

    def test_exactly_three_formulas_with_keyword(self):
        """恰好 3 个公式 + 关键词 → 触发。"""
        from app.agent.nodes.generate import _evaluate_video_need

        answer = (
            "证明：\n"
            "$f(x) = x^2$\n"
            "$g(x) = 2x$\n"
            "$h(x) = x + 1$"
        )
        needs_video, _ = _evaluate_video_need(
            answer=answer,
            query="证明",
            force_video=False,
        )

        assert needs_video is True


class TestEvaluateVideoNeedIntegrateWithNode:
    """_evaluate_video_need 与 generate_node 集成测试。"""

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_generate_node_force_video_in_state(self, mock_llm):
        """state 中 force_video=True 时 generate_node 返回 needs_video=True。"""
        from app.agent.nodes.generate import generate_node

        mock_llm.return_value = "导数是瞬时变化率。"

        state = _make_state_with_chunks(query="做个导数视频")
        state["force_video"] = True

        result = generate_node(state)

        assert result["needs_video"] is True
        assert result["video_description"] == "做个导数视频"

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_generate_node_complex_answer_auto_trigger(self, mock_llm):
        """复杂回答通过 generate_node 自动触发 needs_video。"""
        from app.agent.nodes.generate import generate_node

        mock_llm.return_value = (
            "证明如下：\n"
            "首先 $f(x) = \\lim_{x \\to a}$\n"
            "然后 $g(x) = \\lim_{x \\to a}$\n"
            "综上 $\\frac{f'}{g'} = L$"
        )

        state = _make_state_with_chunks(query="证明洛必达法则")

        result = generate_node(state)

        assert result["needs_video"] is True
        assert result["video_description"] == "证明洛必达法则"

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_generate_node_simple_answer_no_trigger(self, mock_llm):
        """简单回答通过 generate_node 不触发 needs_video。"""
        from app.agent.nodes.generate import generate_node

        mock_llm.return_value = "函数极限是函数在某点附近的变化趋势。"

        state = _make_state_with_chunks(query="什么是函数极限")

        result = generate_node(state)

        assert result["needs_video"] is False
        assert result["video_description"] == ""


# ---------------------------------------------------------------------------
# reject_node 测试
# ---------------------------------------------------------------------------


class TestRejectNode:
    """reject_node 输出测试。"""

    def test_reject_returns_fixed_message(self):
        """reject_node 应返回固定的拒绝消息。"""
        from app.agent.nodes.generate import reject_node
        from app.agent.state import REJECT_MESSAGE

        state = default_agent_state(query="今天天气怎么样？")
        state["intent"] = IntentEnum.OUT_OF_SCOPE

        result = reject_node(state)

        assert result["answer"] == REJECT_MESSAGE

    def test_reject_updates_messages(self):
        """reject_node 应在 messages 中追加 AI 回复。"""
        from app.agent.nodes.generate import reject_node

        state = default_agent_state(query="推荐电影")
        state["intent"] = IntentEnum.OUT_OF_SCOPE

        result = reject_node(state)

        assert "messages" in result
        assert len(result["messages"]) == 1
        assert isinstance(result["messages"][0], AIMessage)

    def test_reject_citations_empty(self):
        """reject_node 的 citations 应为空列表。"""
        from app.agent.nodes.generate import reject_node

        state = default_agent_state(query="红烧肉怎么做")
        state["intent"] = IntentEnum.OUT_OF_SCOPE

        result = reject_node(state)

        assert result["citations"] == []

    def test_reject_does_not_call_llm(self):
        """reject_node 不应调用 LLM。"""
        from app.agent.nodes.generate import reject_node

        state = default_agent_state(query="翻译英文")
        state["intent"] = IntentEnum.OUT_OF_SCOPE

        with patch("app.agent.nodes.generate.call_llm_messages") as mock_llm:
            result = reject_node(state)
            mock_llm.assert_not_called()

    def test_reject_message_mentions_math_scope(self):
        """拒绝消息应提及仅回答高中数学相关问题。"""
        from app.agent.nodes.generate import reject_node

        state = default_agent_state(query="Python 怎么安装")
        state["intent"] = IntentEnum.OUT_OF_SCOPE

        result = reject_node(state)

        assert "数学" in result["answer"]

    def test_reject_output_is_dict(self):
        """reject_node 输出应为 dict 类型。"""
        from app.agent.nodes.generate import reject_node

        state = default_agent_state(query="天气")
        state["intent"] = IntentEnum.OUT_OF_SCOPE

        result = reject_node(state)

        assert isinstance(result, dict)

    # -- B11: reject_node 区分失败场景 --

    def test_reject_retrieve_failed_returns_fail_message(self):
        """intent=RETRIEVE_FAILED 时应返回检索失败提示。"""
        from app.agent.nodes.generate import reject_node

        state = default_agent_state(query="定积分的几何意义是什么？")
        state["intent"] = IntentEnum.RETRIEVE_FAILED

        result = reject_node(state)

        assert "没能找到" in result["answer"]
        assert "换" in result["answer"]  # 包含建议性内容

    def test_reject_out_of_scope_returns_reject_message(self):
        """intent=OUT_OF_SCOPE 时应返回超纲拒答提示。"""
        from app.agent.nodes.generate import reject_node

        state = default_agent_state(query="今天天气怎么样？")
        state["intent"] = IntentEnum.OUT_OF_SCOPE

        result = reject_node(state)

        assert "只能回答高中数学" in result["answer"]

    def test_reject_no_intent_fallback_to_reject_message(self):
        """state 无 intent 字段时应降级返回超纲拒答提示。"""
        from app.agent.nodes.generate import reject_node

        state = default_agent_state(query="随便问个问题")

        result = reject_node(state)

        assert "只能回答高中数学" in result["answer"]

    def test_reject_different_messages_for_different_intents(self):
        """不同 intent 应返回不同消息。"""
        from app.agent.nodes.generate import reject_node

        state_fail = default_agent_state(query="定积分")
        state_fail["intent"] = IntentEnum.RETRIEVE_FAILED

        state_oos = default_agent_state(query="天气")
        state_oos["intent"] = IntentEnum.OUT_OF_SCOPE

        result_fail = reject_node(state_fail)
        result_oos = reject_node(state_oos)

        assert result_fail["answer"] != result_oos["answer"]
