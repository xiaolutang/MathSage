"""
Agent 端到端集成测试模块。

测试覆盖：
  1. 概念查询场景：rewrite→retrieve→assess(proceed)→intent(math_concept)→generate
  2. 数学推理场景：rewrite→retrieve→assess(proceed)→intent(math_reasoning)→generate
  3. 看图理解场景：rewrite→retrieve→assess(proceed)→intent(math_image)→generate
  4. 超出范围场景：rewrite→retrieve→assess(proceed)→intent(out_of_scope)→reject
  5. 检索质量不足重试场景：assess(retry)→rewrite→retrieve→assess(proceed)→...
  6. 检索重试耗尽 fail 场景
  7. Checkpoint 持久化后恢复

所有外部依赖（LLM、Embedding、DashScope、Chroma）均使用 mock。
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict
from unittest import mock

import pytest

from langchain_core.messages import AIMessage, HumanMessage

from app.agent.graph import build_graph
from app.agent.state import Citation, IntentEnum, default_agent_state


# ---------------------------------------------------------------------------
# Mock 辅助工具
# ---------------------------------------------------------------------------


@dataclass
class FakeRerankResult:
    """模拟 RerankResult 的数据对象。

    metadata 使用真实数据链路中的字段名（book 而非 source_book）。
    """

    chunk_id: str
    text: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)


def _make_rerank_results(
    count: int = 3,
    scores: list[float] | None = None,
    text_prefix: str = "文档内容",
    book: str = "高中数学（必修一）",
    chapter: str = "第三章 函数",
    section: str = "3.1 导数的概念",
) -> list[FakeRerankResult]:
    """构建指定数量的 FakeRerankResult 列表。"""
    results = []
    for i in range(count):
        score = scores[i] if scores and i < len(scores) else (0.9 - i * 0.1)
        results.append(
            FakeRerankResult(
                chunk_id=f"chunk_{i}",
                text=f"{text_prefix} {i}：导数是函数在某一点处的瞬时变化率。",
                score=score,
                metadata={
                    "book": book,
                    "chapter": chapter,
                    "section": section,
                    "page": 40 + i,
                    "chunk_type": "text",
                },
            )
        )
    return results


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_llm_response():
    """提供 LLM 响应工厂函数，方便各测试自定义。"""
    responses = {}

    def _set_response(node_type: str, content: str):
        responses[node_type] = content

    def _get_response(node_type: str) -> str:
        return responses.get(node_type, "")

    _set_response.set = _set_response
    _set_response.get = _get_response
    return _set_response


@pytest.fixture
def mock_retriever():
    """Mock HybridRetriever 和 query embedding，返回预设的 rerank 结果。"""
    default_results = _make_rerank_results(
        5, scores=[0.95, 0.85, 0.75, 0.65, 0.55]
    )

    with mock.patch("app.agent.nodes.retrieve._get_retriever") as mock_get, \
         mock.patch("app.agent.nodes.retrieve._get_embedder") as mock_emb:
        retriever = mock.MagicMock()
        retriever.retrieve.return_value = default_results
        mock_get.return_value = retriever
        mock_emb.return_value = mock.MagicMock()
        mock_emb.return_value.get_text_embedding = mock.MagicMock(return_value=[0.1] * 1024)
        yield {"retriever": retriever, "mock_get": mock_get}


@pytest.fixture
def mock_reranker():
    """Mock DashScopeReranker，返回预设的重排结果。"""
    default_results = _make_rerank_results(
        5, scores=[0.95, 0.85, 0.75, 0.65, 0.55]
    )

    with mock.patch("app.agent.nodes.retrieve._get_reranker") as mock_get:
        reranker = mock.MagicMock()
        reranker.rerank.return_value = default_results
        mock_get.return_value = reranker
        yield {"reranker": reranker, "mock_get": mock_get}


@pytest.fixture
def mock_rewrite_llm():
    """Mock rewrite 节点中的 _call_llm。"""
    with mock.patch("app.agent.nodes.rewrite.call_llm") as mock_llm:
        mock_llm.return_value = "导数的定义和几何意义"
        yield mock_llm


@pytest.fixture
def mock_intent_llm():
    """Mock intent 节点中的 _call_llm。"""
    with mock.patch("app.agent.nodes.intent.call_llm") as mock_llm:
        mock_llm.return_value = json.dumps({
            "intent": "math_concept",
            "confidence": 0.95,
            "reasoning": "用户询问数学概念",
        })
        yield mock_llm


@pytest.fixture
def mock_generate_llm():
    """Mock generate 节点中的 _call_llm。"""
    with mock.patch("app.agent.nodes.generate.call_llm") as mock_llm:
        mock_llm.return_value = "导数是函数在某一点处的瞬时变化率，记作 $f'(x)$。"
        yield mock_llm


@pytest.fixture
def e2e_mocks(
    mock_retriever,
    mock_reranker,
    mock_rewrite_llm,
    mock_intent_llm,
    mock_generate_llm,
):
    """聚合所有 E2E 测试需要的 mock，返回一个 dict 便于统一管理。"""
    return {
        "retriever": mock_retriever,
        "reranker": mock_reranker,
        "rewrite_llm": mock_rewrite_llm,
        "intent_llm": mock_intent_llm,
        "generate_llm": mock_generate_llm,
    }


@pytest.fixture
def tmp_sqlite_path():
    """创建临时 SQLite 数据库文件路径，测试后清理。"""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


# ---------------------------------------------------------------------------
# 1. 概念查询场景：rewrite→retrieve→assess(proceed)→intent(math_concept)→generate
# ---------------------------------------------------------------------------


class TestE2EMathConcept:
    """端到端测试：数学概念查询完整流程。"""

    def test_concept_query_full_flow(self, e2e_mocks):
        """概念查询应完整走 rewrite→retrieve→assess→intent(math_concept)→generate。"""
        # Arrange: 设置 intent LLM 返回 math_concept
        e2e_mocks["intent_llm"].return_value = json.dumps({
            "intent": "math_concept",
            "confidence": 0.95,
            "reasoning": "用户询问概念定义",
        })

        # 设置 retrieval_score 足够高（top-3 均值 = (0.95+0.85+0.75)/3 = 0.85）
        rerank_results = _make_rerank_results(
            5, scores=[0.95, 0.85, 0.75, 0.65, 0.55]
        )
        e2e_mocks["reranker"]["reranker"].rerank.return_value = rerank_results

        graph = build_graph()
        state = default_agent_state("什么是导数？")

        # Act
        result = graph.invoke(state)

        # Assert: 验证最终 state 完整字段
        assert result is not None
        assert result["original_query"] == "什么是导数？"
        assert result["rewritten_query"] != ""
        assert result["retrieval_score"] > 0.6  # 检索质量达标
        assert result["intent"] == IntentEnum.MATH_CONCEPT
        assert result["intent_confidence"] == 0.95
        assert result["should_retry"] is False
        assert result["answer"] != ""
        assert "瞬时变化率" in result["answer"]
        assert isinstance(result["citations"], list)
        assert len(result["citations"]) > 0

        # 验证 citation 字段完整性
        first_citation = result["citations"][0]
        assert isinstance(first_citation, Citation)
        assert first_citation.source_book != ""
        assert first_citation.chapter != ""
        assert first_citation.section != ""
        assert isinstance(first_citation.page, int)
        assert first_citation.chunk_type != ""
        assert first_citation.preview != ""

        # 验证 messages 包含用户消息和 AI 回复
        messages = result["messages"]
        assert any(isinstance(m, HumanMessage) for m in messages)
        assert any(isinstance(m, AIMessage) for m in messages)

        # 验证各 mock 被正确调用
        # 注意：无对话历史时 rewrite 不调用 LLM，直接返回原始 query
        e2e_mocks["intent_llm"].assert_called()
        e2e_mocks["generate_llm"].assert_called()

    def test_concept_query_no_history_skips_rewrite_llm(self, e2e_mocks):
        """无对话历史时 rewrite 不调用 LLM，直接返回原始 query。"""
        e2e_mocks["intent_llm"].return_value = json.dumps({
            "intent": "math_concept",
            "confidence": 0.9,
            "reasoning": "概念查询",
        })

        graph = build_graph()
        state = default_agent_state("什么是极限？")

        result = graph.invoke(state)

        # 无历史时 rewrite 不调用 LLM
        e2e_mocks["rewrite_llm"].assert_not_called()
        assert result["rewritten_query"] == "什么是极限？"
        assert result["intent"] == IntentEnum.MATH_CONCEPT

    def test_concept_query_multi_turn_rewrite_resolves_pronoun(self, e2e_mocks):
        """多轮对话中 rewrite 应消解代词，将'它的几何意义'改写为包含上下文的完整查询。

        验收条件：多轮对话中 follow-up 查询被 rewrite 节点正确改写，
        rewritten_query 包含上一轮讨论的主体（导数）。
        """
        e2e_mocks["intent_llm"].return_value = json.dumps({
            "intent": "math_concept",
            "confidence": 0.93,
            "reasoning": "概念查询",
        })
        # rewrite LLM 应消解"它"为"导数"
        e2e_mocks["rewrite_llm"].return_value = "导数的几何意义"

        graph = build_graph()
        state = default_agent_state("它的几何意义")

        # 构建多轮对话历史：已有 1 轮问答
        state["messages"] = [
            HumanMessage(content="什么是导数？"),
            AIMessage(content="导数是函数在某一点处的瞬时变化率。"),
            HumanMessage(content="它的几何意义"),
        ]

        result = graph.invoke(state)

        # 验证 rewrite 被调用并消解了代词
        e2e_mocks["rewrite_llm"].assert_called_once()
        assert "导数" in result["rewritten_query"], (
            f"多轮对话 rewrite 应消解代词，实际 rewritten_query: "
            f"'{result['rewritten_query']}'"
        )
        assert "几何意义" in result["rewritten_query"]
        assert result["intent"] == IntentEnum.MATH_CONCEPT
        assert result["answer"] != ""


# ---------------------------------------------------------------------------
# 2. 数学推理场景：rewrite→retrieve→assess(proceed)→intent(math_reasoning)→generate
# ---------------------------------------------------------------------------


class TestE2EMathReasoning:
    """端到端测试：数学推理/解题完整流程。"""

    def test_reasoning_query_full_flow(self, e2e_mocks):
        """推理查询应完整走 rewrite→retrieve→assess→intent(math_reasoning)→generate。

        验证回答包含至少 2 个推导步骤和 LaTeX 公式标记。
        """
        e2e_mocks["intent_llm"].return_value = json.dumps({
            "intent": "math_reasoning",
            "confidence": 0.92,
            "reasoning": "解题步骤请求",
        })
        e2e_mocks["generate_llm"].return_value = (
            "求切线方程步骤如下：\n\n"
            "**步骤1**：求导数 $f'(x) = 2x$\n\n"
            "**步骤2**：代入 $x_0 = 1$，得斜率 $k = f'(1) = 2$\n\n"
            "**步骤3**：切线方程为 $y - f(1) = k(x - x_0)$，即 $y - 1 = 2(x - 1)$\n\n"
            "化简得 $y = 2x - 1$"
        )

        rerank_results = _make_rerank_results(
            3, scores=[0.90, 0.80, 0.70],
            text_prefix="解题步骤",
            section="2.1 导数的应用",
        )
        e2e_mocks["reranker"]["reranker"].rerank.return_value = rerank_results

        graph = build_graph()
        state = default_agent_state("求函数 f(x)=x^2 在 x=1 处的切线方程")

        result = graph.invoke(state)

        # Assert
        assert result["intent"] == IntentEnum.MATH_REASONING
        assert result["intent_confidence"] == 0.92
        assert result["answer"] != ""
        assert result["should_retry"] is False
        assert isinstance(result["citations"], list)

        # 验证回答包含至少 2 个推导步骤（"步骤" 关键词出现至少 2 次）
        step_count = result["answer"].count("步骤")
        assert step_count >= 2, (
            f"推理回答应包含至少 2 个推导步骤，实际只有 {step_count} 个"
        )

        # 验证回答包含 LaTeX 公式标记
        assert "$" in result["answer"], "推理回答应包含 LaTeX 公式标记"

        # generate 应被调用
        e2e_mocks["generate_llm"].assert_called_once()

    def test_reasoning_with_proof_query(self, e2e_mocks):
        """证明类查询应被识别为 math_reasoning。"""
        e2e_mocks["intent_llm"].return_value = json.dumps({
            "intent": "math_reasoning",
            "confidence": 0.88,
            "reasoning": "数学证明",
        })
        e2e_mocks["generate_llm"].return_value = (
            "证明：三角形内角和为180度。\n\n"
            "**步骤1**：过顶点 $A$ 作 $BC$ 的平行线\n\n"
            "**步骤2**：由平行线性质，同位角相等，即 $\\angle B = \\angle 1$\n\n"
            "所以 $\\angle A + \\angle B + \\angle C = 180°$"
        )

        graph = build_graph()
        state = default_agent_state("请证明三角形内角和为180度")

        result = graph.invoke(state)

        assert result["intent"] == IntentEnum.MATH_REASONING
        assert "180" in result["answer"]
        # 验证回答包含 LaTeX 公式
        assert "$" in result["answer"]


# ---------------------------------------------------------------------------
# 3. 看图理解场景：rewrite→retrieve→assess(proceed)→intent(math_image)→generate
# ---------------------------------------------------------------------------


class TestE2EMathImage:
    """端到端测试：数学图像/图形理解完整流程。"""

    def test_image_query_full_flow(self, e2e_mocks):
        """图像查询应完整走 rewrite→retrieve→assess→intent(math_image)→generate。"""
        e2e_mocks["intent_llm"].return_value = json.dumps({
            "intent": "math_image",
            "confidence": 0.91,
            "reasoning": "函数图像绘制",
        })
        e2e_mocks["generate_llm"].return_value = (
            "二次函数 $y = x^2$ 的图像是一条开口向上的抛物线，\n"
            "顶点在原点 $(0, 0)$，对称轴为 $y$ 轴。"
        )

        rerank_results = _make_rerank_results(
            3, scores=[0.88, 0.78, 0.68],
            text_prefix="函数图像",
            section="4.1 二次函数图像",
        )
        e2e_mocks["reranker"]["reranker"].rerank.return_value = rerank_results

        graph = build_graph()
        state = default_agent_state("画出函数 y=x^2 的图像")

        result = graph.invoke(state)

        # Assert
        assert result["intent"] == IntentEnum.MATH_IMAGE
        assert result["intent_confidence"] == 0.91
        assert result["answer"] != ""
        assert "抛物线" in result["answer"]
        assert result["should_retry"] is False
        assert isinstance(result["citations"], list)

    def test_geometry_figure_query(self, e2e_mocks):
        """几何图形描述查询应被识别为 math_image。"""
        e2e_mocks["intent_llm"].return_value = json.dumps({
            "intent": "math_image",
            "confidence": 0.87,
            "reasoning": "几何图形",
        })
        e2e_mocks["generate_llm"].return_value = "椭圆是到两定点距离之和为常数的点的轨迹..."

        graph = build_graph()
        state = default_agent_state("描述椭圆的几何形状")

        result = graph.invoke(state)

        assert result["intent"] == IntentEnum.MATH_IMAGE
        assert "椭圆" in result["answer"]


# ---------------------------------------------------------------------------
# 4. 超出范围场景：rewrite→retrieve→assess(proceed)→intent(out_of_scope)→reject
# ---------------------------------------------------------------------------


class TestE2EOutOfScope:
    """端到端测试：超出范围查询完整流程。"""

    def test_out_of_scope_reject_flow(self, e2e_mocks):
        """非数学问题应走 reject 路径，不调用 generate LLM。"""
        e2e_mocks["intent_llm"].return_value = json.dumps({
            "intent": "out_of_scope",
            "confidence": 0.98,
            "reasoning": "非数学问题",
        })

        graph = build_graph()
        state = default_agent_state("今天天气怎么样？")

        result = graph.invoke(state)

        # Assert: 走了 reject 路径
        assert result["intent"] == IntentEnum.OUT_OF_SCOPE
        assert result["intent_confidence"] == 0.98
        assert result["answer"] != ""
        assert "抱歉" in result["answer"]
        assert "数学" in result["answer"]
        assert result["citations"] == []

        # generate LLM 不应被调用
        e2e_mocks["generate_llm"].assert_not_called()

        # reject 后 messages 应包含拒绝回复
        messages = result["messages"]
        ai_messages = [m for m in messages if isinstance(m, AIMessage)]
        assert len(ai_messages) >= 1
        assert "抱歉" in ai_messages[-1].content

    def test_out_of_scope_non_math_topic(self, e2e_mocks):
        """非数学话题应被拒绝。"""
        e2e_mocks["intent_llm"].return_value = json.dumps({
            "intent": "out_of_scope",
            "confidence": 0.96,
            "reasoning": "超出范围",
        })

        graph = build_graph()
        state = default_agent_state("请推荐一部好看的电影")

        result = graph.invoke(state)

        assert result["intent"] == IntentEnum.OUT_OF_SCOPE
        assert "抱歉" in result["answer"]
        e2e_mocks["generate_llm"].assert_not_called()

    def test_out_of_scope_programming_query(self, e2e_mocks):
        """编程问题应被拒绝（超出高中数学范围）。"""
        e2e_mocks["intent_llm"].return_value = json.dumps({
            "intent": "out_of_scope",
            "confidence": 0.94,
            "reasoning": "编程问题",
        })

        graph = build_graph()
        state = default_agent_state("Python 怎么安装")

        result = graph.invoke(state)

        assert result["intent"] == IntentEnum.OUT_OF_SCOPE


# ---------------------------------------------------------------------------
# 5. 检索质量不足重试场景
# ---------------------------------------------------------------------------


class TestE2ERetrievalRetry:
    """端到端测试：检索质量不足时的重试机制。"""

    def test_retry_then_succeed(self, e2e_mocks):
        """第一次检索质量不足，重试后成功。"""
        call_count = {"rerank": 0}

        original_rerank_results = _make_rerank_results(
            5, scores=[0.30, 0.25, 0.20, 0.15, 0.10]  # 低分，top-3 均值 = 0.25
        )
        retry_rerank_results = _make_rerank_results(
            5, scores=[0.95, 0.85, 0.75, 0.65, 0.55]  # 高分，top-3 均值 = 0.85
        )

        def rerank_side_effect(**kwargs):
            call_count["rerank"] += 1
            if call_count["rerank"] == 1:
                return original_rerank_results
            return retry_rerank_results

        e2e_mocks["reranker"]["reranker"].rerank.side_effect = rerank_side_effect

        graph = build_graph()
        state = default_agent_state("什么是导数？")

        result = graph.invoke(state)

        # 验证重试成功
        assert call_count["rerank"] == 2  # 第一次 + 重试后
        assert result["retrieval_score"] > 0.6
        assert result["should_retry"] is False
        assert result["retry_count"] >= 1
        assert result["intent"] == IntentEnum.MATH_CONCEPT
        assert result["answer"] != ""

    def test_retry_with_low_score_then_fail(self, e2e_mocks):
        """多次重试仍然低分，最终 fail。"""
        # 始终返回低分结果
        low_score_results = _make_rerank_results(
            5, scores=[0.10, 0.08, 0.05, 0.03, 0.01]  # top-3 均值 = 0.077
        )
        e2e_mocks["reranker"]["reranker"].rerank.return_value = low_score_results

        graph = build_graph()
        state = default_agent_state("一个非常冷门的数学话题 xyz")

        result = graph.invoke(state)

        # 验证重试耗尽后 fail
        assert result["should_retry"] is False
        assert "抱歉" in result["answer"]
        # intent 应为 retrieve_failed（而非 IntentEnum 成员）
        assert result["intent"] == "retrieve_failed"

        # generate LLM 和 intent LLM 不应被调用
        e2e_mocks["generate_llm"].assert_not_called()
        e2e_mocks["intent_llm"].assert_not_called()

    def test_retry_count_increments_correctly(self, e2e_mocks):
        """重试次数应正确递增。"""
        call_count = {"rerank": 0}

        # 第一次低分，第二次低分，第三次高分
        low_results = _make_rerank_results(
            5, scores=[0.30, 0.25, 0.20, 0.15, 0.10]
        )
        high_results = _make_rerank_results(
            5, scores=[0.90, 0.85, 0.80, 0.75, 0.70]
        )

        def rerank_side_effect(**kwargs):
            call_count["rerank"] += 1
            if call_count["rerank"] <= 2:
                return low_results
            return high_results

        e2e_mocks["reranker"]["reranker"].rerank.side_effect = rerank_side_effect

        graph = build_graph()
        state = default_agent_state("数学概念测试")

        result = graph.invoke(state)

        # 应重试 2 次后第 3 次成功
        assert call_count["rerank"] == 3
        assert result["retry_count"] >= 2
        assert result["answer"] != ""


# ---------------------------------------------------------------------------
# 6. Checkpoint 持久化后恢复
# ---------------------------------------------------------------------------


class TestE2ECheckpoint:
    """端到端测试：checkpoint 持久化和恢复。"""

    def test_checkpoint_saves_and_restores_state(self, e2e_mocks, tmp_sqlite_path):
        """图执行完成后应能从 checkpoint 恢复完整 state。"""
        e2e_mocks["intent_llm"].return_value = json.dumps({
            "intent": "math_concept",
            "confidence": 0.95,
            "reasoning": "测试",
        })

        graph = build_graph(checkpoint_path=tmp_sqlite_path)
        config = {"configurable": {"thread_id": "e2e-test-thread-1"}}
        state = default_agent_state("什么是导数？")

        result = graph.invoke(state, config)

        # 验证执行成功
        assert result is not None
        assert result["answer"] != ""

        # 从 checkpoint 恢复
        saved_state = graph.get_state(config)
        assert saved_state is not None
        assert saved_state.values is not None
        assert saved_state.values["original_query"] == "什么是导数？"
        assert saved_state.values["intent"] == IntentEnum.MATH_CONCEPT
        assert saved_state.values["answer"] != ""

    def test_different_threads_independent(self, e2e_mocks, tmp_sqlite_path):
        """不同 thread_id 的执行应互相独立。"""
        e2e_mocks["intent_llm"].return_value = json.dumps({
            "intent": "math_concept",
            "confidence": 0.9,
            "reasoning": "测试",
        })

        graph = build_graph(checkpoint_path=tmp_sqlite_path)

        config1 = {"configurable": {"thread_id": "thread-a"}}
        config2 = {"configurable": {"thread_id": "thread-b"}}

        state1 = default_agent_state("什么是极限？")
        state2 = default_agent_state("什么是函数？")

        graph.invoke(state1, config1)
        graph.invoke(state2, config2)

        saved1 = graph.get_state(config1)
        saved2 = graph.get_state(config2)

        assert saved1.values["original_query"] == "什么是极限？"
        assert saved2.values["original_query"] == "什么是函数？"

    def test_no_checkpoint_mode(self, e2e_mocks):
        """不启用 checkpoint 时图应正常执行。"""
        graph = build_graph(checkpoint_path=None)
        state = default_agent_state("测试无 checkpoint")
        result = graph.invoke(state)

        assert result is not None
        assert result["answer"] != ""

    def test_checkpoint_rebuild_graph_and_restore(self, e2e_mocks, tmp_sqlite_path):
        """从持久化的 SQLite 文件重建 graph 后，应能恢复之前执行的状态。

        验证 checkpoint 真正持久化到了磁盘，而非仅存在于内存中。
        """
        e2e_mocks["intent_llm"].return_value = json.dumps({
            "intent": "math_concept",
            "confidence": 0.91,
            "reasoning": "测试",
        })

        config = {"configurable": {"thread_id": "rebuild-test-thread"}}

        # 第一阶段：用 graph1 执行一次查询
        graph1 = build_graph(checkpoint_path=tmp_sqlite_path)
        state1 = default_agent_state("什么是函数的单调性？")
        result1 = graph1.invoke(state1, config)
        assert result1 is not None
        assert result1["answer"] != ""

        # 第二阶段：模拟重启，从同一个 SQLite 文件重建 graph2
        graph2 = build_graph(checkpoint_path=tmp_sqlite_path)

        # 从新 graph 实例恢复状态
        saved_state = graph2.get_state(config)
        assert saved_state is not None
        assert saved_state.values is not None
        assert saved_state.values["original_query"] == "什么是函数的单调性？"
        assert saved_state.values["intent"] == IntentEnum.MATH_CONCEPT
        assert saved_state.values["answer"] != ""
        assert saved_state.values["answer"] == result1["answer"]


# ---------------------------------------------------------------------------
# 7. 最终 State 字段完整性验证
# ---------------------------------------------------------------------------


class TestE2EStateCompleteness:
    """端到端测试：验证最终 state 包含所有必要字段。"""

    def test_final_state_has_all_required_fields(self, e2e_mocks):
        """成功路径完成后，state 应包含所有 AgentState 定义的字段。"""
        graph = build_graph()
        state = default_agent_state("什么是函数？")
        result = graph.invoke(state)

        # 验证所有 AgentState 字段存在
        required_fields = [
            "messages",
            "original_query",
            "rewritten_query",
            "retrieved_chunks",
            "retrieval_score",
            "intent",
            "intent_confidence",
            "should_retry",
            "retry_count",
            "answer",
            "citations",
        ]
        for field_name in required_fields:
            assert field_name in result, f"Missing field: {field_name}"

        # 验证字段类型
        assert isinstance(result["messages"], list)
        assert isinstance(result["original_query"], str)
        assert isinstance(result["rewritten_query"], str)
        assert isinstance(result["retrieval_score"], float)
        assert isinstance(result["intent_confidence"], float)
        assert isinstance(result["should_retry"], bool)
        assert isinstance(result["retry_count"], int)
        assert isinstance(result["answer"], str)
        assert isinstance(result["citations"], list)

    def test_final_state_messages_format(self, e2e_mocks):
        """messages 应包含 HumanMessage 和 AIMessage。"""
        graph = build_graph()
        state = default_agent_state("什么是极限？")
        result = graph.invoke(state)

        human_msgs = [m for m in result["messages"] if isinstance(m, HumanMessage)]
        ai_msgs = [m for m in result["messages"] if isinstance(m, AIMessage)]

        assert len(human_msgs) >= 1
        assert len(ai_msgs) >= 1
        assert human_msgs[0].content == "什么是极限？"
        assert ai_msgs[-1].content == result["answer"]

    def test_reject_state_has_no_citations(self, e2e_mocks):
        """reject 路径的 state 不应有 citations。"""
        e2e_mocks["intent_llm"].return_value = json.dumps({
            "intent": "out_of_scope",
            "confidence": 0.98,
            "reasoning": "非数学",
        })

        graph = build_graph()
        state = default_agent_state("天气怎么样")
        result = graph.invoke(state)

        assert result["citations"] == []
        assert result["answer"] != ""


# ---------------------------------------------------------------------------
# 8. 边界场景测试
# ---------------------------------------------------------------------------


class TestE2EBoundary:
    """端到端测试：边界场景（极短查询、空检索结果）。"""

    def test_very_short_query(self, e2e_mocks):
        """极短查询（如单个词'导数'）应能完整走通流程。"""
        e2e_mocks["intent_llm"].return_value = json.dumps({
            "intent": "math_concept",
            "confidence": 0.7,
            "reasoning": "短查询但属于数学概念",
        })
        e2e_mocks["generate_llm"].return_value = "导数是函数在某一点处的瞬时变化率。"

        graph = build_graph()
        state = default_agent_state("导数")

        result = graph.invoke(state)

        # 极短查询也应正常完成，不崩溃
        assert result is not None
        assert result["answer"] != ""
        assert result["intent"] == IntentEnum.MATH_CONCEPT

    def test_empty_retrieval_polite_fallback(self, e2e_mocks):
        """检索完全无结果时（retrieval_score=0），应触发重试并最终给出礼貌提示。"""
        # reranker 始终返回空结果
        e2e_mocks["reranker"]["reranker"].rerank.return_value = []

        graph = build_graph()
        state = default_agent_state("一个完全找不到的冷门话题 xyz123")

        result = graph.invoke(state)

        # 应走到 fail 路径，给出礼貌的抱歉提示
        assert result["should_retry"] is False
        assert "抱歉" in result["answer"]
        assert result["citations"] == []

        # generate LLM 不应被调用
        e2e_mocks["generate_llm"].assert_not_called()

    def test_retriever_exception_graceful_handling(self, e2e_mocks):
        """检索服务异常时（如网络超时），应优雅处理不崩溃。"""
        e2e_mocks["reranker"]["reranker"].rerank.return_value = []

        # 让 retriever 抛出异常
        e2e_mocks["retriever"]["retriever"].retrieve.side_effect = ConnectionError(
            "Service unavailable"
        )

        graph = build_graph()
        state = default_agent_state("什么是向量？")

        result = graph.invoke(state)

        # 应优雅处理，不抛异常，给出礼貌提示
        assert result is not None
        assert "抱歉" in result["answer"]
