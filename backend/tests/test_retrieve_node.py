"""
retrieve_node 单元测试。

测试覆盖：
1. 正常检索：输入 query 返回 retrieved_chunks 和 retrieval_score
2. retrieval_score 为 top-3 reranker score 均值
3. LlamaIndex 检索异常时 retrieval_score = 0，不抛异常
4. 所有外部调用均通过 mock
"""

import sys
import os
from unittest.mock import patch, MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.agent.state import default_agent_state
from app.rag.retrievers.hybrid import HybridResult
from app.rag.retrievers.reranker import RerankResult


# Scoped fixture：mock 底层工厂函数，避免真实 DashScope API 调用
@pytest.fixture(autouse=True)
def _mock_rag_builders():
    """自动 mock build_embedder，生命周期与测试函数一致。

    不 mock _get_embedder，使 config 注入测试能正常验证优先级。
    """
    mock_embedder = MagicMock()
    mock_embedder.get_text_embedding.return_value = [0.1] * 1024
    p = patch("app.agent.nodes.retrieve.build_embedder", return_value=mock_embedder)
    p.start()
    yield
    p.stop()


# ---------------------------------------------------------------------------
# 辅助工具：构建 mock 返回值
# ---------------------------------------------------------------------------


def _make_hybrid_results(count: int) -> list[HybridResult]:
    """构建指定数量的 HybridResult 列表。"""
    results = []
    for i in range(count):
        results.append(
            HybridResult(
                chunk_id=f"chunk_{i}",
                text=f"文档内容 {i}",
                score=0.1 / (i + 1),
                metadata={"chapter": f"第{i}章"},
                source="hybrid",
            )
        )
    return results


def _make_rerank_results(count: int, scores: list[float] = None) -> list[RerankResult]:
    """构建指定数量的 RerankResult 列表。

    Args:
        count: 结果数量。
        scores: 手动指定的 score 列表，为 None 时自动生成递减分数。
    """
    results = []
    for i in range(count):
        score = scores[i] if scores and i < len(scores) else (0.9 - i * 0.1)
        results.append(
            RerankResult(
                chunk_id=f"chunk_{i}",
                text=f"文档内容 {i}",
                score=score,
                metadata={"chapter": f"第{i}章"},
            )
        )
    return results


# ---------------------------------------------------------------------------
# 测试类
# ---------------------------------------------------------------------------


class TestRetrieveNodeNormal:
    """正常检索场景。"""

    @patch("app.agent.nodes.retrieve._get_reranker")
    @patch("app.agent.nodes.retrieve._get_retriever")
    def test_returns_chunks_and_score(self, mock_get_retriever, mock_get_reranker):
        """正常检索应返回 retrieved_chunks 列表和 retrieval_score 浮点数。"""
        from app.agent.nodes.retrieve import retrieve_node

        # Arrange: mock HybridRetriever 返回 20 条结果
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = _make_hybrid_results(20)
        mock_get_retriever.return_value = mock_retriever

        # Arrange: mock DashScopeReranker 返回 5 条重排结果
        mock_reranker = MagicMock()
        mock_reranker.rerank.return_value = _make_rerank_results(
            5, scores=[0.95, 0.85, 0.75, 0.65, 0.55]
        )
        mock_get_reranker.return_value = mock_reranker

        state = default_agent_state(query="什么是导数？")
        state["rewritten_query"] = "导数的定义和几何意义"

        # Act
        result = retrieve_node(state)

        # Assert: 返回值类型正确
        assert isinstance(result, dict)
        assert "retrieved_chunks" in result
        assert "retrieval_score" in result
        assert isinstance(result["retrieved_chunks"], list)
        assert isinstance(result["retrieval_score"], float)

    @patch("app.agent.nodes.retrieve._get_reranker")
    @patch("app.agent.nodes.retrieve._get_retriever")
    def test_score_is_top3_mean(self, mock_get_retriever, mock_get_reranker):
        """retrieval_score 应为 top-3 reranker score 的均值。"""
        from app.agent.nodes.retrieve import retrieve_node

        # Arrange
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = _make_hybrid_results(20)
        mock_get_retriever.return_value = mock_retriever

        # top-3 scores: 0.95, 0.85, 0.75 → mean = 0.85
        rerank_results = _make_rerank_results(5, scores=[0.95, 0.85, 0.75, 0.65, 0.55])
        mock_reranker = MagicMock()
        mock_reranker.rerank.return_value = rerank_results
        mock_get_reranker.return_value = mock_reranker

        state = default_agent_state(query="什么是导数？")
        state["rewritten_query"] = "导数的定义"

        # Act
        result = retrieve_node(state)

        # Assert: retrieval_score = (0.95 + 0.85 + 0.75) / 3 ≈ 0.85
        expected_score = (0.95 + 0.85 + 0.75) / 3
        assert abs(result["retrieval_score"] - expected_score) < 1e-6

    @patch("app.agent.nodes.retrieve._get_reranker")
    @patch("app.agent.nodes.retrieve._get_retriever")
    def test_retriever_called_with_rewritten_query(self, mock_get_retriever, mock_get_reranker):
        """应使用 state['rewritten_query'] 调用 HybridRetriever.retrieve()。"""
        from app.agent.nodes.retrieve import retrieve_node

        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = _make_hybrid_results(20)
        mock_get_retriever.return_value = mock_retriever

        mock_reranker = MagicMock()
        mock_reranker.rerank.return_value = _make_rerank_results(5)
        mock_get_reranker.return_value = mock_reranker

        state = default_agent_state(query="什么是导数？")
        state["rewritten_query"] = "导数的几何意义详解"

        retrieve_node(state)

        # Assert: retriever 使用 rewritten_query 和 query_embedding
        mock_retriever.retrieve.assert_called_once_with(
            query="导数的几何意义详解",
            top_k=20,
            query_embedding=[0.1] * 1024,
        )

    @patch("app.agent.nodes.retrieve._get_reranker")
    @patch("app.agent.nodes.retrieve._get_retriever")
    def test_reranker_called_with_top_n_from_config(self, mock_get_retriever, mock_get_reranker):
        """应调用 DashScopeReranker.rerank() 使用 settings.RERANK_TOP_K 作为 top_n。"""
        from app.agent.nodes.retrieve import retrieve_node

        hybrid_results = _make_hybrid_results(20)

        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = hybrid_results
        mock_get_retriever.return_value = mock_retriever

        mock_reranker = MagicMock()
        mock_reranker.rerank.return_value = _make_rerank_results(8)
        mock_get_reranker.return_value = mock_reranker

        state = default_agent_state(query="什么是导数？")
        state["rewritten_query"] = "导数的定义"

        retrieve_node(state)

        # Assert: reranker 使用 top_n=settings.RERANK_TOP_K (默认 8)
        mock_reranker.rerank.assert_called_once()
        call_kwargs = mock_reranker.rerank.call_args
        assert call_kwargs[1]["top_n"] == 8

    @patch("app.agent.nodes.retrieve._get_reranker")
    @patch("app.agent.nodes.retrieve._get_retriever")
    def test_retrieved_chunks_is_reranked_results(self, mock_get_retriever, mock_get_reranker):
        """retrieved_chunks 应为 reranker 返回的结果列表。"""
        from app.agent.nodes.retrieve import retrieve_node

        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = _make_hybrid_results(20)
        mock_get_retriever.return_value = mock_retriever

        rerank_results = _make_rerank_results(5, scores=[0.9, 0.8, 0.7, 0.6, 0.5])
        mock_reranker = MagicMock()
        mock_reranker.rerank.return_value = rerank_results
        mock_get_reranker.return_value = mock_reranker

        state = default_agent_state(query="什么是导数？")
        state["rewritten_query"] = "导数的定义"

        result = retrieve_node(state)

        # Assert: retrieved_chunks 长度与 reranker 返回结果一致
        assert len(result["retrieved_chunks"]) == 5


class TestRetrieveNodeScoreCalculation:
    """retrieval_score 计算逻辑测试。"""

    @patch("app.agent.nodes.retrieve._get_reranker")
    @patch("app.agent.nodes.retrieve._get_retriever")
    def test_fewer_than_3_rerank_results(self, mock_get_retriever, mock_get_reranker):
        """reranker 返回少于 3 条结果时，用实际数量计算均值。"""
        from app.agent.nodes.retrieve import retrieve_node

        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = _make_hybrid_results(5)
        mock_get_retriever.return_value = mock_retriever

        # 只有 2 条 rerank 结果
        rerank_results = _make_rerank_results(2, scores=[0.9, 0.8])
        mock_reranker = MagicMock()
        mock_reranker.rerank.return_value = rerank_results
        mock_get_reranker.return_value = mock_reranker

        state = default_agent_state(query="什么是极限？")
        state["rewritten_query"] = "极限的定义"

        result = retrieve_node(state)

        # retrieval_score = (0.9 + 0.8) / 2 = 0.85
        expected_score = (0.9 + 0.8) / 2
        assert abs(result["retrieval_score"] - expected_score) < 1e-6

    @patch("app.agent.nodes.retrieve._get_reranker")
    @patch("app.agent.nodes.retrieve._get_retriever")
    def test_no_rerank_results_score_zero(self, mock_get_retriever, mock_get_reranker):
        """reranker 返回空列表时，retrieval_score 应为 0。"""
        from app.agent.nodes.retrieve import retrieve_node

        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = _make_hybrid_results(20)
        mock_get_retriever.return_value = mock_retriever

        mock_reranker = MagicMock()
        mock_reranker.rerank.return_value = []
        mock_get_reranker.return_value = mock_reranker

        state = default_agent_state(query="什么是积分？")
        state["rewritten_query"] = "积分的定义"

        result = retrieve_node(state)

        assert result["retrieval_score"] == 0.0
        assert result["retrieved_chunks"] == []


class TestRetrieveNodeException:
    """检索异常场景。"""

    @patch("app.agent.nodes.retrieve._get_reranker")
    @patch("app.agent.nodes.retrieve._get_retriever")
    def test_retriever_exception_score_zero(self, mock_get_retriever, mock_get_reranker):
        """HybridRetriever 检索异常时 retrieval_score = 0，不抛异常。"""
        from app.agent.nodes.retrieve import retrieve_node

        mock_retriever = MagicMock()
        mock_retriever.retrieve.side_effect = Exception("网络超时")
        mock_get_retriever.return_value = mock_retriever

        mock_reranker = MagicMock()
        mock_get_reranker.return_value = mock_reranker

        state = default_agent_state(query="什么是向量？")
        state["rewritten_query"] = "向量的定义"

        # 不应抛异常
        result = retrieve_node(state)

        assert result["retrieval_score"] == 0.0
        assert result["retrieved_chunks"] == []

    @patch("app.agent.nodes.retrieve._get_reranker")
    @patch("app.agent.nodes.retrieve._get_retriever")
    def test_reranker_exception_score_zero(self, mock_get_retriever, mock_get_reranker):
        """DashScopeReranker 异常时 retrieval_score = 0，不抛异常。"""
        from app.agent.nodes.retrieve import retrieve_node

        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = _make_hybrid_results(20)
        mock_get_retriever.return_value = mock_retriever

        mock_reranker = MagicMock()
        mock_reranker.rerank.side_effect = Exception("Reranker 服务不可用")
        mock_get_reranker.return_value = mock_reranker

        state = default_agent_state(query="什么是矩阵？")
        state["rewritten_query"] = "矩阵的定义"

        # 不应抛异常
        result = retrieve_node(state)

        assert result["retrieval_score"] == 0.0
        assert result["retrieved_chunks"] == []

    @patch("app.agent.nodes.retrieve._get_reranker")
    @patch("app.agent.nodes.retrieve._get_retriever")
    def test_network_error_score_zero(self, mock_get_retriever, mock_get_reranker):
        """网络异常（ConnectionError）时 retrieval_score = 0，不抛异常。"""
        from app.agent.nodes.retrieve import retrieve_node

        mock_retriever = MagicMock()
        mock_retriever.retrieve.side_effect = ConnectionError("Connection refused")
        mock_get_retriever.return_value = mock_retriever

        mock_reranker = MagicMock()
        mock_get_reranker.return_value = mock_reranker

        state = default_agent_state(query="什么是概率？")
        state["rewritten_query"] = "概率的定义"

        result = retrieve_node(state)

        assert result["retrieval_score"] == 0.0
        assert result["retrieved_chunks"] == []

    @patch("app.agent.nodes.retrieve._get_reranker")
    @patch("app.agent.nodes.retrieve._get_retriever")
    def test_timeout_error_score_zero(self, mock_get_retriever, mock_get_reranker):
        """超时异常时 retrieval_score = 0，不抛异常。"""
        from app.agent.nodes.retrieve import retrieve_node

        mock_retriever = MagicMock()
        mock_retriever.retrieve.side_effect = TimeoutError("Request timed out")
        mock_get_retriever.return_value = mock_retriever

        mock_reranker = MagicMock()
        mock_get_reranker.return_value = mock_reranker

        state = default_agent_state(query="什么是级数？")
        state["rewritten_query"] = "级数的定义"

        result = retrieve_node(state)

        assert result["retrieval_score"] == 0.0
        assert result["retrieved_chunks"] == []


class TestRetrieveNodeEdgeCases:
    """边界情况测试。"""

    @patch("app.agent.nodes.retrieve._get_reranker")
    @patch("app.agent.nodes.retrieve._get_retriever")
    def test_empty_rewritten_query(self, mock_get_retriever, mock_get_reranker):
        """rewritten_query 为空字符串时，应正常处理。"""
        from app.agent.nodes.retrieve import retrieve_node

        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = []
        mock_get_retriever.return_value = mock_retriever

        mock_reranker = MagicMock()
        mock_reranker.rerank.return_value = []
        mock_get_reranker.return_value = mock_reranker

        state = default_agent_state(query="")
        state["rewritten_query"] = ""

        result = retrieve_node(state)

        assert result["retrieval_score"] == 0.0
        assert result["retrieved_chunks"] == []

    @patch("app.agent.nodes.retrieve._get_reranker")
    @patch("app.agent.nodes.retrieve._get_retriever")
    def test_retriever_returns_empty(self, mock_get_retriever, mock_get_reranker):
        """HybridRetriever 返回空列表时，应正常处理。"""
        from app.agent.nodes.retrieve import retrieve_node

        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = []
        mock_get_retriever.return_value = mock_retriever

        mock_reranker = MagicMock()
        mock_reranker.rerank.return_value = []
        mock_get_reranker.return_value = mock_reranker

        state = default_agent_state(query="冷门话题")
        state["rewritten_query"] = "冷门话题的详细解释"

        result = retrieve_node(state)

        assert result["retrieval_score"] == 0.0
        assert result["retrieved_chunks"] == []


class TestRetrieveNodeConfigInjection:
    """config 注入组件测试。"""

    def test_uses_injected_retriever_from_config(self):
        """config 中注入的 rag_retriever/rag_reranker/rag_embedder 应优先使用。"""
        from app.agent.nodes.retrieve import retrieve_node

        injected_retriever = MagicMock()
        injected_retriever.retrieve.return_value = _make_hybrid_results(20)

        injected_reranker = MagicMock()
        injected_reranker.rerank.return_value = _make_rerank_results(5)

        # 注入的 embedder 使用唯一的返回值，以区分于 autouse fixture 的 mock
        injected_embedder = MagicMock()
        injected_embedder.get_text_embedding.return_value = [0.2] * 1024

        config = {"configurable": {
            "rag_retriever": injected_retriever,
            "rag_reranker": injected_reranker,
            "rag_embedder": injected_embedder,
        }}

        state = default_agent_state(query="什么是导数？")
        state["rewritten_query"] = "导数的定义"

        result = retrieve_node(state, config=config)

        # 验证使用的是注入的组件
        injected_retriever.retrieve.assert_called_once()
        injected_reranker.rerank.assert_called_once()
        # 关键验证：注入的 embedder 被实际调用
        injected_embedder.get_text_embedding.assert_called_once_with("导数的定义")
        assert result["retrieval_score"] > 0.0

    def test_fallback_to_builder_without_config(self):
        """无 config 时应通过 _get_retriever 等 fallback 创建组件。"""
        import app.agent.nodes.retrieve as retrieve_mod
        from app.agent.nodes.retrieve import _get_retriever, _get_reranker, _get_embedder

        # 清除模块级缓存，确保 fallback 路径被触发
        retrieve_mod._cached_retriever = None
        retrieve_mod._cached_reranker = None
        retrieve_mod._cached_embedder = None

        # 无 config → 调用 fallback builder
        with patch("app.agent.nodes.retrieve.build_hybrid_retriever") as mock_build:
            mock_build.return_value = MagicMock()
            retriever = _get_retriever(config=None)
            assert retriever is mock_build.return_value

        # 再次清除缓存
        retrieve_mod._cached_reranker = None
        retrieve_mod._cached_embedder = None

        with patch("app.agent.nodes.retrieve.build_reranker") as mock_build:
            mock_build.return_value = MagicMock()
            reranker = _get_reranker(config=None)
            assert reranker is mock_build.return_value

        retrieve_mod._cached_embedder = None

        with patch("app.agent.nodes.retrieve.build_embedder") as mock_build:
            mock_build.return_value = MagicMock()
            embedder = _get_embedder(config=None)
            assert embedder is mock_build.return_value
