"""
DashScope Reranker 集成测试。

TDD 测试覆盖：
  - 正常：top-20 chunks 重排为 top-5
  - 边界：输入少于 5 个 chunks 时返回全部
  - 异常：DashScope Reranker API 超时时 fallback 到输入前 top_n 个
  - 异常：API key 无效时报错而非崩溃
  - 正常：Reranker score 可用于后续质量评估
  - 正常：返回结果按相关度降序排列
  - 正常：空输入返回空列表
  - 正常：return_documents=True 时返回文本
"""

from __future__ import annotations

import pytest
from dataclasses import dataclass
from typing import Any, Dict, List
from unittest import mock

from app.rag.retrievers.hybrid import HybridResult
from app.rag.retrievers.reranker import DashScopeReranker, RerankResult


# ---------------------------------------------------------------------------
# 测试数据工厂
# ---------------------------------------------------------------------------


def make_hybrid_results(count: int, prefix: str = "chunk") -> List[HybridResult]:
    """生成指定数量的 HybridResult 测试数据。"""
    results = []
    for i in range(count):
        results.append(
            HybridResult(
                chunk_id=f"{prefix}_{i:03d}",
                text=f"这是第 {i} 个文档块的内容，包含一些测试文本。",
                score=0.1 * (count - i),  # 递减分数模拟 RRF 排序
                metadata={"source": "hybrid", "page": i},
                source="hybrid",
            )
        )
    return results


def make_mock_rerank_response(
    results: List[Dict[str, Any]],
    status_code: int = 200,
    request_id: str = "test-req-001",
):
    """构造一个 mock 的 DashScope ReRankResponse。"""
    mock_response = mock.MagicMock()
    mock_response.status_code = status_code
    mock_response.request_id = request_id
    mock_response.code = ""
    mock_response.message = ""

    if status_code == 200:
        mock_response.output = {"results": results}
        mock_response.usage = {"total_tokens": 100}
    else:
        mock_response.output = None
        mock_response.usage = None
        mock_response.code = "InvalidApiKey"
        mock_response.message = "Invalid API key"

    return mock_response


# ---------------------------------------------------------------------------
# 测试用例
# ---------------------------------------------------------------------------


class TestDashScopeRerankerNormal:
    """正常路径测试。"""

    def test_rerank_top20_to_top5(self):
        """正常：top-20 chunks 重排为 top-5。"""
        # 构造 20 个 HybridResult
        input_results = make_hybrid_results(20)

        # 构造 mock 响应：返回 top-5 重排结果
        rerank_output = [
            {"index": 3, "relevance_score": 0.95, "document": {"text": input_results[3].text}},
            {"index": 0, "relevance_score": 0.88, "document": {"text": input_results[0].text}},
            {"index": 7, "relevance_score": 0.82, "document": {"text": input_results[7].text}},
            {"index": 15, "relevance_score": 0.75, "document": {"text": input_results[15].text}},
            {"index": 1, "relevance_score": 0.68, "document": {"text": input_results[1].text}},
        ]
        mock_response = make_mock_rerank_response(rerank_output)

        reranker = DashScopeReranker(api_key="test-key")

        with mock.patch(
            "app.rag.retrievers.reranker.TextReRank.call",
            return_value=mock_response,
        ) as mock_call:
            results = reranker.rerank(
                query="测试查询",
                documents=input_results,
                top_n=5,
            )

        # 验证 API 调用参数
        mock_call.assert_called_once()
        call_kwargs = mock_call.call_args
        assert call_kwargs[1]["model"] == "gte-rerank"
        assert call_kwargs[1]["query"] == "测试查询"
        assert call_kwargs[1]["top_n"] == 5
        assert call_kwargs[1]["return_documents"] is True
        assert len(call_kwargs[1]["documents"]) == 20

        # 验证返回结果
        assert len(results) == 5
        assert all(isinstance(r, RerankResult) for r in results)

        # 验证按相关度降序排列
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

        # 验证分数
        assert results[0].score == pytest.approx(0.95, abs=0.01)
        assert results[0].chunk_id == "chunk_003"
        assert results[1].score == pytest.approx(0.88, abs=0.01)
        assert results[1].chunk_id == "chunk_000"

    def test_rerank_score_available_for_quality_eval(self):
        """正常：Reranker score 可用于后续质量评估。"""
        input_results = make_hybrid_results(5)

        rerank_output = [
            {"index": 0, "relevance_score": 0.99, "document": {"text": input_results[0].text}},
        ]
        mock_response = make_mock_rerank_response(rerank_output)

        reranker = DashScopeReranker(api_key="test-key")

        with mock.patch(
            "app.rag.retrievers.reranker.TextReRank.call",
            return_value=mock_response,
        ):
            results = reranker.rerank(
                query="测试查询",
                documents=input_results,
                top_n=1,
            )

        # score 是 float 且在 [0, 1] 范围内
        assert isinstance(results[0].score, float)
        assert 0.0 <= results[0].score <= 1.0

        # metadata 中保留了原始信息
        assert "source" in results[0].metadata

    def test_rerank_preserves_text_and_metadata(self):
        """正常：重排结果保留原始文本和元数据。"""
        input_results = [
            HybridResult(
                chunk_id="chunk_001",
                text="原始文本内容 A",
                score=0.5,
                metadata={"source": "dense", "page": 1, "chapter": "2.1"},
                source="dense",
            ),
            HybridResult(
                chunk_id="chunk_002",
                text="原始文本内容 B",
                score=0.3,
                metadata={"source": "bm25", "page": 3},
                source="bm25",
            ),
        ]

        rerank_output = [
            {"index": 1, "relevance_score": 0.9, "document": {"text": "原始文本内容 B"}},
            {"index": 0, "relevance_score": 0.5, "document": {"text": "原始文本内容 A"}},
        ]
        mock_response = make_mock_rerank_response(rerank_output)

        reranker = DashScopeReranker(api_key="test-key")

        with mock.patch(
            "app.rag.retrievers.reranker.TextReRank.call",
            return_value=mock_response,
        ):
            results = reranker.rerank(
                query="测试",
                documents=input_results,
                top_n=2,
            )

        assert results[0].chunk_id == "chunk_002"
        assert results[0].text == "原始文本内容 B"
        assert results[0].metadata["page"] == 3
        assert results[1].chunk_id == "chunk_001"
        assert results[1].text == "原始文本内容 A"
        assert results[1].metadata["chapter"] == "2.1"


class TestDashScopeRerankerBoundary:
    """边界条件测试。"""

    def test_fewer_than_top_n_returns_all(self):
        """边界：输入少于 top_n 个 chunks 时返回全部。"""
        input_results = make_hybrid_results(3)

        rerank_output = [
            {"index": 2, "relevance_score": 0.95, "document": {"text": input_results[2].text}},
            {"index": 0, "relevance_score": 0.80, "document": {"text": input_results[0].text}},
            {"index": 1, "relevance_score": 0.60, "document": {"text": input_results[1].text}},
        ]
        mock_response = make_mock_rerank_response(rerank_output)

        reranker = DashScopeReranker(api_key="test-key")

        with mock.patch(
            "app.rag.retrievers.reranker.TextReRank.call",
            return_value=mock_response,
        ):
            # 请求 top-5 但只有 3 个输入
            results = reranker.rerank(
                query="测试查询",
                documents=input_results,
                top_n=5,
            )

        # 返回全部 3 个结果（API 返回了 3 个）
        assert len(results) == 3
        assert results[0].score == pytest.approx(0.95, abs=0.01)

    def test_empty_input_returns_empty(self):
        """边界：空输入返回空列表。"""
        reranker = DashScopeReranker(api_key="test-key")

        with mock.patch(
            "app.rag.retrievers.reranker.TextReRank.call",
        ) as mock_call:
            results = reranker.rerank(
                query="测试查询",
                documents=[],
                top_n=5,
            )

        # 空输入不调用 API
        mock_call.assert_not_called()
        assert results == []

    def test_single_input_returns_single(self):
        """边界：单个输入正常返回。"""
        input_results = make_hybrid_results(1)

        rerank_output = [
            {"index": 0, "relevance_score": 0.85, "document": {"text": input_results[0].text}},
        ]
        mock_response = make_mock_rerank_response(rerank_output)

        reranker = DashScopeReranker(api_key="test-key")

        with mock.patch(
            "app.rag.retrievers.reranker.TextReRank.call",
            return_value=mock_response,
        ):
            results = reranker.rerank(
                query="测试查询",
                documents=input_results,
                top_n=5,
            )

        assert len(results) == 1
        assert results[0].score == pytest.approx(0.85, abs=0.01)

    def test_top_n_equals_input_count(self):
        """边界：top_n 等于输入数量。"""
        input_results = make_hybrid_results(5)

        rerank_output = [
            {"index": i, "relevance_score": 0.9 - i * 0.1, "document": {"text": input_results[i].text}}
            for i in range(5)
        ]
        mock_response = make_mock_rerank_response(rerank_output)

        reranker = DashScopeReranker(api_key="test-key")

        with mock.patch(
            "app.rag.retrievers.reranker.TextReRank.call",
            return_value=mock_response,
        ):
            results = reranker.rerank(
                query="测试查询",
                documents=input_results,
                top_n=5,
            )

        assert len(results) == 5


class TestDashScopeRerankerError:
    """异常路径测试。"""

    def test_api_timeout_fallback_to_input_top_n(self):
        """异常：API 超时时 fallback 到输入前 top_n 个结果。"""
        input_results = make_hybrid_results(20)

        reranker = DashScopeReranker(api_key="test-key")

        with mock.patch(
            "app.rag.retrievers.reranker.TextReRank.call",
            side_effect=TimeoutError("Connection timed out"),
        ):
            results = reranker.rerank(
                query="测试查询",
                documents=input_results,
                top_n=5,
            )

        # fallback：返回输入的前 5 个
        assert len(results) == 5
        # 分数应该是原始 RRF 分数
        assert results[0].chunk_id == "chunk_000"
        assert results[0].metadata.get("_fallback") is True

    def test_api_connection_error_fallback(self):
        """异常：网络连接错误时 fallback。"""
        input_results = make_hybrid_results(10)

        reranker = DashScopeReranker(api_key="test-key")

        with mock.patch(
            "app.rag.retrievers.reranker.TextReRank.call",
            side_effect=ConnectionError("Network unreachable"),
        ):
            results = reranker.rerank(
                query="测试查询",
                documents=input_results,
                top_n=5,
            )

        assert len(results) == 5
        assert results[0].metadata.get("_fallback") is True

    def test_api_general_exception_fallback(self):
        """异常：API 抛出一般异常时 fallback。"""
        input_results = make_hybrid_results(10)

        reranker = DashScopeReranker(api_key="test-key")

        with mock.patch(
            "app.rag.retrievers.reranker.TextReRank.call",
            side_effect=RuntimeError("Unknown error"),
        ):
            results = reranker.rerank(
                query="测试查询",
                documents=input_results,
                top_n=5,
            )

        assert len(results) == 5

    def test_api_non_200_response_fallback(self):
        """异常：API 返回非 200 状态码时 fallback。"""
        input_results = make_hybrid_results(10)

        mock_response = make_mock_rerank_response([], status_code=400)
        reranker = DashScopeReranker(api_key="test-key")

        with mock.patch(
            "app.rag.retrievers.reranker.TextReRank.call",
            return_value=mock_response,
        ):
            results = reranker.rerank(
                query="测试查询",
                documents=input_results,
                top_n=5,
            )

        # 非 200 应该 fallback
        assert len(results) == 5
        assert results[0].metadata.get("_fallback") is True

    def test_invalid_api_key_reports_error(self):
        """异常：API key 无效时报错（非崩溃，fallback）。"""
        input_results = make_hybrid_results(10)

        # 构造 InvalidApiKey 响应
        mock_response = mock.MagicMock()
        mock_response.status_code = 400
        mock_response.code = "InvalidApiKey"
        mock_response.message = "Invalid API key provided"

        reranker = DashScopeReranker(api_key="invalid-key")

        with mock.patch(
            "app.rag.retrievers.reranker.TextReRank.call",
            return_value=mock_response,
        ):
            # 应该 fallback 而非崩溃
            results = reranker.rerank(
                query="测试查询",
                documents=input_results,
                top_n=5,
            )

        assert len(results) == 5
        assert results[0].metadata.get("_fallback") is True

    def test_fallback_preserves_original_scores(self):
        """异常：fallback 时保留原始分数用于后续质量评估。"""
        input_results = [
            HybridResult(chunk_id="c1", text="文本A", score=0.0164, metadata={}, source="dense"),
            HybridResult(chunk_id="c2", text="文本B", score=0.0161, metadata={}, source="bm25"),
            HybridResult(chunk_id="c3", text="文本C", score=0.0159, metadata={}, source="hybrid"),
        ]

        reranker = DashScopeReranker(api_key="test-key")

        with mock.patch(
            "app.rag.retrievers.reranker.TextReRank.call",
            side_effect=TimeoutError("timeout"),
        ):
            results = reranker.rerank(
                query="测试查询",
                documents=input_results,
                top_n=3,
            )

        # fallback 结果保留原始分数
        assert results[0].score == pytest.approx(0.0164, abs=0.0001)
        assert results[1].score == pytest.approx(0.0161, abs=0.0001)
        assert results[2].score == pytest.approx(0.0159, abs=0.0001)

    def test_fallback_with_fewer_results_than_top_n(self):
        """异常：fallback 时输入少于 top_n，返回全部输入。"""
        input_results = make_hybrid_results(3)

        reranker = DashScopeReranker(api_key="test-key")

        with mock.patch(
            "app.rag.retrievers.reranker.TextReRank.call",
            side_effect=TimeoutError("timeout"),
        ):
            results = reranker.rerank(
                query="测试查询",
                documents=input_results,
                top_n=10,
            )

        # fallback 返回全部 3 个（少于 top_n=10）
        assert len(results) == 3


class TestDashScopeRerankerInit:
    """初始化测试。"""

    def test_default_model(self):
        """默认使用 gte-rerank 模型。"""
        reranker = DashScopeReranker(api_key="test-key")
        assert reranker.model == "gte-rerank"

    def test_custom_model(self):
        """支持自定义模型。"""
        reranker = DashScopeReranker(api_key="test-key", model="custom-rerank")
        assert reranker.model == "custom-rerank"

    def test_default_timeout(self):
        """默认超时时间。"""
        reranker = DashScopeReranker(api_key="test-key")
        assert reranker.timeout > 0

    def test_custom_timeout(self):
        """支持自定义超时时间。"""
        reranker = DashScopeReranker(api_key="test-key", timeout=30)
        assert reranker.timeout == 30


class TestRerankResult:
    """RerankResult 数据结构测试。"""

    def test_rerank_result_fields(self):
        """RerankResult 包含所有必要字段。"""
        result = RerankResult(
            chunk_id="test_001",
            text="测试文本",
            score=0.95,
            metadata={"page": 1},
        )
        assert result.chunk_id == "test_001"
        assert result.text == "测试文本"
        assert result.score == 0.95
        assert result.metadata == {"page": 1}

    def test_rerank_result_default_metadata(self):
        """metadata 默认为空字典。"""
        result = RerankResult(
            chunk_id="test_001",
            text="测试文本",
            score=0.5,
        )
        assert result.metadata == {}
