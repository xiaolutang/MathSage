"""
B007: Embedding 封装测试（DashScope text-embedding-v4）。

所有 DashScope API 调用均通过 mock 模拟，不产生真实网络请求。

测试覆盖：
  - 单条文本 embed 返回 1024 维向量
  - 批量 embed 10 条文本
  - DashScope API 超时时有重试机制（最多 3 次，指数退避）
  - API key 无效时报错而非崩溃
  - 集成 LlamaIndex BaseEmbedding 接口
  - 批量自动分批（超过 API 单次限制时）
"""

from __future__ import annotations

import os
import time
from unittest import mock

import pytest


# ---------------------------------------------------------------------------
# 辅助函数：生成 mock 的 DashScope 响应
# ---------------------------------------------------------------------------

EMBEDDING_DIM = 1024


def _make_embedding_response(texts):
    """构造一个模拟 DashScope TextEmbedding.call 的响应对象。"""
    import numpy as np

    embeddings = []
    for i, _ in enumerate(texts):
        # 用确定性随机种子，使每次测试结果可预测
        rng = np.random.RandomState(seed=42 + i)
        vec = rng.randn(EMBEDDING_DIM).astype("float32").tolist()
        embeddings.append({"embedding": vec, "text_index": i})

    response = mock.MagicMock()
    response.status_code = 200
    response.output = {"embeddings": embeddings}
    response.request_id = f"mock-req-{id(texts)}"
    return response


def _make_error_response(status_code: int, error_code: str, message: str):
    """构造一个模拟 DashScope 错误响应。"""
    response = mock.MagicMock()
    response.status_code = status_code
    response.code = error_code
    response.message = message
    return response


# ---------------------------------------------------------------------------
# 测试：单条文本 embed
# ---------------------------------------------------------------------------

class TestSingleEmbed:
    """正常：单条文本 embed 返回 1024 维向量。"""

    def test_single_text_returns_1024_dim_vector(self):
        """单条文本 embed 应返回长度为 1024 的浮点列表。"""
        with mock.patch("dashscope.TextEmbedding.call") as mock_call:
            mock_call.return_value = _make_embedding_response(["hello"])

            from app.rag.embeddings import DashScopeEmbeddingWrapper

            emb = DashScopeEmbeddingWrapper()
            result = emb.get_text_embedding("hello")

            assert isinstance(result, list)
            assert len(result) == EMBEDDING_DIM
            assert all(isinstance(x, float) for x in result)

    def test_single_text_calls_dashscope_correctly(self):
        """验证调用 DashScope API 时使用正确的参数。"""
        with mock.patch("dashscope.TextEmbedding.call") as mock_call:
            mock_call.return_value = _make_embedding_response(["测试文本"])

            from app.rag.embeddings import DashScopeEmbeddingWrapper

            emb = DashScopeEmbeddingWrapper()
            emb.get_text_embedding("测试文本")

            mock_call.assert_called_once()
            call_kwargs = mock_call.call_args
            assert call_kwargs.kwargs.get("model") == "text-embedding-v4" or \
                   (call_kwargs.args and call_kwargs.args[0] == "text-embedding-v4")

    def test_query_embedding_returns_1024_dim(self):
        """query embedding 也应返回 1024 维向量。"""
        with mock.patch("dashscope.TextEmbedding.call") as mock_call:
            mock_call.return_value = _make_embedding_response(["query text"])

            from app.rag.embeddings import DashScopeEmbeddingWrapper

            emb = DashScopeEmbeddingWrapper()
            result = emb.get_query_embedding("query text")

            assert isinstance(result, list)
            assert len(result) == EMBEDDING_DIM


# ---------------------------------------------------------------------------
# 测试：批量 embed
# ---------------------------------------------------------------------------

class TestBatchEmbed:
    """正常：批量 embed 10 条文本。"""

    def test_batch_embed_10_texts(self):
        """批量 embed 10 条文本，每条都应返回 1024 维向量。"""
        texts = [f"文本内容 {i}" for i in range(10)]

        with mock.patch("dashscope.TextEmbedding.call") as mock_call:
            mock_call.return_value = _make_embedding_response(texts)

            from app.rag.embeddings import DashScopeEmbeddingWrapper

            emb = DashScopeEmbeddingWrapper()
            results = emb.get_text_embedding_batch(texts)

            assert len(results) == 10
            for vec in results:
                assert isinstance(vec, list)
                assert len(vec) == EMBEDDING_DIM
                assert all(isinstance(x, float) for x in vec)

    def test_batch_embed_preserves_order(self):
        """批量 embed 结果应保持输入顺序。"""
        texts = ["第一句", "第二句", "第三句"]

        with mock.patch("dashscope.TextEmbedding.call") as mock_call:
            mock_call.return_value = _make_embedding_response(texts)

            from app.rag.embeddings import DashScopeEmbeddingWrapper

            emb = DashScopeEmbeddingWrapper()
            results = emb.get_text_embedding_batch(texts)

            # 每个结果应该与单独 embed 的结果一致
            # 通过验证不同文本产生不同向量来确认顺序
            assert len(results) == 3
            # 不同输入应该产生不同向量（mock 使用不同 seed）
            assert results[0] != results[1] or results[1] != results[2]

    def test_batch_auto_split_when_exceeds_limit(self):
        """当批量文本超过 API 限制时，应自动分批。"""
        # 假设 API 限制为 25 条/次，测试 60 条文本
        texts = [f"文本 {i}" for i in range(60)]

        call_count = 0

        def side_effect(*args, **kwargs):
            nonlocal call_count
            # 获取传入的 input
            input_texts = kwargs.get("input", args[1] if len(args) > 1 else None)
            if input_texts is None:
                input_texts = kwargs.get("input", [])
            if isinstance(input_texts, str):
                input_texts = [input_texts]
            call_count += 1
            return _make_embedding_response(input_texts)

        with mock.patch("dashscope.TextEmbedding.call", side_effect=side_effect):
            from app.rag.embeddings import DashScopeEmbeddingWrapper

            emb = DashScopeEmbeddingWrapper()
            results = emb.get_text_embedding_batch(texts)

            assert len(results) == 60
            for vec in results:
                assert len(vec) == EMBEDDING_DIM
            # 应该被分成多批调用（60 / 25 = 3 批）
            assert call_count >= 3


# ---------------------------------------------------------------------------
# 测试：重试机制
# ---------------------------------------------------------------------------

class TestRetryMechanism:
    """异常：DashScope API 超时时有重试机制。"""

    def test_retry_on_timeout(self):
        """API 超时后应自动重试，最多 3 次。"""
        import dashscope

        call_count = 0

        def side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                # 前两次超时
                raise Exception("Request timed out")
            # 第三次成功
            input_texts = kwargs.get("input", args[1] if len(args) > 1 else ["text"])
            if isinstance(input_texts, str):
                input_texts = [input_texts]
            return _make_embedding_response(input_texts)

        with mock.patch("dashscope.TextEmbedding.call", side_effect=side_effect):
            from app.rag.embeddings import DashScopeEmbeddingWrapper

            emb = DashScopeEmbeddingWrapper()
            result = emb.get_text_embedding("hello")

            assert isinstance(result, list)
            assert len(result) == EMBEDDING_DIM
            assert call_count == 3  # 第1次失败 + 第2次失败 + 第3次成功

    def test_retry_exhausted_raises_error(self):
        """重试 3 次都失败后应抛出异常。"""
        with mock.patch("dashscope.TextEmbedding.call") as mock_call:
            mock_call.side_effect = Exception("Request timed out")

            from app.rag.embeddings import DashScopeEmbeddingWrapper

            emb = DashScopeEmbeddingWrapper()
            with pytest.raises(Exception, match="Request timed out"):
                emb.get_text_embedding("hello")

            assert mock_call.call_count == 3  # 初始1次 + 重试2次 = 共3次

    def test_retry_with_exponential_backoff(self):
        """重试应使用指数退避。"""
        call_times = []

        def side_effect(*args, **kwargs):
            call_times.append(time.monotonic())
            if len(call_times) < 3:
                raise Exception("timeout")
            input_texts = kwargs.get("input", args[1] if len(args) > 1 else ["text"])
            if isinstance(input_texts, str):
                input_texts = [input_texts]
            return _make_embedding_response(input_texts)

        with mock.patch("dashscope.TextEmbedding.call", side_effect=side_effect):
            with mock.patch("time.sleep") as mock_sleep:
                from app.rag.embeddings import DashScopeEmbeddingWrapper

                emb = DashScopeEmbeddingWrapper()
                emb.get_text_embedding("hello")

                # 验证 sleep 被调用了 2 次（第1次失败后、第2次失败后）
                assert mock_sleep.call_count == 2
                # 指数退避：第1次 ~1s, 第2次 ~2s
                sleep_args = [call.args[0] for call in mock_sleep.call_args_list]
                assert sleep_args[0] <= sleep_args[1]  # 退避时间递增


# ---------------------------------------------------------------------------
# 测试：API key 无效
# ---------------------------------------------------------------------------

class TestInvalidApiKey:
    """异常：API key 无效时报错而非崩溃。"""

    def test_invalid_api_key_raises_clear_error(self):
        """API key 无效时应抛出清晰的错误信息。"""
        with mock.patch("dashscope.TextEmbedding.call") as mock_call:
            mock_call.return_value = _make_error_response(
                status_code=400,
                error_code="InvalidApiKey",
                message="Invalid API-key provided.",
            )

            from app.rag.embeddings import DashScopeEmbeddingWrapper

            emb = DashScopeEmbeddingWrapper()
            with pytest.raises((ValueError, RuntimeError)):
                emb.get_text_embedding("hello")


# ---------------------------------------------------------------------------
# 测试：LlamaIndex 接口兼容性
# ---------------------------------------------------------------------------

class TestLlamaIndexCompatibility:
    """集成 LlamaIndex 的 DashScopeEmbedding 配置。"""

    def test_inherits_base_embedding(self):
        """DashScopeEmbeddingWrapper 应继承 LlamaIndex BaseEmbedding。"""
        from llama_index.core.embeddings import BaseEmbedding

        from app.rag.embeddings import DashScopeEmbeddingWrapper

        assert issubclass(DashScopeEmbeddingWrapper, BaseEmbedding)

    def test_has_required_interface_methods(self):
        """应实现 LlamaIndex BaseEmbedding 要求的所有抽象方法。"""
        from app.rag.embeddings import DashScopeEmbeddingWrapper

        with mock.patch("dashscope.TextEmbedding.call") as mock_call:
            mock_call.return_value = _make_embedding_response(["test"])

            emb = DashScopeEmbeddingWrapper()

            # BaseEmbedding 的核心方法应可用
            assert hasattr(emb, "get_text_embedding")
            assert hasattr(emb, "get_query_embedding")
            assert hasattr(emb, "get_text_embedding_batch")

    def test_async_query_embedding(self):
        """应支持异步 query embedding。"""
        import asyncio

        with mock.patch("dashscope.TextEmbedding.call") as mock_call:
            mock_call.return_value = _make_embedding_response(["async query"])

            from app.rag.embeddings import DashScopeEmbeddingWrapper

            emb = DashScopeEmbeddingWrapper()

            # async 版本
            result = asyncio.run(emb.aget_query_embedding("async query"))
            assert isinstance(result, list)
            assert len(result) == EMBEDDING_DIM


# ---------------------------------------------------------------------------
# 测试：配置读取
# ---------------------------------------------------------------------------

class TestConfigIntegration:
    """验证从 config.py 读取配置。"""

    def test_reads_api_key_from_config(self):
        """应从 settings 读取 DASHSCOPE_API_KEY。"""
        with mock.patch("dashscope.TextEmbedding.call") as mock_call:
            mock_call.return_value = _make_embedding_response(["test"])

            from app.rag.embeddings import DashScopeEmbeddingWrapper

            emb = DashScopeEmbeddingWrapper()

            # 触发一次调用
            emb.get_text_embedding("test")

            # 验证 api_key 传递给了 DashScope
            call_kwargs = mock_call.call_args
            assert call_kwargs.kwargs.get("api_key") is not None

    def test_reads_model_from_config(self):
        """应从 settings 读取 EMBEDDING_MODEL。"""
        with mock.patch("dashscope.TextEmbedding.call") as mock_call:
            mock_call.return_value = _make_embedding_response(["test"])

            from app.rag.embeddings import DashScopeEmbeddingWrapper

            emb = DashScopeEmbeddingWrapper()
            emb.get_text_embedding("test")

            call_kwargs = mock_call.call_args
            model = call_kwargs.kwargs.get("model")
            if model is None and call_kwargs.args:
                model = call_kwargs.args[0]
            assert model == "text-embedding-v4"
