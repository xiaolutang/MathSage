"""
检索专用 API 测试。

覆盖：
  - CONTRACT-006 正常响应
  - 参数校验与错误映射
  - reranker fallback 的显式降级标记
  - 复用 app.state 中的唯一 RAG 组件实例
  - 无状态一致性与基础性能约束
"""

from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager
from unittest import mock

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _create_test_app():
    """在测试环境变量下创建 FastAPI app 实例。"""
    test_env = {
        "NEWAPI_API_KEY": "sk-test-key",
        "DASHSCOPE_API_KEY": "sk-test-dashscope",
        "CORS_ORIGINS": '["http://localhost:5173","http://localhost:3000"]',
    }
    with mock.patch.dict(os.environ, test_env, clear=True):
        import importlib
        import app.config as config_mod
        importlib.reload(config_mod)

        import app.main as main_mod
        importlib.reload(main_mod)
        return main_mod.create_app()


@contextmanager
def _test_client_with_mocked_lifespan():
    """创建屏蔽真实 RAG 初始化副作用的 TestClient。"""
    with mock.patch("app.rag.registry.build_embedder", return_value=mock.MagicMock()), \
         mock.patch("app.rag.registry.build_reranker", return_value=mock.MagicMock()), \
         mock.patch(
             "app.rag.registry.build_hybrid_retriever_bundle",
             return_value=(mock.MagicMock(), mock.MagicMock()),
         ), \
         mock.patch("app.rag.registry.build_chroma_store", return_value=mock.MagicMock()):
        app = _create_test_app()
        with TestClient(app) as client:
            yield app, client


def _make_chunk(chunk_id: str, fallback: bool = False) -> dict:
    metadata = {
        "book": "选择性必修第一册",
        "chapter": "第三章 圆锥曲线的方程",
        "section": "3.1 椭圆",
        "page": 89,
        "chunk_type": "parent",
    }
    if fallback:
        metadata["_fallback"] = True
        metadata["_original_source"] = "hybrid"

    return {
        "chunk_id": chunk_id,
        "text": f"{chunk_id} content",
        "score": 0.9,
        "metadata": metadata,
    }


class TestRetrieveApi:
    """测试 CONTRACT-006。"""

    def _mount_rag_components(self, app, *, fallback: bool = False):
        from app.rag.retrievers.hybrid import HybridResult
        from app.rag.retrievers.reranker import RerankResult

        embedder = mock.MagicMock()
        embedder.get_text_embedding.return_value = [0.1] * 8

        retriever = mock.MagicMock()
        retriever.retrieve.return_value = [
            HybridResult(
                chunk_id="chunk-1",
                text="椭圆定义",
                score=0.8,
                metadata=_make_chunk("chunk-1")["metadata"],
                source="hybrid",
            )
        ]

        reranker = mock.MagicMock()
        reranker.rerank.return_value = [
            RerankResult(
                chunk_id="chunk-1",
                text="椭圆定义",
                score=0.95,
                metadata=_make_chunk("chunk-1", fallback=fallback)["metadata"],
            )
        ]

        vector_store = mock.MagicMock()
        vector_store.count.return_value = 1
        vector_store.get_by_ids.return_value = []

        app.state.rag_embedder = embedder
        app.state.rag_retriever = retriever
        app.state.rag_reranker = reranker
        app.state.rag_vector_store = vector_store

        return embedder, retriever, reranker, vector_store

    def test_returns_chunks_with_complete_metadata(self):
        with _test_client_with_mocked_lifespan() as (app, client):
            _, retriever, reranker, vector_store = self._mount_rag_components(app)
            response = client.post("/api/retrieve", json={"query": "什么是椭圆？"})

        assert response.status_code == 200
        data = response.json()
        assert "chunks" in data
        assert len(data["chunks"]) == 1
        chunk = data["chunks"][0]
        assert chunk["chunk_id"] == "chunk-1"
        assert chunk["text"] == "椭圆定义"
        assert chunk["score"] == 0.95
        assert chunk["metadata"]["book"] == "选择性必修第一册"
        assert chunk["metadata"]["chapter"] == "第三章 圆锥曲线的方程"
        assert chunk["metadata"]["section"] == "3.1 椭圆"
        assert chunk["metadata"]["page"] == 89
        retriever.retrieve.assert_called_once()
        reranker.rerank.assert_called_once()

    def test_empty_query_returns_422(self):
        with _test_client_with_mocked_lifespan() as (app, client):
            self._mount_rag_components(app)
            response = client.post("/api/retrieve", json={"query": "   "})

        assert response.status_code == 422
        assert response.json() == {"detail": "query is required"}

    def test_long_query_is_processed(self):
        long_query = "导数" * 300

        with _test_client_with_mocked_lifespan() as (app, client):
            _, retriever, _, _ = self._mount_rag_components(app)
            response = client.post("/api/retrieve", json={"query": long_query})

        assert response.status_code == 200
        retriever.retrieve.assert_called_once()

    def test_retriever_not_initialized_returns_500(self):
        with _test_client_with_mocked_lifespan() as (app, client):
            app.state.rag_retriever = None
            app.state.rag_embedder = mock.MagicMock()
            app.state.rag_reranker = mock.MagicMock()
            app.state.rag_vector_store = mock.MagicMock()
            response = client.post("/api/retrieve", json={"query": "什么是椭圆？"})

        assert response.status_code == 500
        assert response.json() == {"error": "retriever_not_initialized"}

    def test_vector_store_unavailable_returns_503(self):
        with _test_client_with_mocked_lifespan() as (app, client):
            self._mount_rag_components(app)
            app.state.rag_vector_store = None
            response = client.post("/api/retrieve", json={"query": "什么是椭圆？"})

        assert response.status_code == 503
        assert response.json() == {"error": "retrieval_service_unavailable"}

    def test_reuses_app_state_rag_vector_store(self):
        with _test_client_with_mocked_lifespan() as (app, client):
            embedder, retriever, reranker, vector_store = self._mount_rag_components(app)
            response = client.post("/api/retrieve", json={"query": "什么是椭圆？"})

        assert response.status_code == 200
        vector_store.get_by_ids.assert_not_called()
        retriever.retrieve.assert_called_once()
        reranker.rerank.assert_called_once()
        embedder.get_text_embedding.assert_called_once_with("什么是椭圆？")

    def test_reranker_fallback_exposes_degraded_marker(self):
        with _test_client_with_mocked_lifespan() as (app, client):
            self._mount_rag_components(app, fallback=True)
            response = client.post("/api/retrieve", json={"query": "什么是椭圆？"})

        assert response.status_code == 200
        assert response.json()["degraded"] is True
        assert response.json()["fallback_reason"] == "reranker_timeout"

    def test_reranker_timeout_returns_degraded_fallback_chunks(self):
        from app.rag.retrievers.reranker import RerankResult

        with _test_client_with_mocked_lifespan() as (app, client):
            _, retriever, reranker, vector_store = self._mount_rag_components(app)
            reranker.rerank.return_value = [
                RerankResult(
                    chunk_id="child-1",
                    text="椭圆定义",
                    score=0.8,
                    metadata={
                        "book": "选择性必修第一册",
                        "chapter": "第三章 圆锥曲线的方程",
                        "section": "3.1 椭圆",
                        "page": 89,
                        "chunk_type": "child",
                        "parent_id": "parent-1",
                        "_fallback": True,
                        "_original_source": "hybrid",
                    },
                )
            ]

            response = client.post("/api/retrieve", json={"query": "什么是椭圆？"})

        assert response.status_code == 200
        data = response.json()
        assert data["degraded"] is True
        assert data["fallback_reason"] == "reranker_timeout"
        assert len(data["chunks"]) == 1
        assert data["chunks"][0]["chunk_id"] == "child-1"
        assert data["chunks"][0]["metadata"]["book"] == "选择性必修第一册"
        vector_store.get_by_ids.assert_not_called()
        retriever.retrieve.assert_called_once()
        reranker.rerank.assert_called_once()

    def test_reuses_same_app_state_instances(self):
        with _test_client_with_mocked_lifespan() as (app, client):
            embedder, retriever, reranker, vector_store = self._mount_rag_components(app)
            response = client.post("/api/retrieve", json={"query": "什么是椭圆？"})
            assert app.state.rag_retriever is retriever
            assert app.state.rag_reranker is reranker
            assert app.state.rag_vector_store is vector_store

        assert response.status_code == 200
        from app.config import settings
        retriever.retrieve.assert_called_once_with(
            query="什么是椭圆？",
            top_k=settings.RETRIEVAL_TOP_K,
            query_embedding=[0.1] * 8,
        )
        reranker.rerank.assert_called_once_with(
            query="什么是椭圆？",
            documents=retriever.retrieve.return_value,
            top_n=settings.RERANK_TOP_K,
        )
        embedder.get_text_embedding.assert_called_once_with("什么是椭圆？")

    def test_same_query_is_stateless_and_deterministic_for_100_requests(self):
        with _test_client_with_mocked_lifespan() as (app, client):
            self._mount_rag_components(app)
            payloads = [
                client.post("/api/retrieve", json={"query": "什么是椭圆？"}).json()
                for _ in range(100)
            ]

        first = payloads[0]
        assert all(payload == first for payload in payloads)

    def test_response_time_under_one_second_without_llm(self):
        with _test_client_with_mocked_lifespan() as (app, client):
            self._mount_rag_components(app)
            started_at = time.perf_counter()
            response = client.post("/api/retrieve", json={"query": "什么是椭圆？"})
            elapsed = time.perf_counter() - started_at

        assert response.status_code == 200
        assert elapsed < 1.0
