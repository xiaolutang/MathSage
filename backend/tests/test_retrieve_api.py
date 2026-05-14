"""
检索专用 API 测试。

覆盖：
  - CONTRACT-006 正常响应
  - 参数校验与错误映射
  - reranker fallback 的显式降级标记
  - 复用 app.state 中的唯一 RAG 组件实例
  - 无状态一致性与基础性能约束
  - debug 模式三阶段中间结果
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


# ---------------------------------------------------------------------------
# Debug 模式测试
# ---------------------------------------------------------------------------


class TestRetrieveApiDebug:
    """测试 debug 模式的三阶段中间结果捕获。"""

    def _mount_rag_components(self, app, *, fallback: bool = False):
        from app.rag.retrievers.hybrid import HybridResult
        from app.rag.retrievers.reranker import RerankResult

        embedder = mock.MagicMock()
        embedder.get_text_embedding.return_value = [0.1] * 8

        retriever = mock.MagicMock()
        retriever.retrieve.return_value = [
            HybridResult(
                chunk_id="hybrid-1",
                text="椭圆定义",
                score=0.8,
                metadata=_make_chunk("hybrid-1")["metadata"],
                source="hybrid",
            ),
            HybridResult(
                chunk_id="hybrid-2",
                text="椭圆标准方程",
                score=0.6,
                metadata=_make_chunk("hybrid-2")["metadata"],
                source="bm25",
            ),
        ]

        reranker = mock.MagicMock()
        reranker.rerank.return_value = [
            RerankResult(
                chunk_id="hybrid-1",
                text="椭圆定义",
                score=0.95,
                metadata=_make_chunk("hybrid-1", fallback=fallback)["metadata"],
            ),
        ]

        vector_store = mock.MagicMock()
        vector_store.count.return_value = 2
        vector_store.get_by_ids.return_value = []

        app.state.rag_embedder = embedder
        app.state.rag_retriever = retriever
        app.state.rag_reranker = reranker
        app.state.rag_vector_store = vector_store

        return embedder, retriever, reranker, vector_store

    # ---- 正常：debug=False 时返回结构与修改前完全一致 ----

    def test_debug_false_response_unchanged(self):
        """debug=False（默认）时响应结构不包含 debug 字段。"""
        with _test_client_with_mocked_lifespan() as (app, client):
            self._mount_rag_components(app)
            response = client.post("/api/retrieve", json={"query": "什么是椭圆？", "debug": False})

        assert response.status_code == 200
        data = response.json()
        assert "chunks" in data
        assert "debug" not in data

    def test_debug_default_response_unchanged(self):
        """不传 debug 字段时行为与修改前完全一致。"""
        with _test_client_with_mocked_lifespan() as (app, client):
            self._mount_rag_components(app)
            response = client.post("/api/retrieve", json={"query": "什么是椭圆？"})

        assert response.status_code == 200
        data = response.json()
        assert "chunks" in data
        assert "debug" not in data

    # ---- 正常：debug=True 时返回三阶段数据 ----

    def test_debug_true_returns_three_stages(self):
        """debug=True 时返回 pre_rerank / post_rerank / post_promote 三段数据。"""
        with _test_client_with_mocked_lifespan() as (app, client):
            self._mount_rag_components(app)
            response = client.post("/api/retrieve", json={"query": "什么是椭圆？", "debug": True})

        assert response.status_code == 200
        data = response.json()
        assert "debug" in data
        debug_info = data["debug"]
        assert "pre_rerank" in debug_info
        assert "post_rerank" in debug_info
        assert "post_promote" in debug_info

    def test_debug_true_pre_rerank_contains_hybrid_results(self):
        """pre_rerank 阶段包含 hybrid 检索的原始结果（2 条）。"""
        with _test_client_with_mocked_lifespan() as (app, client):
            self._mount_rag_components(app)
            response = client.post("/api/retrieve", json={"query": "什么是椭圆？", "debug": True})

        data = response.json()
        pre_rerank = data["debug"]["pre_rerank"]
        assert len(pre_rerank) == 2
        assert pre_rerank[0]["chunk_id"] == "hybrid-1"
        assert pre_rerank[0]["score"] == 0.8
        assert pre_rerank[1]["chunk_id"] == "hybrid-2"
        assert pre_rerank[1]["score"] == 0.6

    def test_debug_true_post_rerank_contains_reranked_results(self):
        """post_rerank 阶段包含 reranker 重排后的结果（1 条）。"""
        with _test_client_with_mocked_lifespan() as (app, client):
            self._mount_rag_components(app)
            response = client.post("/api/retrieve", json={"query": "什么是椭圆？", "debug": True})

        data = response.json()
        post_rerank = data["debug"]["post_rerank"]
        assert len(post_rerank) == 1
        assert post_rerank[0]["chunk_id"] == "hybrid-1"
        assert post_rerank[0]["score"] == 0.95

    def test_debug_true_post_promote_contains_final_chunks(self):
        """post_promote 阶段与最终 chunks 一致。"""
        with _test_client_with_mocked_lifespan() as (app, client):
            self._mount_rag_components(app)
            response = client.post("/api/retrieve", json={"query": "什么是椭圆？", "debug": True})

        data = response.json()
        post_promote = data["debug"]["post_promote"]
        chunks = data["chunks"]
        assert post_promote == chunks

    def test_debug_true_uniform_chunk_structure(self):
        """三阶段数据结构统一为 {chunk_id, text, score, metadata}。"""
        with _test_client_with_mocked_lifespan() as (app, client):
            self._mount_rag_components(app)
            response = client.post("/api/retrieve", json={"query": "什么是椭圆？", "debug": True})

        data = response.json()
        for stage_name in ("pre_rerank", "post_rerank", "post_promote"):
            for chunk in data["debug"][stage_name]:
                assert "chunk_id" in chunk
                assert "text" in chunk
                assert "score" in chunk
                assert "metadata" in chunk
                assert isinstance(chunk["metadata"], dict)

    # ---- 边界：reranker fallback 时 post_rerank 与 pre_rerank 前 top_n 一致 ----

    def test_debug_reranker_fallback_post_rerank_matches_pre_rerank_top_n(self):
        """reranker fallback 时 post_rerank 包含 fallback 的结果。"""
        from app.rag.retrievers.hybrid import HybridResult
        from app.rag.retrievers.reranker import RerankResult

        with _test_client_with_mocked_lifespan() as (app, client):
            embedder, retriever, reranker, vector_store = self._mount_rag_components(app, fallback=True)
            # 让 reranker 返回带 _fallback 标记的结果（模拟 fallback）
            reranker.rerank.return_value = [
                RerankResult(
                    chunk_id="hybrid-1",
                    text="椭圆定义",
                    score=0.8,
                    metadata={
                        **_make_chunk("hybrid-1")["metadata"],
                        "_fallback": True,
                        "_original_source": "hybrid",
                    },
                ),
                RerankResult(
                    chunk_id="hybrid-2",
                    text="椭圆标准方程",
                    score=0.6,
                    metadata={
                        **_make_chunk("hybrid-2")["metadata"],
                        "_fallback": True,
                        "_original_source": "hybrid",
                    },
                ),
            ]
            response = client.post("/api/retrieve", json={"query": "什么是椭圆？", "debug": True})

        data = response.json()
        pre_rerank = data["debug"]["pre_rerank"]
        post_rerank = data["debug"]["post_rerank"]
        # fallback 时 post_rerank 的 chunk_id 与 pre_rerank 对应
        pre_ids = [c["chunk_id"] for c in pre_rerank]
        post_ids = [c["chunk_id"] for c in post_rerank]
        assert set(post_ids) == set(pre_ids)
        # 确认标记了 degraded
        assert data["degraded"] is True

    # ---- 边界：promote 异常降级时 post_promote 与 post_rerank 一致 ----

    def test_debug_promote_error_post_promote_equals_post_rerank(self):
        """promote 异常降级时 post_promote 与 post_rerank 一致。"""
        with _test_client_with_mocked_lifespan() as (app, client):
            _, _, _, vector_store = self._mount_rag_components(app)
            # 模拟 promote 抛异常
            vector_store.get_by_ids.side_effect = RuntimeError("chroma down")
            # 注意：retrieve route 使用 promote_fallback_results=False，
            # 但 fallback=True 时 should_promote=False，不会调 promote。
            # 这里需要正常非 fallback 路径但 promote 失败。
            # 我们重新设置 vector_store，让它在 get_by_ids 时抛异常
            # 且 reranker 返回非 fallback 结果（child 类型触发 promote）
            from app.rag.retrievers.reranker import RerankResult
            app.state.rag_reranker.rerank.return_value = [
                RerankResult(
                    chunk_id="child-1",
                    text="椭圆定义",
                    score=0.95,
                    metadata={
                        **_make_chunk("child-1")["metadata"],
                        "chunk_type": "child",
                        "parent_id": "parent-1",
                    },
                )
            ]
            response = client.post("/api/retrieve", json={"query": "什么是椭圆？", "debug": True})

        data = response.json()
        post_rerank = data["debug"]["post_rerank"]
        post_promote = data["debug"]["post_promote"]
        # promote 异常后降级使用 rerank 结果
        assert post_promote[0]["chunk_id"] == post_rerank[0]["chunk_id"]

    # ---- 边界：hybrid 返回空结果时三阶段均为空列表 ----

    def test_debug_empty_hybrid_results_all_stages_empty(self):
        """hybrid 返回空结果时三阶段均为空列表，不返回 None。"""
        with _test_client_with_mocked_lifespan() as (app, client):
            embedder, retriever, reranker, vector_store = self._mount_rag_components(app)
            retriever.retrieve.return_value = []
            reranker.rerank.return_value = []
            response = client.post("/api/retrieve", json={"query": "什么是椭圆？", "debug": True})

        data = response.json()
        assert data["debug"]["pre_rerank"] == []
        assert data["debug"]["post_rerank"] == []
        assert data["debug"]["post_promote"] == []
        assert data["chunks"] == []

    # ---- 回归：debug 模式下已有测试的等价行为 ----

    def test_debug_true_chunks_same_as_normal(self):
        """debug=True 时 chunks 内容与正常模式一致。"""
        with _test_client_with_mocked_lifespan() as (app, client):
            self._mount_rag_components(app)
            normal = client.post("/api/retrieve", json={"query": "什么是椭圆？"})
            debug = client.post("/api/retrieve", json={"query": "什么是椭圆？", "debug": True})

        normal_chunks = normal.json()["chunks"]
        debug_chunks = debug.json()["chunks"]
        assert normal_chunks == debug_chunks
