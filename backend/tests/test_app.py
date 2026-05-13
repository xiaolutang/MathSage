"""
FastAPI 应用骨架测试。

覆盖：
  - app 实例创建
  - CORS 中间件配置
  - 路由注册（/api/health, /api/chat, /api/conversations, /api/images）
  - 全局异常处理器（ValidationError, HTTPException, 通用异常）
  - Lifespan 管理（启动时初始化 embedding 和 vector store）
  - uvicorn 启动入口参数
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from unittest import mock

import pytest
from fastapi.testclient import TestClient

# 确保 backend 目录在路径中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ---------------------------------------------------------------------------
# Helper: 创建 app 的工厂，使用测试环境变量
# ---------------------------------------------------------------------------

def _create_test_app():
    """在测试环境变量下创建 FastAPI app 实例。"""
    test_env = {
        "NEWAPI_API_KEY": "sk-test-key",
        "DASHSCOPE_API_KEY": "sk-test-dashscope",
        "CORS_ORIGINS": '["http://localhost:5173","http://localhost:3000"]',
    }
    with mock.patch.dict(os.environ, test_env, clear=True):
        # 重新加载 app.config 确保使用测试环境变量
        import importlib
        import app.config as config_mod
        importlib.reload(config_mod)

        import app.main as main_mod
        importlib.reload(main_mod)
        return main_mod.app


# ===========================================================================
# 1. App 实例创建
# ===========================================================================

class TestAppCreation:
    """测试 FastAPI app 实例是否正确创建。"""

    def test_app_instance_is_fastapi(self):
        """app 应该是 FastAPI 实例。"""
        app = _create_test_app()
        from fastapi import FastAPI
        assert isinstance(app, FastAPI)

    def test_app_title_set(self):
        """app 应该有合理的标题。"""
        app = _create_test_app()
        assert app.title is not None
        assert len(app.title) > 0


# ===========================================================================
# 2. CORS 配置
# ===========================================================================

class TestCORSConfiguration:
    """测试 CORS 中间件配置。"""

    def test_cors_middleware_registered(self):
        """CORS 中间件应该已注册。"""
        app = _create_test_app()
        # 检查是否有 CORSMiddleware 在 middleware_stack 中
        cors_found = False
        for middleware in app.user_middleware:
            if "CORSMiddleware" in str(middleware):
                cors_found = True
                break
        assert cors_found, "CORSMiddleware not found in app middlewares"

    def test_cors_allows_configured_origins(self):
        """CORS 应该允许 settings.CORS_ORIGINS 中配置的源。"""
        client = TestClient(_create_test_app())
        response = client.options(
            "/api/health",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"

    def test_cors_blocks_unknown_origin(self):
        """CORS 应该阻止不在 CORS_ORIGINS 列表中的源。"""
        client = TestClient(_create_test_app())
        response = client.options(
            "/api/health",
            headers={
                "Origin": "http://evil.example.com",
                "Access-Control-Request-Method": "GET",
            },
        )
        # 不匹配的 origin 不应返回 access-control-allow-origin header
        assert response.headers.get("access-control-allow-origin") != "http://evil.example.com"


# ===========================================================================
# 3. 路由注册
# ===========================================================================

class TestRouteRegistration:
    """测试路由是否正确注册。"""

    def _get_route_paths(self, app):
        """获取所有已注册路由的路径。"""
        return [route.path for route in app.routes]

    def test_health_route_registered(self):
        """/api/health 路由应已注册。"""
        paths = self._get_route_paths(_create_test_app())
        assert "/api/health" in paths

    def test_chat_route_registered(self):
        """/api/chat 路由应已注册。"""
        paths = self._get_route_paths(_create_test_app())
        assert "/api/chat" in paths

    def test_conversations_route_registered(self):
        """/api/conversations 路由应已注册。"""
        paths = self._get_route_paths(_create_test_app())
        assert "/api/conversations" in paths

    def test_images_route_registered(self):
        """/api/images/{book}/{page} 路由应已注册。"""
        paths = self._get_route_paths(_create_test_app())
        assert "/api/images/{book}/{page:int}" in paths

    def test_retrieve_route_registered(self):
        """/api/retrieve 路由应已注册。"""
        paths = self._get_route_paths(_create_test_app())
        assert "/api/retrieve" in paths


# ===========================================================================
# 4. 全局异常处理
# ===========================================================================

class TestExceptionHandlers:
    """测试全局异常处理器。"""

    def test_http_exception_handler(self):
        """HTTPException 应返回 JSON 格式错误响应。"""
        from fastapi import HTTPException
        client = TestClient(_create_test_app(), raise_server_exceptions=False)
        # 触发 404
        response = client.get("/api/nonexistent")
        assert response.status_code == 404
        data = response.json()
        assert "detail" in data

    def test_validation_error_handler(self):
        """RequestValidationError 应返回 422 JSON 格式错误响应，包含 detail 字段。"""
        from pydantic import BaseModel

        app = _create_test_app()

        # 创建一个需要验证的请求体模型和路由来触发 RequestValidationError
        class StrictModel(BaseModel):
            value: int

        @app.post("/api/test-validation")
        async def test_validation_endpoint(body: StrictModel):
            return body

        client = TestClient(app, raise_server_exceptions=False)
        # 发送无效的 body（字符串而非整数）触发 RequestValidationError
        response = client.post("/api/test-validation", json={"value": "not_an_int"})
        assert response.status_code == 422
        data = response.json()
        assert "detail" in data
        assert isinstance(data["detail"], list)
        assert len(data["detail"]) > 0

    def test_generic_exception_handler(self):
        """通用异常应返回 500 JSON 格式错误响应。"""
        from fastapi import FastAPI
        from fastapi.testclient import TestClient as TC

        app = _create_test_app()

        # 添加一个会抛出异常的测试路由
        @app.get("/api/test-error")
        def raise_error():
            raise RuntimeError("test internal error")

        client = TC(app, raise_server_exceptions=False)
        response = client.get("/api/test-error")
        assert response.status_code == 500
        data = response.json()
        assert "detail" in data


# ===========================================================================
# 5. Health endpoint 契约
# ===========================================================================

class TestHealthEndpoint:
    """测试 /api/health 端点的响应契约。"""

    def test_health_returns_healthy(self):
        """GET /api/health 应返回 CONTRACT-003 契约格式。"""
        with mock.patch("app.api.routes.health.check_chroma", return_value=(True, 100)), \
             mock.patch("app.api.routes.health.check_llm", return_value=True):
            client = TestClient(_create_test_app())
            response = client.get("/api/health")
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "healthy"
            assert data["chroma_connected"] is True
            assert data["llm_available"] is True
            assert data["chunk_count"] == 100


# ===========================================================================
# 6. Lifespan 管理
# ===========================================================================

class TestLifespan:
    """测试 lifespan 管理：启动时通过 registry 初始化 RAG 组件。"""

    def test_lifespan_initializes_embedder(self):
        """lifespan 启动时应初始化 rag_embedder 实例并存入 app.state。"""
        with mock.patch("app.rag.registry.build_embedder") as mock_build_emb, \
             mock.patch("app.rag.registry.build_reranker") as mock_build_reranker, \
             mock.patch("app.rag.registry.build_hybrid_retriever_bundle") as mock_build_retriever_bundle, \
             mock.patch("app.rag.registry.build_chroma_store") as mock_build_chroma:
            mock_build_emb.return_value = mock.MagicMock()
            mock_build_reranker.return_value = mock.MagicMock()
            mock_build_retriever_bundle.return_value = (mock.MagicMock(), mock.MagicMock())

            import importlib
            import app.main as main_mod
            importlib.reload(main_mod)
            app = main_mod.create_app()

            with TestClient(app):
                assert app.state.rag_embedder is not None
                mock_build_emb.assert_called_once()

    def test_lifespan_initializes_retriever(self):
        """lifespan 启动时应初始化 rag_retriever 实例并存入 app.state。"""
        with mock.patch("app.rag.registry.build_embedder") as mock_build_emb, \
             mock.patch("app.rag.registry.build_reranker") as mock_build_reranker, \
             mock.patch("app.rag.registry.build_hybrid_retriever_bundle") as mock_build_retriever_bundle, \
             mock.patch("app.rag.registry.build_chroma_store") as mock_build_chroma:
            mock_build_emb.return_value = mock.MagicMock()
            mock_build_reranker.return_value = mock.MagicMock()
            mock_build_retriever_bundle.return_value = (mock.MagicMock(), mock.MagicMock())

            import importlib
            import app.main as main_mod
            importlib.reload(main_mod)
            app = main_mod.create_app()

            with TestClient(app):
                assert app.state.rag_retriever is not None
                mock_build_retriever_bundle.assert_called_once()

    def test_lifespan_initializes_rag_vector_store(self):
        """lifespan 启动时应初始化检索链路同源的 rag_vector_store。"""
        with mock.patch("app.rag.registry.build_embedder") as mock_build_emb, \
             mock.patch("app.rag.registry.build_reranker") as mock_build_reranker, \
             mock.patch("app.rag.registry.build_hybrid_retriever_bundle") as mock_build_retriever_bundle, \
             mock.patch("app.rag.registry.build_chroma_store") as mock_build_chroma:
            mock_build_emb.return_value = mock.MagicMock()
            mock_build_reranker.return_value = mock.MagicMock()
            mock_build_retriever_bundle.return_value = (mock.MagicMock(), mock.MagicMock())
            mock_build_chroma.return_value = mock.MagicMock()

            import importlib
            import app.main as main_mod
            importlib.reload(main_mod)
            app = main_mod.create_app()

            with TestClient(app):
                assert app.state.rag_vector_store is not None

    def test_lifespan_initializes_reranker(self):
        """lifespan 启动时应初始化 rag_reranker 实例并存入 app.state。"""
        with mock.patch("app.rag.registry.build_embedder") as mock_build_emb, \
             mock.patch("app.rag.registry.build_reranker") as mock_build_reranker, \
             mock.patch("app.rag.registry.build_hybrid_retriever_bundle") as mock_build_retriever_bundle, \
             mock.patch("app.rag.registry.build_chroma_store") as mock_build_chroma:
            mock_build_emb.return_value = mock.MagicMock()
            mock_build_reranker.return_value = mock.MagicMock()
            mock_build_retriever_bundle.return_value = (mock.MagicMock(), mock.MagicMock())
            mock_build_chroma.return_value = mock.MagicMock()

            import importlib
            import app.main as main_mod
            importlib.reload(main_mod)
            app = main_mod.create_app()

            with TestClient(app):
                assert app.state.rag_reranker is not None
                mock_build_reranker.assert_called_once()

    def test_lifespan_initializes_chroma_store(self):
        """lifespan 启动时应初始化独立的 chroma_store 实例。"""
        with mock.patch("app.rag.registry.build_embedder") as mock_build_emb, \
             mock.patch("app.rag.registry.build_reranker") as mock_build_reranker, \
             mock.patch("app.rag.registry.build_hybrid_retriever_bundle") as mock_build_retriever_bundle, \
             mock.patch("app.rag.registry.build_chroma_store") as mock_build_chroma:
            mock_build_emb.return_value = mock.MagicMock()
            mock_build_reranker.return_value = mock.MagicMock()
            mock_build_retriever_bundle.return_value = (mock.MagicMock(), mock.MagicMock())
            mock_build_chroma.return_value = mock.MagicMock()

            import importlib
            import app.main as main_mod
            importlib.reload(main_mod)
            app = main_mod.create_app()

            with TestClient(app):
                assert app.state.chroma_store is not None
                mock_build_chroma.assert_called_once()

    def test_lifespan_handles_embedder_init_failure(self):
        """embedder 初始化失败时应优雅降级，app.state.rag_embedder 为 None。"""
        with mock.patch("app.rag.registry.build_embedder") as mock_build_emb, \
             mock.patch("app.rag.registry.build_reranker") as mock_build_reranker, \
             mock.patch("app.rag.registry.build_hybrid_retriever_bundle") as mock_build_retriever_bundle, \
             mock.patch("app.rag.registry.build_chroma_store") as mock_build_chroma:
            mock_build_emb.side_effect = RuntimeError("API unavailable")
            mock_build_reranker.return_value = mock.MagicMock()
            mock_build_retriever_bundle.return_value = (mock.MagicMock(), mock.MagicMock())

            import importlib
            import app.main as main_mod
            importlib.reload(main_mod)
            app = main_mod.create_app()

            with TestClient(app):
                # embedder 初始化失败后应设为 None，不影响服务启动
                assert app.state.rag_embedder is None
                assert app.state.rag_retriever is not None

    def test_lifespan_cleanup_on_shutdown(self):
        """lifespan 关闭时应清理 app.state 中的资源。"""
        with mock.patch("app.rag.registry.build_embedder") as mock_build_emb, \
             mock.patch("app.rag.registry.build_reranker") as mock_build_reranker, \
             mock.patch("app.rag.registry.build_hybrid_retriever_bundle") as mock_build_retriever_bundle, \
             mock.patch("app.rag.registry.build_chroma_store") as mock_build_chroma:
            mock_build_emb.return_value = mock.MagicMock()
            mock_build_reranker.return_value = mock.MagicMock()
            mock_build_retriever_bundle.return_value = (mock.MagicMock(), mock.MagicMock())

            import importlib
            import app.main as main_mod
            importlib.reload(main_mod)
            app = main_mod.create_app()

            with TestClient(app):
                pass
            # 退出 context manager 后，资源应被清理
            assert app.state.rag_embedder is None
            assert app.state.rag_reranker is None
            assert app.state.rag_retriever is None
            assert app.state.rag_vector_store is None
            assert app.state.chroma_store is None


# ===========================================================================
# 7. uvicorn 启动参数
# ===========================================================================

class TestUvicornConfig:
    """测试 uvicorn 启动入口参数。"""

    def test_uvicorn_uses_settings_host_and_port(self):
        """main.py 的 uvicorn.run 应使用 settings.API_HOST 和 settings.API_PORT。"""
        # 读取 main.py 源码确认参数来源
        import app.main as main_mod
        import inspect
        source = inspect.getsource(main_mod)
        assert "settings.API_HOST" in source or "API_HOST" in source
        assert "settings.API_PORT" in source or "API_PORT" in source
