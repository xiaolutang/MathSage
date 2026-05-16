"""
FastAPI 应用入口。

搭建 FastAPI 应用骨架，包含：
  - CORS 中间件配置
  - 路由注册（/api/health, /api/chat, /api/conversations, /api/images）
  - 全局异常处理器
  - Lifespan 管理（启动时初始化 embedding 和 vector store）
  - uvicorn 启动入口
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import settings
from app.api.routes import health, chat, conversations, images, feedback, retrieve
from app.rag import registry as rag_registry
from app.langfuse import init_langfuse, shutdown_langfuse

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan 管理
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    应用 lifespan 管理。

    Startup:
      - 初始化 Embedding 实例
      - 初始化 VectorStore 实例
    Shutdown:
      - 清理资源
    """
    logger.info("Application startup: initializing resources...")

    # 初始化 Langfuse 可观测性 SDK（graceful 降级，失败不阻塞启动）
    try:
        init_langfuse()
    except Exception as exc:
        logger.warning("Langfuse initialization failed (non-blocking): %s", exc)

    # 初始化 Embedding 实例（通过 registry 工厂）
    try:
        app.state.rag_embedder = rag_registry.build_embedder()
        logger.info("Embedding instance initialized successfully")
    except Exception as exc:
        logger.error("Failed to initialize embedding: %s", exc)
        app.state.rag_embedder = None

    # 初始化 Reranker 实例
    try:
        app.state.rag_reranker = rag_registry.build_reranker()
        logger.info("Reranker instance initialized successfully")
    except Exception as exc:
        logger.error("Failed to initialize reranker: %s", exc)
        app.state.rag_reranker = None

    # 初始化共享检索器与其同源 vector store
    try:
        (
            app.state.rag_retriever,
            app.state.rag_vector_store,
        ) = rag_registry.build_hybrid_retriever_bundle()
        logger.info("HybridRetriever bundle initialized successfully")
    except Exception as exc:
        logger.error("Failed to initialize retriever: %s", exc)
        app.state.rag_retriever = None
        app.state.rag_vector_store = None

    # 初始化独立的 ChromaVectorStore（供 health check 使用）
    try:
        app.state.chroma_store = rag_registry.build_chroma_store()
        logger.info("ChromaVectorStore instance initialized successfully")
    except Exception as exc:
        logger.error("Failed to initialize chroma_store: %s", exc)
        app.state.chroma_store = None

    logger.info("Application startup complete")

    yield

    # Shutdown
    logger.info("Application shutdown: cleaning up resources...")

    # 关闭 Langfuse SDK（flush 待发送的 trace）
    try:
        shutdown_langfuse()
    except Exception as exc:
        logger.warning("Langfuse shutdown error (non-blocking): %s", exc)

    app.state.rag_embedder = None
    app.state.rag_reranker = None
    app.state.rag_retriever = None
    app.state.rag_vector_store = None
    app.state.chroma_store = None
    logger.info("Application shutdown complete")


# ---------------------------------------------------------------------------
# 创建 FastAPI app 实例
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    """
    创建并配置 FastAPI 应用实例。

    Returns:
        配置好的 FastAPI 实例。
    """
    application = FastAPI(
        title="RAG Math Tutor API",
        version="1.0.0",
        lifespan=lifespan,
    )

    # ---- CORS 中间件 ----
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ---- 注册路由 ----
    application.include_router(health.router, prefix="/api")
    application.include_router(chat.router, prefix="/api")
    application.include_router(conversations.router, prefix="/api")
    application.include_router(images.router, prefix="/api")
    application.include_router(feedback.router, prefix="/api")
    application.include_router(retrieve.router, prefix="/api")

    # ---- 视频静态文件服务 ----
    _videos_dir = Path(__file__).resolve().parent.parent / "static" / "videos"
    _videos_dir.mkdir(parents=True, exist_ok=True)
    application.mount("/api/videos", StaticFiles(directory=str(_videos_dir)), name="videos")

    # ---- 全局异常处理器 ----

    @application.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        """处理 HTTPException，返回 JSON 格式错误响应。"""
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
        )

    @application.exception_handler(RequestValidationError)
    async def request_validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """处理 FastAPI RequestValidationError，返回 422 JSON 格式错误响应。"""
        return JSONResponse(
            status_code=422,
            content={"detail": exc.errors()},
        )

    @application.exception_handler(ValidationError)
    async def validation_exception_handler(request: Request, exc: ValidationError) -> JSONResponse:
        """处理 Pydantic ValidationError，返回 422 JSON 格式错误响应。"""
        return JSONResponse(
            status_code=422,
            content={"detail": exc.errors()},
        )

    @application.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """处理通用异常，返回 500 JSON 格式错误响应。"""
        logger.error("Unhandled exception: %s", exc, exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )

    return application


# ---------------------------------------------------------------------------
# 模块级 app 实例（供 uvicorn 使用）
# ---------------------------------------------------------------------------

app = create_app()


# ---------------------------------------------------------------------------
# uvicorn 启动入口
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=True,
    )
