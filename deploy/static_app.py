"""单容器入口：FastAPI + 静态文件服务

同时服务 API 和前端 SPA，替代独立的 nginx 容器。

路由优先级：
1. FastAPI 显式路由（/api/* 端点）匹配 API 请求
2. /rag/assets/* 和 /assets/* 由 StaticFiles 处理（JS/CSS/图片等）
3. catch-all 路由兜底返回 index.html

Traefik 生产环境会 strip /rag 前缀后转发到容器，
但容器直连（调试/测试）时浏览器会带 /rag/ 前缀请求资源。
"""
import os

from fastapi.responses import FileResponse
from starlette.staticfiles import StaticFiles

from app.main import app

static_dir = os.environ.get("STATIC_DIR", "/app/static/frontend")

if os.path.isdir(static_dir):
    # 挂载 /assets 为严格静态文件服务
    assets_dir = os.path.join(static_dir, "assets")
    if os.path.isdir(assets_dir):
        app.mount("/rag/assets", StaticFiles(directory=assets_dir), name="rag-assets")
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    # SPA 兜底路由：未匹配 API 的请求返回 index.html
    @app.get("/{full_path:path}")
    async def spa_fallback(full_path: str):
        # Strip /rag prefix if present (for direct container access)
        if full_path.startswith("rag/"):
            full_path = full_path[4:]
        file_path = os.path.join(static_dir, full_path)
        if full_path and os.path.isfile(file_path):
            return FileResponse(file_path)
        return FileResponse(os.path.join(static_dir, "index.html"))
