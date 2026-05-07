"""
Images 路由。

提供 GET /api/images/{book}/{page} 端点，返回 PDF 页面图片文件。

CONTRACT: GET /api/images/{book}/{page}
Response: PNG image file (Content-Type: image/png)
404 if book or page not found

资源所有权：
  图片文件由 B031（image_extractor）生成，存放在 settings.DATA_IMAGES_DIR 下。
  本端点只负责静态文件服务，不创建或修改图片文件。

设计决策：
  - 使用同步 handler（def），文件读取操作简单且快速
  - 路径拼接使用 pathlib.Path 确保跨平台兼容
  - 不存在的文件返回 404，不做目录列表暴露
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.config import settings

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/images/{book}/{page:int}")
def get_page_image(book: str, page: int):
    """
    返回指定书籍指定页码的 PNG 图片。

    Args:
        book: 书名（URL 自动解码）。
        page: 页码（正整数）。

    Returns:
        FileResponse: PNG 图片文件。

    Raises:
        HTTPException 404: 书籍目录不存在或页码图片不存在。
    """
    images_dir = Path(settings.DATA_IMAGES_DIR)

    # 页码必须为正整数（page >= 1）
    if page < 1:
        raise HTTPException(status_code=404, detail="Image not found")

    # 构建图片文件路径: {images_dir}/{book}/page_{page}.png
    book_dir = images_dir / book
    image_path = book_dir / f"page_{page}.png"

    # 安全检查：确保路径在 images_dir 下（防止路径遍历）
    try:
        image_path.resolve().relative_to(images_dir.resolve())
    except ValueError:
        logger.warning("Path traversal attempt detected: book=%s, page=%s", book, page)
        raise HTTPException(status_code=404, detail="Image not found")

    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="Image not found")

    return FileResponse(
        path=str(image_path),
        media_type="image/png",
    )
