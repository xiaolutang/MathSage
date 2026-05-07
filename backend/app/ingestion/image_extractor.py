"""
PDF 页面图片提取模块。

使用 PyMuPDF (fitz) 将 PDF 每页渲染为 PNG 图片，
保存到 DATA_IMAGES_DIR/{book_name}/page_{N}.png。

主要功能：
  - extract_page_images(): 提取 PDF 页面为 PNG 图片
  - 支持指定页码范围（start_page, end_page）
  - 幂等：已存在且有效的图片自动跳过，损坏的重新渲染
  - 可自定义 DPI（默认 150）
  - clean_book_images(): 清理指定书籍的旧图片
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import fitz  # PyMuPDF

from app.config import settings

logger = logging.getLogger(__name__)

# 默认 DPI，用于页面渲染分辨率
DEFAULT_DPI = 150

# PNG 文件头魔数
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _is_valid_png(path: Path) -> bool:
    """
    检查文件是否为有效的 PNG 图片。

    通过读取文件头魔数验证 PNG 格式，而非仅检查文件大小。

    Args:
        path: 文件路径。

    Returns:
        True 如果文件以 PNG 魔数开头，False 否则。
    """
    if not path.exists() or path.stat().st_size < 8:
        return False
    try:
        with open(path, "rb") as f:
            header = f.read(8)
        return header == _PNG_MAGIC
    except OSError:
        return False


def clean_book_images(
    book_name: str,
    output_dir: Optional[str] = None,
) -> None:
    """
    清理指定书籍的所有旧图片文件。

    在重新入库时，先删除旧的图片目录，确保图片数量与当前 PDF 页数一致。

    Args:
        book_name: 书名。
        output_dir: 输出根目录。默认使用 settings.DATA_IMAGES_DIR。
    """
    if output_dir is None:
        output_dir = settings.DATA_IMAGES_DIR

    book_dir = Path(output_dir) / book_name
    if book_dir.exists():
        shutil.rmtree(book_dir)
        logger.info("已清理旧图片: %s", book_dir)


def extract_page_images(
    pdf_path: str,
    book_name: str,
    output_dir: Optional[str] = None,
    start_page: Optional[int] = None,
    end_page: Optional[int] = None,
    dpi: int = DEFAULT_DPI,
) -> List[str]:
    """
    从 PDF 中提取页面图片，保存为 PNG 文件。

    将 PDF 的每一页渲染为 PNG 图片，保存到
    {output_dir}/{book_name}/page_{N}.png。

    已存在且为有效 PNG 的图片会跳过（幂等），损坏或不为 PNG
    的文件会被重新渲染覆盖。

    Args:
        pdf_path: PDF 文件的绝对路径。
        book_name: 书名，用于创建子目录和图片命名。
        output_dir: 输出根目录。默认使用 settings.DATA_IMAGES_DIR。
        start_page: 起始页码（1-indexed，包含）。默认为第 1 页。
        end_page: 结束页码（1-indexed，包含）。默认为最后一页。
        dpi: 渲染分辨率，默认 150。

    Returns:
        所有提取图片的绝对路径列表（包括已存在和新创建的），
        按页码升序排列。

    Raises:
        FileNotFoundError: PDF 文件不存在时。
        ValueError: 参数类型或范围不合法时。
    """
    # 参数验证
    pdf_path_obj = Path(pdf_path)
    if not pdf_path_obj.exists():
        raise FileNotFoundError(f"PDF 文件不存在: {pdf_path}")

    if not isinstance(book_name, str) or not book_name.strip():
        raise ValueError("book_name 必须是非空字符串")

    if dpi <= 0:
        raise ValueError(f"dpi 必须为正整数，收到 {dpi}")

    # 确定输出目录
    if output_dir is None:
        output_dir = settings.DATA_IMAGES_DIR

    book_dir = Path(output_dir) / book_name
    book_dir.mkdir(parents=True, exist_ok=True)

    # 打开 PDF
    doc = fitz.open(str(pdf_path_obj))
    try:
        total_pages = len(doc)

        if total_pages == 0:
            logger.info("PDF 无页面: %s", pdf_path)
            return []

        # 计算实际页码范围（1-indexed）
        actual_start = max(1, start_page or 1)
        actual_end = min(total_pages, end_page or total_pages)

        if actual_start > actual_end:
            logger.info(
                "无效页码范围: start=%d, end=%d, total=%d",
                actual_start, actual_end, total_pages,
            )
            return []

        # 计算缩放矩阵（DPI -> zoom factor）
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)

        result_paths: List[str] = []

        for page_num in range(actual_start, actual_end + 1):
            output_path = book_dir / f"page_{page_num}.png"
            result_paths.append(str(output_path.resolve()))

            # 幂等：已存在且为有效 PNG 的图片跳过
            if _is_valid_png(output_path):
                logger.debug("跳过已存在: %s", output_path)
                continue

            # 渲染页面为图片（page_num 是 1-indexed，fitz 用 0-indexed）
            page = doc[page_num - 1]
            pix = page.get_pixmap(matrix=mat)
            pix.save(str(output_path))
            logger.debug("已提取: %s", output_path)

        logger.info(
            "提取完成: %s, 页码 %d-%d, 共 %d 页",
            book_name, actual_start, actual_end, len(result_paths),
        )

        return result_paths

    finally:
        doc.close()


def build_image_path_map(
    book_name: str,
    output_dir: Optional[str] = None,
) -> Dict[int, str]:
    """
    构建页码 -> 图片路径的映射表。

    遍历输出目录中已有的图片文件，返回 {page_number: absolute_path} 映射。
    仅包含有效的 PNG 文件。

    Args:
        book_name: 书名。
        output_dir: 输出根目录。默认使用 settings.DATA_IMAGES_DIR。

    Returns:
        页码到图片绝对路径的映射字典。
    """
    if output_dir is None:
        output_dir = settings.DATA_IMAGES_DIR

    book_dir = Path(output_dir) / book_name
    if not book_dir.exists():
        return {}

    image_map: Dict[int, str] = {}
    for png_file in sorted(book_dir.glob("page_*.png")):
        # 仅包含有效的 PNG 文件
        if not _is_valid_png(png_file):
            logger.warning("跳过无效图片: %s", png_file.name)
            continue
        # 从 page_N.png 中提取页码 N
        name = png_file.stem  # "page_N"
        try:
            page_num = int(name.split("_")[1])
            image_map[page_num] = str(png_file.resolve())
        except (IndexError, ValueError):
            logger.warning("无法解析页码: %s", png_file.name)
            continue

    return image_map
