#!/usr/bin/env python3
"""
扫描版 PDF 批量 OCR 脚本。

使用 qwen3.5-omni-plus 对扫描版 PDF 逐页 OCR，结果缓存到 data/parsed/{book}/page_{N}.md。
支持断点续跑：已有缓存页自动跳过。

用法：
  # OCR 全部扫描书
  python scripts/ocr_scanned.py

  # 指定书名
  python scripts/ocr_scanned.py --book 必修第一册

  # 从第 N 页开始（跳过已处理的页）
  python scripts/ocr_scanned.py --book 必修第一册 --start-page 50
"""

from __future__ import annotations

import argparse
import base64
import logging
import sys
import time
from pathlib import Path

# 将 backend 目录加入 Python 路径
BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import fitz  # PyMuPDF
from dashscope import MultiModalConversation

from app.config import settings

logger = logging.getLogger(__name__)

# 扫描版 PDF 列表
SCANNED_BOOKS = [
    "必修第一册",
    "选择性必修第一册",
    "选择性必修第二册",
]

_OCR_USER_PROMPT = (
    "请将此数学教材页面中的所有内容完整转录为 Markdown 格式。"
    "要求：\n"
    "1. 所有数学公式使用 LaTeX 语法，行内公式用 $...$，独立公式用 $$...$$\n"
    "2. 保留原文的章节标题层级（使用 ## 标记）\n"
    "3. 保留正文段落、例题、练习题的完整内容\n"
    "4. 不要输出 HTML 标签，只输出纯 Markdown\n"
)

# OCR 渲染 DPI（150 足够识别，减小图片体积加速传输）
_OCR_DPI = 150

# 可切换的 OCR 模型列表（按优先级，主模型从配置读取）
_OCR_MODELS: list[str] | None = None

def _get_ocr_models() -> list[str]:
    """获取 OCR 模型列表，主模型从配置读取。"""
    global _OCR_MODELS
    if _OCR_MODELS is None:
        _OCR_MODELS = [settings.OCR_MODEL, "qwen3.5-omni-flash"]
    return _OCR_MODELS

# 重试配置
_MAX_RETRIES = 3
_RETRY_BACKOFF = 2.0


def _ocr_page(image_bytes: bytes, model: str | None = None) -> str:
    """调用多模态 API OCR 单页。"""
    use_model = model or _get_ocr_models()[0]
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    messages = [
        {
            "role": "user",
            "content": [
                {"image": f"data:image/png;base64,{b64}"},
                {"text": _OCR_USER_PROMPT},
            ],
        }
    ]

    for attempt in range(_MAX_RETRIES):
        try:
            resp = MultiModalConversation.call(
                model=use_model,
                messages=messages,
                api_key=settings.DASHSCOPE_API_KEY,
            )
            if resp.status_code != 200:
                raise ValueError(f"API error: {getattr(resp, 'code', '?')} {getattr(resp, 'message', '?')}")

            text = resp.output["choices"][0]["message"]["content"][0]["text"]
            # 清理代码块包裹
            if text.startswith("```"):
                lines = text.split("\n")
                start = 1
                end = len(lines)
                if lines[-1].strip() == "```":
                    end = len(lines) - 1
                text = "\n".join(lines[start:end])
            return text.strip()

        except ValueError as e:
            # 额度耗尽等业务错误 → 尝试切换模型
            if "Quota" in str(e) or "FreeTier" in str(e):
                raise  # 外层会处理模型切换
            raise
        except Exception as e:
            if attempt < _MAX_RETRIES - 1:
                logger.warning("OCR 失败 (attempt %d/%d): %s, %.1fs 后重试",
                               attempt + 1, _MAX_RETRIES, e, _RETRY_BACKOFF * (attempt + 1))
                time.sleep(_RETRY_BACKOFF * (attempt + 1))
            else:
                raise


def _ocr_page_with_fallback(image_bytes: bytes) -> str:
    """带模型回退的 OCR：额度耗尽时自动切换下一个模型。"""
    for model in _get_ocr_models():
        try:
            return _ocr_page(image_bytes, model=model)
        except ValueError as e:
            if "Quota" in str(e) or "FreeTier" in str(e):
                logger.warning("模型 %s 额度耗尽，切换下一个模型: %s", model, e)
                continue
            raise
    raise RuntimeError("所有 OCR 模型额度均已耗尽")


def ocr_book(pdf_path: Path, output_dir: Path, start_page: int = 1) -> None:
    """OCR 一本扫描书，逐页缓存到 output_dir/page_{N}.md。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(str(pdf_path))
    total = len(doc)
    book = pdf_path.stem

    logger.info("开始 OCR: %s (%d 页)", book, total)

    ocr_count = 0
    skip_count = 0
    start_time = time.time()

    for page_idx in range(total):
        page_num = page_idx + 1
        if page_num < start_page:
            continue

        cache_path = output_dir / f"page_{page_num}.md"

        # 断点续跑：已存在且非空的缓存跳过
        if cache_path.exists() and cache_path.stat().st_size > 10:
            skip_count += 1
            if page_num % 50 == 0:
                logger.info("[%s] page %d/%d (cached)", book, page_num, total)
            continue

        # 渲染页面为图片
        page = doc[page_idx]
        pix = page.get_pixmap(dpi=_OCR_DPI)
        img_bytes = pix.tobytes("png")

        # OCR
        try:
            text = _ocr_page_with_fallback(img_bytes)
        except Exception as e:
            logger.error("[%s] page %d OCR 失败: %s", book, page_num, e)
            # 写入空文件标记已尝试（避免反复重试失败的页）
            cache_path.write_text("", encoding="utf-8")
            continue

        # 缓存结果
        cache_path.write_text(text, encoding="utf-8")
        ocr_count += 1

        if page_num % 10 == 0 or page_num == total:
            elapsed = time.time() - start_time
            eta = (elapsed / max(ocr_count, 1)) * (total - page_num)
            logger.info(
                "[%s] 进度 %d/%d (新OCR=%d, 缓存=%d, 耗时=%.0fs, 预计剩余=%.0fs)",
                book, page_num, total, ocr_count, skip_count, elapsed, eta
            )

    doc.close()
    elapsed = time.time() - start_time
    logger.info(
        "[%s] 完成: 新OCR=%d页, 缓存跳过=%d页, 总耗时=%.0fs",
        book, ocr_count, skip_count, elapsed
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="扫描版 PDF 批量 OCR")
    parser.add_argument("--book", type=str, help="指定书名（默认处理全部扫描书）")
    parser.add_argument("--start-page", type=int, default=1, help="起始页码（默认1）")
    parser.add_argument("--verbose", action="store_true", help="详细日志")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    raw_dir = Path(settings.DATA_RAW_DIR)
    parsed_dir = Path(settings.DATA_PARSED_DIR)

    books = [args.book] if args.book else SCANNED_BOOKS

    for book_name in books:
        pdf_path = raw_dir / f"{book_name}.pdf"
        if not pdf_path.exists():
            logger.error("PDF 不存在: %s", pdf_path)
            continue

        book_parsed_dir = parsed_dir / book_name
        ocr_book(pdf_path, book_parsed_dir, start_page=args.start_page)

    return 0


if __name__ == "__main__":
    sys.exit(main())
