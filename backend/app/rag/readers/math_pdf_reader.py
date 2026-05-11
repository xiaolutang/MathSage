"""
自定义 MathPDFReader 模块。

继承 LlamaIndex BaseReader，实现双通道 PDF 提取：
  - 文本页：PyMuPDF 提取 + char_map 清理 + 空白规范化
  - 公式密集页 / 扫描页：通过 qwen3.5-omni-plus 多模态 API OCR 转 Markdown+LaTeX

使用方式：
    reader = MathPDFReader()
    documents = reader.load_data(file_path=Path("book.pdf"), book="选择性必修第三册")
"""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any, Iterable, Optional

import fitz  # PyMuPDF
from dashscope import MultiModalConversation
from llama_index.core import Document
from llama_index.core.readers.base import BaseReader

from app.config import settings
from app.rag.parsers.formula_detect import is_formula_heavy_page
from app.rag.parsers.text_cleaner import apply_char_map, normalize_whitespace

logger = logging.getLogger(__name__)

# API 重试上限（不含首次调用）
_MAX_RETRIES = 2

# vision API 请求超时（秒）
_API_TIMEOUT = 60

# OCR 转 Markdown+LaTeX 的用户提示
_OCR_USER_PROMPT = (
    "请将此数学教材页面中的所有内容完整转录为 Markdown 格式。"
    "要求：\n"
    "1. 所有数学公式使用 LaTeX 语法，行内公式用 $...$，独立公式用 $$...$$\n"
    "2. 保留原文的章节标题层级（使用 ## 标记）\n"
    "3. 保留正文段落、例题、练习题的完整内容\n"
    "4. 不要输出 HTML 标签，只输出纯 Markdown\n"
)

# 扫描页最小文本长度阈值：低于此值视为扫描页（图片页）
_SCANNED_PAGE_TEXT_THRESHOLD = 20


def _call_ocr_api(
    image_bytes: bytes,
    page_index: int,
) -> str:
    """
    调用 qwen3.5-omni-plus 多模态 API，将 PDF 页面图片 OCR 为 Markdown+LaTeX。

    Args:
        image_bytes: PDF 页面的 PNG 图片字节流。
        page_index: 页面索引（从 0 开始），用于日志。

    Returns:
        API 返回的 Markdown+LaTeX 文本。

    Raises:
        ValueError: API 返回业务错误。
        Exception: 其他 API 错误。
    """
    b64_image = base64.b64encode(image_bytes).decode("utf-8")

    messages = [
        {
            "role": "user",
            "content": [
                {"image": f"data:image/png;base64,{b64_image}"},
                {"text": _OCR_USER_PROMPT},
            ],
        }
    ]

    response = MultiModalConversation.call(
        model=settings.OCR_MODEL,
        messages=messages,
        api_key=settings.DASHSCOPE_API_KEY,
    )

    if response.status_code != 200:
        error_msg = getattr(response, "message", "Unknown error")
        error_code = getattr(response, "code", "UNKNOWN")
        raise ValueError(
            f"OCR API error: code={error_code}, message={error_msg}"
        )

    result_text = response.output["choices"][0]["message"]["content"][0]["text"]
    # 清理可能的 markdown 代码块包裹
    if result_text.startswith("```"):
        lines = result_text.split("\n")
        # 去掉首行 ```html/markdown 和末行 ```
        start = 1
        end = len(lines)
        if lines[-1].strip() == "```":
            end = len(lines) - 1
        result_text = "\n".join(lines[start:end])

    return result_text.strip()


def _call_ocr_with_retry(
    image_bytes: bytes,
    page_index: int,
    max_retries: int = _MAX_RETRIES,
) -> str | None:
    """
    带重试机制的 OCR API 调用。

    - ValueError（业务错误）不重试，直接抛出。
    - 其他异常最多重试 max_retries 次。
    - 全部失败返回 None（降级处理）。

    Args:
        image_bytes: PDF 页面的 PNG 图片字节流。
        page_index: 页面索引（从 0 开始）。
        max_retries: 最大重试次数（不含首次调用）。

    Returns:
        API 返回的文本，或 None（全部失败时）。
    """
    last_error: Exception | None = None

    for attempt in range(1 + max_retries):
        try:
            return _call_ocr_api(image_bytes, page_index)
        except ValueError:
            raise
        except Exception as exc:
            last_error = exc
            logger.warning(
                "OCR API 调用失败 (page %d, attempt %d/%d): %s",
                page_index + 1,
                attempt + 1,
                1 + max_retries,
                exc,
            )

    logger.error(
        "OCR API 全部重试失败 (page %d)，降级为原始文本",
        page_index + 1,
    )
    return None


def _extract_page_text(page: fitz.Page) -> str:
    """从 PyMuPDF Page 对象提取原始文本。"""
    return page.get_text()


def _render_page_image(page: fitz.Page, dpi: int = 200) -> bytes:
    """将 PDF 页面渲染为 PNG 图片的字节流。"""
    pix = page.get_pixmap(dpi=dpi)
    return pix.tobytes("png")


class MathPDFReader(BaseReader):
    """
    数学教材 PDF 双通道提取 Reader。

    继承 LlamaIndex BaseReader，对每页 PDF 自动判定类型：
      - 文本页：PyMuPDF 提取 + char_map 清理 + 空白规范化
      - 公式密集页 / 扫描页：通过 qwen3.5-omni-plus OCR 转 Markdown+LaTeX

    每页生成一个 Document，metadata 包含 page、book、raw_text_sample。
    """

    def lazy_load_data(
        self,
        file_path: Path | str,
        book: str = "",
        **load_kwargs: Any,
    ) -> Iterable[Document]:
        """
        懒加载 PDF 文件的每一页。

        对于扫描页（PyMuPDF 无法提取文本的页面），优先使用
        data/parsed/{book}/page_{N}.md 缓存文件，避免重复 OCR。

        Args:
            file_path: PDF 文件路径。
            book: 书名，写入 metadata。
            **load_kwargs: 额外参数（保留兼容性）。

        Returns:
            逐页生成 Document 的迭代器。

        Raises:
            FileNotFoundError: 文件不存在时。
            Exception: PDF 文件损坏等严重错误。
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF 文件不存在: {path}")

        # 尝试从文件名推断书名
        if not book:
            book = path.stem

        # OCR 缓存目录
        parsed_dir = Path(settings.DATA_PARSED_DIR) / book

        doc = fitz.open(str(path))
        total_pages = len(doc)
        try:
            for page_index in range(total_pages):
                page = doc[page_index]
                raw_text = _extract_page_text(page)
                page_num = page_index + 1

                # 判定页面类型
                if len(raw_text.strip()) < _SCANNED_PAGE_TEXT_THRESHOLD:
                    # 扫描页：优先读取 OCR 缓存
                    text = self._load_ocr_cache(parsed_dir, page_num)
                    if text is None:
                        text = self._process_scanned_page(page, page_index)
                elif is_formula_heavy_page(raw_text):
                    # 公式密集页 → OCR 通道
                    text = self._process_formula_page(page, page_index, raw_text)
                else:
                    # 文本页 → PyMuPDF + 清理通道
                    text = self._process_text_page(raw_text)

                if page_index % 20 == 0 or page_index == total_pages - 1:
                    logger.info(
                        "PDF 处理进度 %s: %d/%d", book, page_num, total_pages
                    )

                metadata = {
                    "page": page_num,
                    "book": book,
                    "raw_text_sample": raw_text[:100],
                }

                yield Document(text=text, metadata=metadata)
        finally:
            doc.close()

    @staticmethod
    def _load_ocr_cache(parsed_dir: Path, page_num: int) -> str | None:
        """尝试从 OCR 缓存文件加载页面文本。"""
        cache_path = parsed_dir / f"page_{page_num}.md"
        if cache_path.exists() and cache_path.stat().st_size > 10:
            return cache_path.read_text(encoding="utf-8")
        return None

    def _process_text_page(self, raw_text: str) -> str:
        """处理文本页：清理乱码 + 规范化空白。"""
        cleaned = apply_char_map(raw_text)
        return normalize_whitespace(cleaned)

    def _process_scanned_page(
        self, page: fitz.Page, page_index: int
    ) -> str:
        """处理扫描页（图片页）：渲染图片 → OCR API → 降级兜底。"""
        try:
            image_bytes = _render_page_image(page)
            result = _call_ocr_with_retry(image_bytes, page_index)
            if result:
                return result
        except Exception as exc:
            logger.warning(
                "扫描页 OCR 异常 (page %d): %s", page_index + 1, exc
            )
        # 降级：返回空字符串，跳过无法识别的页
        logger.info("扫描页 OCR 失败 (page %d)，跳过", page_index + 1)
        return ""

    def _process_formula_page(
        self, page: fitz.Page, page_index: int, raw_text: str
    ) -> str:
        """处理公式密集页：渲染图片 → OCR API → 降级兜底。"""
        try:
            image_bytes = _render_page_image(page)
            result = _call_ocr_with_retry(image_bytes, page_index)
            if result:
                return result
        except Exception as exc:
            logger.warning(
                "公式页 OCR 异常 (page %d)，降级为文本: %s",
                page_index + 1,
                exc,
            )

        # 降级：使用原始文本经 char_map 清理
        logger.info("降级使用清理后的原始文本 (page %d)", page_index + 1)
        return self._process_text_page(raw_text)
