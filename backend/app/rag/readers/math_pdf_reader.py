"""
自定义 MathPDFReader 模块。

继承 LlamaIndex BaseReader，实现双通道 PDF 提取：
  - 文本页：PyMuPDF 提取 + char_map 清理 + 空白规范化
  - 公式密集页：通过 glm-4v 多模态 API 转 Markdown+LaTeX

使用方式：
    reader = MathPDFReader()
    documents = reader.load_data(file_path=Path("book.pdf"), book="选择性必修第三册")
"""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import fitz  # PyMuPDF
from llama_index.core import Document
from llama_index.core.readers.base import BaseReader
from openai import AuthenticationError, OpenAI

from app.config import settings
from app.rag.parsers.formula_detect import is_formula_heavy_page
from app.rag.parsers.text_cleaner import apply_char_map, normalize_whitespace

logger = logging.getLogger(__name__)

# API 重试上限（不含首次调用）
_MAX_RETRIES = 2

# vision API 请求超时（秒）
_API_TIMEOUT = 60

# 公式页转 Markdown+LaTeX 的系统提示
_VISION_SYSTEM_PROMPT = (
    "你是一个专业的数学教材 OCR 助手。"
    "请将图片中的数学内容转换为 Markdown 格式，"
    "其中所有数学公式使用 LaTeX 语法，"
    "行内公式用 $...$ 包裹，独立公式用 $$...$$ 包裹。"
    "保留原文的章节结构和文字内容。"
)


def _call_vision_api(
    image_bytes: bytes,
    page_index: int,
    client: OpenAI | None = None,
) -> str:
    """
    调用 glm-4v 多模态 API，将 PDF 页面图片转为 Markdown+LaTeX。

    Args:
        image_bytes: PDF 页面的 PNG 图片字节流。
        page_index: 页面索引（从 0 开始），用于日志。
        client: 可选的 OpenAI 客户端实例（便于测试注入）。

    Returns:
        API 返回的 Markdown+LaTeX 文本。

    Raises:
        AuthenticationError: API key 无效或鉴权失败时直接抛出。
        TimeoutError: API 超时时抛出。
        Exception: 其他 API 错误。
    """
    if client is None:
        client = OpenAI(
            api_key=settings.NEWAPI_API_KEY,
            base_url=settings.NEWAPI_BASE_URL,
            timeout=_API_TIMEOUT,
        )

    b64_image = base64.b64encode(image_bytes).decode("utf-8")
    response = client.chat.completions.create(
        model=settings.LLM_VISION_MODEL,
        messages=[
            {"role": "system", "content": _VISION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{b64_image}",
                        },
                    },
                    {
                        "type": "text",
                        "text": "请将此页面内容转为 Markdown+LaTeX 格式。",
                    },
                ],
            },
        ],
        max_tokens=settings.LLM_MAX_TOKENS,
    )
    return response.choices[0].message.content


def _call_vision_with_retry(
    image_bytes: bytes,
    page_index: int,
    client: OpenAI | None = None,
    max_retries: int = _MAX_RETRIES,
) -> str | None:
    """
    带重试机制的 vision API 调用。

    - AuthenticationError 不重试，直接抛出。
    - 其他异常最多重试 max_retries 次。
    - 全部失败返回 None（降级处理）。

    Args:
        image_bytes: PDF 页面的 PNG 图片字节流。
        page_index: 页面索引（从 0 开始）。
        client: 可选的 OpenAI 客户端实例。
        max_retries: 最大重试次数（不含首次调用）。

    Returns:
        API 返回的文本，或 None（全部失败时）。
    """
    last_error: Exception | None = None

    for attempt in range(1 + max_retries):
        try:
            return _call_vision_api(image_bytes, page_index, client)
        except AuthenticationError:
            # 鉴权失败不重试，直接抛出
            logger.error(
                "Vision API 鉴权失败 (page %d)，不重试", page_index + 1
            )
            raise
        except (TimeoutError, Exception) as exc:
            last_error = exc
            logger.warning(
                "Vision API 调用失败 (page %d, attempt %d/%d): %s",
                page_index + 1,
                attempt + 1,
                1 + max_retries,
                exc,
            )

    logger.error(
        "Vision API 全部重试失败 (page %d)，降级为原始文本",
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
      - 公式密集页：通过 glm-4v 多模态 API 转 Markdown+LaTeX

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

        doc = fitz.open(str(path))
        try:
            for page_index in range(len(doc)):
                page = doc[page_index]
                raw_text = _extract_page_text(page)

                # 判定页面类型
                if raw_text.strip() and is_formula_heavy_page(raw_text):
                    # 公式密集页 → vision API 通道
                    text = self._process_formula_page(page, page_index, raw_text)
                else:
                    # 文本页 → PyMuPDF + 清理通道
                    text = self._process_text_page(raw_text)

                metadata = {
                    "page": page_index + 1,
                    "book": book,
                    "raw_text_sample": raw_text[:100],
                }

                yield Document(text=text, metadata=metadata)
        finally:
            doc.close()

    def _process_text_page(self, raw_text: str) -> str:
        """处理文本页：清理乱码 + 规范化空白。"""
        cleaned = apply_char_map(raw_text)
        return normalize_whitespace(cleaned)

    def _process_formula_page(
        self, page: fitz.Page, page_index: int, raw_text: str
    ) -> str:
        """处理公式密集页：渲染图片 → vision API → 降级兜底。"""
        try:
            image_bytes = _render_page_image(page)
            result = _call_vision_with_retry(image_bytes, page_index)
            if result is not None:
                return result.strip()
        except AuthenticationError:
            raise
        except Exception as exc:
            logger.warning(
                "公式页处理异常 (page %d)，降级为文本: %s",
                page_index + 1,
                exc,
            )

        # 降级：使用原始文本经 char_map 清理
        logger.info("降级使用清理后的原始文本 (page %d)", page_index + 1)
        return self._process_text_page(raw_text)
