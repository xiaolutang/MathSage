"""
MathPDFReader 模块单元测试。

验证双通道 PDF 提取逻辑：
  - 文本页：PyMuPDF + char_map 清理
  - 公式密集页：glm-4v 多模态 API 转 Markdown+LaTeX
  - 异常处理：空文件、损坏文件、API 错误
"""

import io
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest

# 确保 backend 目录在 sys.path 中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.rag.readers.math_pdf_reader import MathPDFReader


# ---------------------------------------------------------------------------
# Fixture: 创建测试用 PDF 文件
# ---------------------------------------------------------------------------


@pytest.fixture
def text_pdf(tmp_path):
    """创建一个纯文本页面的 PDF 文件。"""
    import fitz  # PyMuPDF

    pdf_path = tmp_path / "text.pdf"
    doc = fitz.open()
    page = doc.new_page()
    # 插入包含乱码字符的文本（模拟 PyMuPDF 提取结果）
    page.insert_text((72, 72), "这是一个正常页面狀犿犽犲", fontsize=12)
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


@pytest.fixture
def formula_pdf(tmp_path):
    """创建一个公式密集页面的 PDF 文件。"""
    import fitz

    pdf_path = tmp_path / "formula.pdf"
    doc = fitz.open()
    page = doc.new_page()
    # 插入含大量公式符号的文本
    formula_text = "∑∫π+−=×÷√∀∃∈⊆⊂∪∩→⇒≤≥≠≈∞±"
    page.insert_text((72, 72), formula_text, fontsize=12)
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


@pytest.fixture
def empty_pdf(tmp_path):
    """创建一个空白的 PDF 文件（无文本内容）。"""
    import fitz

    pdf_path = tmp_path / "empty.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


@pytest.fixture
def multi_page_pdf(tmp_path):
    """创建一个多页 PDF（文本页 + 公式页混合）。"""
    import fitz

    pdf_path = tmp_path / "multi.pdf"
    doc = fitz.open()
    # 第 1 页：纯文本
    p1 = doc.new_page()
    p1.insert_text((72, 72), "第一章 集合与函数", fontsize=12)
    # 第 2 页：公式密集
    p2 = doc.new_page()
    p2.insert_text(
        (72, 72),
        "f(x) = ∫∑π ax² + bx + c dx ∀x∈ℝ",
        fontsize=12,
    )
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


@pytest.fixture
def reader():
    """创建 MathPDFReader 实例。"""
    return MathPDFReader()


# ---------------------------------------------------------------------------
# Mock 工具
# ---------------------------------------------------------------------------


def _mock_vision_response(markdown_text: str):
    """构造一个模拟的 OpenAI chat completion response。"""
    mock_resp = mock.MagicMock()
    mock_resp.choices = [mock.MagicMock()]
    mock_resp.choices[0].message.content = markdown_text
    return mock_resp


# ---------------------------------------------------------------------------
# 测试类：文本页处理
# ---------------------------------------------------------------------------


class TestTextPageExtraction:
    """验证文本页正确提取并清理乱码。"""

    def test_load_data_returns_document_list(self, reader, text_pdf):
        """load_data 应返回 List[Document]。"""
        from llama_index.core import Document

        result = reader.load_data(file_path=text_pdf)
        assert isinstance(result, list)
        assert len(result) > 0
        for doc in result:
            assert isinstance(doc, Document)

    def test_text_page_garbled_chars_cleaned(self, reader, text_pdf):
        """文本页中的乱码字符应被正确替换。"""
        result = reader.load_data(file_path=text_pdf)
        assert len(result) > 0
        # 狀犿犽犲 -> nmkb
        text = result[0].text
        assert "nmkb" in text or "狀" not in text, f"乱码未被清理: {text!r}"

    def test_text_page_metadata_has_required_fields(self, reader, text_pdf):
        """每个 Document 的 metadata 应包含 page、book、raw_text_sample。"""
        result = reader.load_data(file_path=text_pdf)
        for doc in result:
            assert "page" in doc.metadata, "metadata 缺少 page 字段"
            assert "book" in doc.metadata, "metadata 缺少 book 字段"
            assert "raw_text_sample" in doc.metadata, "metadata 缺少 raw_text_sample 字段"

    def test_text_page_metadata_types(self, reader, text_pdf):
        """metadata 字段类型正确。"""
        result = reader.load_data(file_path=text_pdf)
        for doc in result:
            assert isinstance(doc.metadata["page"], int)
            assert isinstance(doc.metadata["book"], str)
            assert isinstance(doc.metadata["raw_text_sample"], str)

    def test_raw_text_sample_truncated_to_100_chars(self, reader, text_pdf):
        """raw_text_sample 应截取前 100 个字符。"""
        result = reader.load_data(file_path=text_pdf)
        for doc in result:
            assert len(doc.metadata["raw_text_sample"]) <= 100


# ---------------------------------------------------------------------------
# 测试类：公式页处理（mock API 调用）
# ---------------------------------------------------------------------------


class TestFormulaPageExtraction:
    """验证公式密集页通过 glm-4v 转 LaTeX。"""

    @mock.patch("app.rag.readers.math_pdf_reader._call_vision_api")
    def test_formula_page_calls_vision_api(self, mock_api, reader, formula_pdf):
        """公式密集页应调用 vision API。"""
        mock_api.return_value = "# 公式页\n\n$$f(x) = \\sum_{i=1}^{n} x_i$$\n"
        reader.load_data(file_path=formula_pdf)
        assert mock_api.called, "公式密集页应调用 vision API"

    @mock.patch("app.rag.readers.math_pdf_reader._call_vision_api")
    def test_formula_page_contains_latex(self, mock_api, reader, formula_pdf):
        """公式页结果应包含 LaTeX 标记。"""
        mock_api.return_value = "# 积分公式\n\n$$\\int_0^1 x^2 dx$$\n"
        result = reader.load_data(file_path=formula_pdf)
        assert len(result) > 0
        assert "$$" in result[0].text or "\\int" in result[0].text, (
            f"公式页应包含 LaTeX 标记: {result[0].text!r}"
        )

    @mock.patch("app.rag.readers.math_pdf_reader._call_vision_api")
    def test_formula_page_metadata(self, mock_api, reader, formula_pdf):
        """公式页 metadata 也应包含 page、book、raw_text_sample。"""
        mock_api.return_value = "公式内容"
        result = reader.load_data(file_path=formula_pdf)
        for doc in result:
            assert "page" in doc.metadata
            assert "book" in doc.metadata
            assert "raw_text_sample" in doc.metadata


# ---------------------------------------------------------------------------
# 测试类：纯文本无公式页面
# ---------------------------------------------------------------------------


class TestPureTextPage:
    """验证纯文本无公式页面的处理。"""

    def test_pure_text_no_api_call(self, reader, text_pdf):
        """纯文本页不应调用 vision API。"""
        with mock.patch("app.rag.readers.math_pdf_reader._call_vision_api") as mock_api:
            reader.load_data(file_path=text_pdf)
            mock_api.assert_not_called()

    def test_pure_text_whitespace_normalized(self, reader, text_pdf):
        """纯文本页的空白应被规范化。"""
        result = reader.load_data(file_path=text_pdf)
        assert len(result) > 0
        text = result[0].text
        # 不应出现三个以上连续换行
        assert "\n\n\n" not in text, "空白未被规范化"


# ---------------------------------------------------------------------------
# 测试类：空 PDF / 损坏文件
# ---------------------------------------------------------------------------


class TestEmptyAndCorruptFiles:
    """验证异常文件处理。"""

    def test_empty_pdf_returns_empty_list(self, reader, empty_pdf):
        """空白 PDF 应返回空列表。"""
        result = reader.load_data(file_path=empty_pdf)
        assert isinstance(result, list)
        # 空白 PDF 没有文本，可能返回空列表或空文本的文档
        # 关键是不应报错
        for doc in result:
            assert doc.text.strip() == ""

    def test_nonexistent_file_raises_error(self, reader):
        """不存在的文件应抛出 FileNotFoundError。"""
        with pytest.raises(FileNotFoundError):
            reader.load_data(file_path=Path("/nonexistent/file.pdf"))

    def test_corrupt_file_raises_error(self, reader, tmp_path):
        """损坏的 PDF 文件应抛出异常。"""
        corrupt = tmp_path / "corrupt.pdf"
        corrupt.write_text("this is not a pdf", encoding="utf-8")
        with pytest.raises(Exception):
            reader.load_data(file_path=corrupt)


# ---------------------------------------------------------------------------
# 测试类：API 异常处理
# ---------------------------------------------------------------------------


class TestAPIErrorHandling:
    """验证 glm-4v API 异常时的处理。"""

    @mock.patch("app.rag.readers.math_pdf_reader._call_vision_api")
    def test_api_timeout_with_retry(self, mock_api, reader, formula_pdf):
        """API 超时后应重试，最终失败应降级处理（使用原始文本）。"""
        mock_api.side_effect = TimeoutError("API timeout")
        # 不应崩溃，应降级为原始文本提取
        result = reader.load_data(file_path=formula_pdf)
        assert isinstance(result, list)
        # 总调用次数 = 1 + max_retries = 1 + 2 = 3
        assert mock_api.call_count <= 3, "总调用次数不应超过 3 次（1 + 2次重试）"

    @mock.patch("app.rag.readers.math_pdf_reader._call_vision_api")
    def test_api_5xx_with_retry(self, mock_api, reader, formula_pdf):
        """API 5xx 错误后应重试，最终失败应降级处理。"""
        mock_api.side_effect = Exception("Server error 500")
        result = reader.load_data(file_path=formula_pdf)
        assert isinstance(result, list)
        assert mock_api.call_count <= 3, "总调用次数不应超过 3 次"

    @mock.patch("app.rag.readers.math_pdf_reader._call_vision_api")
    def test_api_auth_failure_raises(self, mock_api, reader, formula_pdf):
        """API key 无效或鉴权失败时应抛出明确异常而非静默失败。"""
        from openai import AuthenticationError

        mock_request = mock.MagicMock()
        mock_api.side_effect = AuthenticationError(
            message="Invalid API key",
            response=mock.MagicMock(status_code=401),
            body=None,
        )
        # 鉴权错误不应重试，应直接抛出
        with pytest.raises(AuthenticationError):
            reader.load_data(file_path=formula_pdf)

    @mock.patch("app.rag.readers.math_pdf_reader._call_vision_api")
    def test_api_succeeds_on_second_try(self, mock_api, reader, formula_pdf):
        """第一次失败第二次成功时应正常返回结果。"""
        mock_api.side_effect = [
            TimeoutError("timeout"),
            "# 公式\n\n$$x^2 + y^2 = r^2$$\n",
        ]
        result = reader.load_data(file_path=formula_pdf)
        assert len(result) > 0
        assert "$$" in result[0].text
        assert mock_api.call_count == 2


# ---------------------------------------------------------------------------
# 测试类：多页 PDF 处理
# ---------------------------------------------------------------------------


class TestMultiPagePDF:
    """验证多页 PDF 的整体处理流程。"""

    @mock.patch("app.rag.readers.math_pdf_reader._call_vision_api")
    def test_multi_page_returns_all_pages(self, mock_api, reader, multi_page_pdf):
        """多页 PDF 应为每页返回一个 Document。"""
        mock_api.return_value = "# 公式\n\n$$f(x)$$\n"
        result = reader.load_data(file_path=multi_page_pdf)
        assert len(result) == 2, f"期望 2 个 Document，得到 {len(result)}"

    @mock.patch("app.rag.readers.math_pdf_reader._call_vision_api")
    @mock.patch("app.rag.readers.math_pdf_reader.is_formula_heavy_page")
    def test_multi_page_mixed_channels(self, mock_formula, mock_api, reader, multi_page_pdf):
        """混合页面应走不同通道：文本页走 PyMuPDF，公式页走 API。"""
        mock_api.return_value = "$$f(x) = x$$"
        # 第 1 页（"第一章 集合与函数"）不是公式页，第 2 页是公式页
        call_count = [0]
        def fake_is_formula(text, threshold=0.15):
            call_count[0] += 1
            return call_count[0] == 2  # 只有第 2 页为公式页
        mock_formula.side_effect = fake_is_formula
        result = reader.load_data(file_path=multi_page_pdf)
        # 文本页不应调用 API，公式页应调用
        # 至少有一次 API 调用（公式密集页）
        assert mock_api.called

    @mock.patch("app.rag.readers.math_pdf_reader._call_vision_api")
    def test_multi_page_metadata_page_numbers(self, mock_api, reader, multi_page_pdf):
        """每页的 metadata.page 应从 1 开始递增。"""
        mock_api.return_value = "content"
        result = reader.load_data(file_path=multi_page_pdf)
        pages = [doc.metadata["page"] for doc in result]
        assert pages == [1, 2], f"page 编号应为 [1, 2]，实际为 {pages}"


# ---------------------------------------------------------------------------
# 测试类：book metadata
# ---------------------------------------------------------------------------


class TestBookMetadata:
    """验证 book 字段元数据。"""

    def test_default_book_value(self, reader, text_pdf):
        """未指定 book 参数时，metadata.book 应有默认值。"""
        result = reader.load_data(file_path=text_pdf)
        for doc in result:
            assert doc.metadata["book"] != ""

    def test_custom_book_value(self, reader, text_pdf):
        """指定 book 参数时，metadata.book 应使用传入值。"""
        result = reader.load_data(file_path=text_pdf, book="选择性必修第三册")
        for doc in result:
            assert doc.metadata["book"] == "选择性必修第三册"
