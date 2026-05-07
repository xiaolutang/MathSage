"""
数据入库验证测试。

测试 validate_ingestion() 函数，覆盖以下场景：
  - 正常：入库 5 本书，验证 chunk 总数和分布
  - 正常：新鲜入库后首个查询能命中相关 chunk
  - 正常：随机抽取 10 个 chunk 验证元数据完整性
  - 正常：公式密集页的 chunk 包含 LaTeX 标记
  - 边界：空 PDF 文件的处理
  - 边界：空库时查询返回无结果
  - 异常：文件不存在时报错而非崩溃

所有外部 API 调用（Embedding）必须 mock。
使用临时 Chroma 目录和 mock PDF 进行测试。
"""

import os
import shutil
import tempfile
from pathlib import Path
from typing import List
from unittest import mock

import pytest

from app.ingestion.validator import ValidationResult, validate_ingestion
from app.rag.vector_store import ChromaVectorStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_dirs():
    """创建临时目录用于测试，测试结束后清理。"""
    tmp_root = tempfile.mkdtemp()
    raw_dir = os.path.join(tmp_root, "raw")
    chroma_dir = os.path.join(tmp_root, "chroma_db")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(chroma_dir, exist_ok=True)
    yield {"raw_dir": raw_dir, "chroma_dir": chroma_dir, "tmp_root": tmp_root}
    shutil.rmtree(tmp_root, ignore_errors=True)


def _create_fake_pdf(directory: str, name: str) -> str:
    """在目录中创建一个假的 PDF 文件（空文件）。"""
    path = os.path.join(directory, name)
    Path(path).touch()
    return path


# ---------------------------------------------------------------------------
# Mock 工厂：生成 mock 的 pipeline + vector_store 组合
# ---------------------------------------------------------------------------


def _make_mock_pipeline(chunks_per_book=50, total_books=5):
    """
    创建 mock 的 IngestionPipeline，模拟已入库多本书的场景。

    Returns:
        (mock_pipeline, mock_vector_store) 元组。
        mock_vector_store 包含模拟的文档数据，可直接用于验证。
    """
    book_names = [f"book_{i}" for i in range(total_books)]
    all_documents = []

    for book_idx, book_name in enumerate(book_names):
        for chunk_idx in range(chunks_per_book):
            page = (chunk_idx // 5) + 1
            has_formula = chunk_idx % 3 == 0
            text = f"这是 {book_name} 第 {chunk_idx} 个 chunk 的内容。"
            if has_formula:
                text += " 椭圆的标准方程为 $\\frac{{x^2}}{{a^2}} + \\frac{{y^2}}{{b^2}} = 1$。"

            from app.rag.vector_store import Document

            doc = Document(
                id=f"{book_name}::section_{chunk_idx}::parent",
                text=text,
                embedding=[0.1] * 1024,
                metadata={
                    "book": book_name,
                    "chapter": f"第{book_idx + 1}章",
                    "section": f"{book_idx + 1}.{chunk_idx % 10 + 1} 小节标题",
                    "page": page,
                    "chunk_type": "parent",
                    "has_formula": has_formula,
                    "parent_id": None,
                    "child_index": -1,
                },
            )
            all_documents.append(doc)

    mock_store = mock.MagicMock(spec=ChromaVectorStore)
    mock_store._documents = all_documents

    def fake_count():
        return len(mock_store._documents)

    def fake_query(embedding, top_k=10):
        """模拟查询：返回与'椭圆的标准方程'相关的文档。"""
        results = []
        for doc in mock_store._documents:
            if "椭圆" in doc.text:
                results.append({
                    "id": doc.id,
                    "text": doc.text,
                    "metadata": doc.metadata,
                    "distance": 0.1,
                })
                if len(results) >= top_k:
                    break
        return results

    mock_store.count = fake_count
    mock_store.query = fake_query
    mock_store.upsert = mock.MagicMock()
    mock_store.delete = mock.MagicMock()

    return mock_store


# ---------------------------------------------------------------------------
# 测试：正常场景
# ---------------------------------------------------------------------------


class TestFiveBooksIngestionValidation:
    """5 本书完整入库后的端到端验证。"""

    def test_total_chunk_count_above_threshold(self, tmp_dirs):
        """正常：5 本书全部入库成功，总 chunk 数 > 1000。"""
        mock_store = _make_mock_pipeline(chunks_per_book=250, total_books=5)

        result = validate_ingestion(
            vector_store=mock_store,
            min_total_chunks=1000,
        )

        assert isinstance(result, ValidationResult)
        assert result.passed is True
        assert any("chunk 数量" in d for d in result.details)

    def test_chunk_distribution_across_books(self, tmp_dirs):
        """正常：每本书都有 chunk，分布合理。"""
        mock_store = _make_mock_pipeline(chunks_per_book=50, total_books=5)

        result = validate_ingestion(
            vector_store=mock_store,
            min_total_chunks=100,
        )

        assert result.passed is True
        # 每本书都应该有 chunk
        assert any("分布" in d or "book" in d.lower() for d in result.details)


class TestMetadataCompleteness:
    """元数据完整性验证。"""

    def test_random_sample_metadata_complete(self, tmp_dirs):
        """正常：随机抽取 10 个 chunk 验证元数据完整性。"""
        mock_store = _make_mock_pipeline(chunks_per_book=50, total_books=5)

        result = validate_ingestion(
            vector_store=mock_store,
            min_total_chunks=100,
            metadata_fields=["book", "chapter", "section", "page"],
            sample_size=10,
        )

        assert isinstance(result, ValidationResult)
        assert result.passed is True
        assert any("元数据" in d for d in result.details)

    def test_metadata_missing_field_reports_error(self, tmp_dirs):
        """异常：元数据缺失字段时报错。"""
        from app.rag.vector_store import Document

        mock_store = mock.MagicMock(spec=ChromaVectorStore)
        mock_store._documents = [
            Document(
                id="test::1::parent",
                text="测试内容",
                embedding=[0.1] * 1024,
                metadata={
                    "book": "test_book",
                    # 缺少 chapter, section, page
                },
            ),
        ]
        mock_store.count = lambda: len(mock_store._documents)

        result = validate_ingestion(
            vector_store=mock_store,
            min_total_chunks=1,
            metadata_fields=["book", "chapter", "section", "page"],
            sample_size=1,
        )

        assert result.passed is False
        assert any("元数据" in d for d in result.errors)


class TestRetrievalAvailability:
    """检索可用性验证。"""

    def test_query_hits_relevant_chunks(self, tmp_dirs):
        """正常：用测试 query 能检索到相关 chunk。"""
        mock_store = _make_mock_pipeline(chunks_per_book=50, total_books=5)

        result = validate_ingestion(
            vector_store=mock_store,
            min_total_chunks=100,
            test_queries=["椭圆的标准方程"],
        )

        assert result.passed is True
        assert any("检索" in d for d in result.details)

    def test_first_query_after_ingestion_hits(self, tmp_dirs):
        """正常：新鲜入库后首个查询能命中相关 chunk。"""
        mock_store = _make_mock_pipeline(chunks_per_book=50, total_books=5)

        result = validate_ingestion(
            vector_store=mock_store,
            min_total_chunks=100,
            test_queries=["椭圆的标准方程"],
        )

        assert result.passed is True
        # 检查详情中包含命中结果数
        assert any("命中" in d or "检索" in d for d in result.details)


class TestLatexMarkup:
    """LaTeX 标记验证。"""

    def test_formula_chunks_contain_latex(self, tmp_dirs):
        """正常：公式密集页的 chunk 包含 LaTeX 标记。"""
        mock_store = _make_mock_pipeline(chunks_per_book=50, total_books=5)

        result = validate_ingestion(
            vector_store=mock_store,
            min_total_chunks=100,
            check_latex=True,
        )

        assert result.passed is True
        assert any("LaTeX" in d or "公式" in d for d in result.details)

    def test_formula_chunks_without_latex_reports_error(self, tmp_dirs):
        """异常：标记为公式密集但不含 LaTeX 标记时报错。"""
        from app.rag.vector_store import Document

        mock_store = mock.MagicMock(spec=ChromaVectorStore)
        mock_store._documents = [
            Document(
                id="test::1::parent",
                text="这是一个普通文本，没有任何公式标记。",
                embedding=[0.1] * 1024,
                metadata={
                    "book": "test_book",
                    "chapter": "第1章",
                    "section": "1.1 小节",
                    "page": 1,
                    "chunk_type": "parent",
                    "has_formula": True,
                },
            ),
        ]
        mock_store.count = lambda: len(mock_store._documents)
        mock_store.query = lambda embedding, top_k=10: []

        result = validate_ingestion(
            vector_store=mock_store,
            min_total_chunks=1,
            metadata_fields=["book", "chapter", "section", "page"],
            sample_size=1,
            check_latex=True,
        )

        assert result.passed is False
        assert any("LaTeX" in d for d in result.errors)


# ---------------------------------------------------------------------------
# 测试：边界场景
# ---------------------------------------------------------------------------


class TestEmptyPdfHandling:
    """空 PDF 文件的处理。"""

    def test_empty_pdf_produces_no_chunks(self, tmp_dirs):
        """边界：空 PDF 文件处理后不产生 chunk（不崩溃）。"""
        from app.rag.vector_store import Document

        mock_store = mock.MagicMock(spec=ChromaVectorStore)
        mock_store._documents = []  # 空：模拟空 PDF 入库后无 chunk
        mock_store.count = lambda: 0
        mock_store.query = lambda embedding, top_k=10: []

        result = validate_ingestion(
            vector_store=mock_store,
            min_total_chunks=1,
        )

        assert result.passed is False
        assert any("chunk 数量" in d for d in result.errors)


class TestEmptyStoreQuery:
    """空库时查询。"""

    def test_empty_store_query_returns_no_results(self, tmp_dirs):
        """边界：空库时查询返回无结果（不崩溃）。"""
        mock_store = mock.MagicMock(spec=ChromaVectorStore)
        mock_store._documents = []
        mock_store.count = lambda: 0
        mock_store.query = lambda embedding, top_k=10: []

        result = validate_ingestion(
            vector_store=mock_store,
            min_total_chunks=0,
            test_queries=["椭圆的标准方程"],
        )

        # 空库查询不应崩溃，但应有检索相关的错误信息
        assert isinstance(result, ValidationResult)
        # 空库时检索验证应失败
        assert result.passed is False
        assert any("检索" in d for d in result.errors)


# ---------------------------------------------------------------------------
# 测试：异常场景
# ---------------------------------------------------------------------------


class TestFileNotFound:
    """文件不存在时报错而非崩溃。"""

    def test_validate_with_nonexistent_store_dir(self, tmp_dirs):
        """异常：vector_store 查询抛异常时优雅处理。"""
        mock_store = mock.MagicMock(spec=ChromaVectorStore)
        mock_store.count = mock.MagicMock(side_effect=FileNotFoundError("目录不存在"))
        mock_store._documents = []

        result = validate_ingestion(
            vector_store=mock_store,
            min_total_chunks=1,
        )

        assert result.passed is False
        assert len(result.errors) > 0
        assert any("目录不存在" in d or "异常" in d for d in result.errors)
