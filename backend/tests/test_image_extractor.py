"""
image_extractor 模块单元测试。

验证 extract_page_images()、build_image_path_map() 和 clean_book_images() 的功能：
  - 正常提取所有页面为 PNG 图片
  - 指定页码范围提取
  - 幂等性（有效 PNG 跳过，损坏的重新渲染）
  - 输出路径格式正确
  - build_image_path_map 构建页码映射（仅有效 PNG）
  - clean_book_images 清理旧图片
  - Pipeline 集成：chunk 元数据包含 image_path，图片提取失败时入库失败
  - 边界和异常情况处理
"""

import os
import shutil
import sys
from pathlib import Path
from unittest import mock

import fitz  # PyMuPDF
import pytest

from app.ingestion.image_extractor import (
    build_image_path_map,
    clean_book_images,
    extract_page_images,
)


# ---------------------------------------------------------------------------
# 辅助工具
# ---------------------------------------------------------------------------

# PNG 文件头魔数，用于构造测试数据
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _create_test_pdf(num_pages: int, tmp_path: Path) -> Path:
    """在 tmp_path 下创建一个包含 num_pages 页的测试 PDF，每页包含页码文字。"""
    pdf_path = tmp_path / "test_book.pdf"
    doc = fitz.open()
    for i in range(1, num_pages + 1):
        page = doc.new_page(width=612, height=792)  # US Letter
        page.insert_text((72, 72), f"Page {i}", fontsize=24)
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


# ---------------------------------------------------------------------------
# 测试类
# ---------------------------------------------------------------------------

class TestNormalExtraction:
    """正常 PDF 图片提取。"""

    def test_extracts_all_pages(self, tmp_path):
        """提取 PDF 每页为 PNG 图片，数量应等于页数。"""
        pdf_path = _create_test_pdf(3, tmp_path)
        images_dir = tmp_path / "images"

        result = extract_page_images(
            pdf_path=str(pdf_path),
            book_name="test_book",
            output_dir=str(images_dir),
        )

        assert len(result) == 3
        for path in result:
            assert Path(path).exists()
            assert Path(path).suffix == ".png"

    def test_output_image_is_valid_png(self, tmp_path):
        """输出的图片应有 PNG 文件头。"""
        pdf_path = _create_test_pdf(1, tmp_path)
        images_dir = tmp_path / "images"

        result = extract_page_images(
            pdf_path=str(pdf_path),
            book_name="test_book",
            output_dir=str(images_dir),
        )

        assert len(result) == 1
        # 验证图片文件有 PNG 魔数
        with open(result[0], "rb") as f:
            header = f.read(8)
        assert header == _PNG_MAGIC

    def test_creates_book_subdirectory(self, tmp_path):
        """应在 output_dir 下创建以 book_name 命名的子目录。"""
        pdf_path = _create_test_pdf(2, tmp_path)
        images_dir = tmp_path / "images"

        extract_page_images(
            pdf_path=str(pdf_path),
            book_name="my_book",
            output_dir=str(images_dir),
        )

        book_dir = images_dir / "my_book"
        assert book_dir.exists()
        assert book_dir.is_dir()


class TestPageRange:
    """指定页码范围提取。"""

    def test_start_page_only(self, tmp_path):
        """仅指定 start_page，应从该页提取到最后一页。"""
        pdf_path = _create_test_pdf(5, tmp_path)
        images_dir = tmp_path / "images"

        result = extract_page_images(
            pdf_path=str(pdf_path),
            book_name="test_book",
            output_dir=str(images_dir),
            start_page=3,
        )

        assert len(result) == 3  # 第 3、4、5 页

    def test_end_page_only(self, tmp_path):
        """仅指定 end_page，应从第 1 页提取到 end_page。"""
        pdf_path = _create_test_pdf(5, tmp_path)
        images_dir = tmp_path / "images"

        result = extract_page_images(
            pdf_path=str(pdf_path),
            book_name="test_book",
            output_dir=str(images_dir),
            end_page=2,
        )

        assert len(result) == 2  # 第 1、2 页

    def test_both_start_and_end_page(self, tmp_path):
        """指定 start_page 和 end_page，应仅提取该范围内的页面。"""
        pdf_path = _create_test_pdf(5, tmp_path)
        images_dir = tmp_path / "images"

        result = extract_page_images(
            pdf_path=str(pdf_path),
            book_name="test_book",
            output_dir=str(images_dir),
            start_page=2,
            end_page=4,
        )

        assert len(result) == 3  # 第 2、3、4 页

    def test_single_page_range(self, tmp_path):
        """start_page == end_page 时应只提取一页。"""
        pdf_path = _create_test_pdf(5, tmp_path)
        images_dir = tmp_path / "images"

        result = extract_page_images(
            pdf_path=str(pdf_path),
            book_name="test_book",
            output_dir=str(images_dir),
            start_page=3,
            end_page=3,
        )

        assert len(result) == 1

    def test_page_number_in_filename_matches(self, tmp_path):
        """文件名中的页码应与实际页码一致（1-indexed）。"""
        pdf_path = _create_test_pdf(3, tmp_path)
        images_dir = tmp_path / "images"

        result = extract_page_images(
            pdf_path=str(pdf_path),
            book_name="test_book",
            output_dir=str(images_dir),
            start_page=2,
            end_page=3,
        )

        filenames = [Path(p).name for p in result]
        assert "page_2.png" in filenames
        assert "page_3.png" in filenames


class TestIdempotency:
    """幂等性测试：有效 PNG 跳过，损坏的重新渲染。"""

    def test_skips_valid_existing_images(self, tmp_path):
        """已存在且有效的 PNG 图片应跳过不重新渲染。"""
        pdf_path = _create_test_pdf(3, tmp_path)
        images_dir = tmp_path / "images"

        # 第一次提取
        result1 = extract_page_images(
            pdf_path=str(pdf_path),
            book_name="test_book",
            output_dir=str(images_dir),
        )
        assert len(result1) == 3

        # 记录第一个图片的修改时间
        first_image_path = Path(result1[0])
        mtime_before = first_image_path.stat().st_mtime

        # 第二次提取（应跳过所有已有有效图片）
        result2 = extract_page_images(
            pdf_path=str(pdf_path),
            book_name="test_book",
            output_dir=str(images_dir),
        )

        assert len(result2) == 3
        # 修改时间不应变化
        mtime_after = first_image_path.stat().st_mtime
        assert mtime_before == mtime_after

    def test_rerenders_corrupted_existing_images(self, tmp_path):
        """已存在但损坏（非有效 PNG）的文件应被重新渲染覆盖。"""
        pdf_path = _create_test_pdf(2, tmp_path)
        images_dir = tmp_path / "images"
        book_dir = images_dir / "test_book"
        book_dir.mkdir(parents=True)

        # 创建一个"损坏"的文件（不是 PNG 格式）
        page1_path = book_dir / "page_1.png"
        page1_path.write_bytes(b"this_is_not_a_valid_png_file")

        # 创建一个有效的 PNG（先提取一个真实的）
        result = extract_page_images(
            pdf_path=str(pdf_path),
            book_name="test_book",
            output_dir=str(images_dir),
        )

        assert len(result) == 2
        # page_1 应该被重新渲染（不再是损坏内容）
        with open(str(page1_path), "rb") as f:
            header = f.read(8)
        assert header == _PNG_MAGIC

    def test_partial_extraction_fills_missing(self, tmp_path):
        """部分图片缺失时，应只渲染缺失的页面。"""
        pdf_path = _create_test_pdf(3, tmp_path)
        images_dir = tmp_path / "images"

        # 先提取所有页面
        extract_page_images(
            pdf_path=str(pdf_path),
            book_name="test_book",
            output_dir=str(images_dir),
        )

        book_dir = images_dir / "test_book"
        # 删除第 2 页
        (book_dir / "page_2.png").unlink()

        # 再次提取
        result = extract_page_images(
            pdf_path=str(pdf_path),
            book_name="test_book",
            output_dir=str(images_dir),
        )

        assert len(result) == 3
        # page_2 应该被重新创建
        assert (book_dir / "page_2.png").exists()
        with open(str(book_dir / "page_2.png"), "rb") as f:
            header = f.read(8)
        assert header == _PNG_MAGIC


class TestCleanBookImages:
    """验证 clean_book_images() 清理功能。"""

    def test_removes_existing_images(self, tmp_path):
        """应删除指定书籍的所有图片。"""
        images_dir = tmp_path / "images"
        book_dir = images_dir / "test_book"
        book_dir.mkdir(parents=True)
        (book_dir / "page_1.png").write_bytes(_PNG_MAGIC + b"data1")
        (book_dir / "page_2.png").write_bytes(_PNG_MAGIC + b"data2")

        clean_book_images("test_book", output_dir=str(images_dir))

        assert not book_dir.exists()

    def test_handles_nonexistent_dir(self, tmp_path):
        """不存在的目录不应报错。"""
        images_dir = tmp_path / "images"
        # 应静默成功
        clean_book_images("nonexistent", output_dir=str(images_dir))


class TestPathFormat:
    """输出路径格式验证。"""

    def test_path_format_book_name_and_page_number(self, tmp_path):
        """路径格式应为 {output_dir}/{book_name}/page_{N}.png。"""
        pdf_path = _create_test_pdf(2, tmp_path)
        images_dir = tmp_path / "images"

        result = extract_page_images(
            pdf_path=str(pdf_path),
            book_name="选择性必修第一册",
            output_dir=str(images_dir),
        )

        expected_dir = images_dir / "选择性必修第一册"
        assert (expected_dir / "page_1.png").exists()
        assert (expected_dir / "page_2.png").exists()

    def test_returned_paths_are_absolute(self, tmp_path):
        """返回的路径应为绝对路径。"""
        pdf_path = _create_test_pdf(1, tmp_path)
        images_dir = tmp_path / "images"

        result = extract_page_images(
            pdf_path=str(pdf_path),
            book_name="test_book",
            output_dir=str(images_dir),
        )

        for path in result:
            assert Path(path).is_absolute()

    def test_page_numbers_start_from_one(self, tmp_path):
        """页码从 1 开始（1-indexed），不从 0 开始。"""
        pdf_path = _create_test_pdf(2, tmp_path)
        images_dir = tmp_path / "images"

        result = extract_page_images(
            pdf_path=str(pdf_path),
            book_name="test_book",
            output_dir=str(images_dir),
        )

        filenames = [Path(p).name for p in result]
        assert "page_1.png" in filenames
        assert "page_2.png" in filenames
        assert "page_0.png" not in filenames


class TestBuildImagePathMap:
    """验证 build_image_path_map() 函数。"""

    def test_returns_empty_for_nonexistent_dir(self, tmp_path):
        """不存在的目录应返回空映射。"""
        result = build_image_path_map(
            book_name="nonexistent",
            output_dir=str(tmp_path),
        )
        assert result == {}

    def test_returns_page_to_path_mapping(self, tmp_path):
        """应正确构建页码到路径的映射（仅有效 PNG）。"""
        book_dir = tmp_path / "test_book"
        book_dir.mkdir()
        (book_dir / "page_1.png").write_bytes(_PNG_MAGIC + b"data1")
        (book_dir / "page_2.png").write_bytes(_PNG_MAGIC + b"data2")
        (book_dir / "page_3.png").write_bytes(_PNG_MAGIC + b"data3")

        result = build_image_path_map(
            book_name="test_book",
            output_dir=str(tmp_path),
        )

        assert 1 in result
        assert 2 in result
        assert 3 in result
        assert len(result) == 3
        assert "page_1.png" in result[1]
        assert "page_2.png" in result[2]
        assert "page_3.png" in result[3]

    def test_ignores_non_page_files(self, tmp_path):
        """应忽略不符合 page_N.png 命名格式的文件。"""
        book_dir = tmp_path / "test_book"
        book_dir.mkdir()
        (book_dir / "page_1.png").write_bytes(_PNG_MAGIC + b"img1")
        (book_dir / "thumbnail.png").write_bytes(_PNG_MAGIC + b"thumb")
        (book_dir / "page_abc.png").write_bytes(_PNG_MAGIC + b"invalid")

        result = build_image_path_map(
            book_name="test_book",
            output_dir=str(tmp_path),
        )

        assert len(result) == 1
        assert 1 in result

    def test_ignores_invalid_png_files(self, tmp_path):
        """应忽略损坏的（非有效 PNG）图片文件。"""
        book_dir = tmp_path / "test_book"
        book_dir.mkdir()
        # 有效 PNG
        (book_dir / "page_1.png").write_bytes(_PNG_MAGIC + b"data1")
        # 无效 PNG
        (book_dir / "page_2.png").write_bytes(b"not_a_png_file")

        result = build_image_path_map(
            book_name="test_book",
            output_dir=str(tmp_path),
        )

        assert len(result) == 1
        assert 1 in result
        assert 2 not in result


class TestEdgeCases:
    """边界和异常情况。"""

    def test_empty_book_name_raises_error(self, tmp_path):
        """空书名应抛出 ValueError。"""
        pdf_path = _create_test_pdf(1, tmp_path)
        images_dir = tmp_path / "images"

        with pytest.raises(ValueError, match="book_name"):
            extract_page_images(
                pdf_path=str(pdf_path),
                book_name="",
                output_dir=str(images_dir),
            )

    def test_start_page_exceeds_total(self, tmp_path):
        """start_page 超过总页数时应返回空列表。"""
        pdf_path = _create_test_pdf(3, tmp_path)
        images_dir = tmp_path / "images"

        result = extract_page_images(
            pdf_path=str(pdf_path),
            book_name="test_book",
            output_dir=str(images_dir),
            start_page=10,
        )

        assert result == []

    def test_end_page_exceeds_total(self, tmp_path):
        """end_page 超过总页数时，应自动截断到最后一页。"""
        pdf_path = _create_test_pdf(3, tmp_path)
        images_dir = tmp_path / "images"

        result = extract_page_images(
            pdf_path=str(pdf_path),
            book_name="test_book",
            output_dir=str(images_dir),
            end_page=100,
        )

        assert len(result) == 3

    def test_invalid_page_range_returns_empty(self, tmp_path):
        """start_page > end_page 时应返回空列表。"""
        pdf_path = _create_test_pdf(5, tmp_path)
        images_dir = tmp_path / "images"

        result = extract_page_images(
            pdf_path=str(pdf_path),
            book_name="test_book",
            output_dir=str(images_dir),
            start_page=4,
            end_page=2,
        )

        assert result == []

    def test_file_not_found_raises_error(self, tmp_path):
        """PDF 文件不存在时应抛出 FileNotFoundError。"""
        images_dir = tmp_path / "images"

        with pytest.raises(FileNotFoundError):
            extract_page_images(
                pdf_path="/nonexistent/path.pdf",
                book_name="test_book",
                output_dir=str(images_dir),
            )

    def test_default_output_dir_uses_settings(self, tmp_path):
        """不传 output_dir 时，应使用 settings.DATA_IMAGES_DIR。"""
        pdf_path = _create_test_pdf(1, tmp_path)
        fake_images_dir = str(tmp_path / "default_images")

        with mock.patch("app.ingestion.image_extractor.settings") as mock_settings:
            mock_settings.DATA_IMAGES_DIR = fake_images_dir

            result = extract_page_images(
                pdf_path=str(pdf_path),
                book_name="test_book",
            )

            assert len(result) == 1
            assert Path(fake_images_dir) in Path(result[0]).parents


class TestDPI:
    """DPI/分辨率参数。"""

    def test_custom_dpi(self, tmp_path):
        """自定义 DPI 应影响输出图片大小。"""
        pdf_path = _create_test_pdf(1, tmp_path)

        # 低 DPI
        images_dir_low = tmp_path / "images_low"
        extract_page_images(
            pdf_path=str(pdf_path),
            book_name="test_book",
            output_dir=str(images_dir_low),
            dpi=72,
        )
        low_size = (images_dir_low / "test_book" / "page_1.png").stat().st_size

        # 高 DPI
        images_dir_high = tmp_path / "images_high"
        extract_page_images(
            pdf_path=str(pdf_path),
            book_name="test_book",
            output_dir=str(images_dir_high),
            dpi=300,
        )
        high_size = (images_dir_high / "test_book" / "page_1.png").stat().st_size

        # 高 DPI 应产生更大的文件
        assert high_size > low_size


class TestPipelineIntegration:
    """验证 image_extractor 与 IngestionPipeline 的集成。"""

    def test_pipeline_generates_images(self, tmp_path):
        """pipeline ingest_book 应生成图片文件。"""
        from app.ingestion.pipeline import IngestionPipeline
        from unittest.mock import MagicMock

        pdf_path = _create_test_pdf(2, tmp_path)
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        shutil.copy(str(pdf_path), str(raw_dir / "test_book.pdf"))

        images_dir = tmp_path / "images"
        chroma_dir = tmp_path / "chroma"

        # Mock 外部依赖
        mock_embedding = MagicMock()
        mock_embedding.get_text_embedding_batch.return_value = [[0.1] * 1024]

        mock_store = MagicMock()
        mock_store.count.return_value = 0
        mock_store.upsert.return_value = None

        mock_reader = MagicMock()
        doc1 = MagicMock()
        doc1.text = "测试内容 第一节"
        doc1.metadata = {"page": 1, "book": "test_book"}
        doc2 = MagicMock()
        doc2.text = "测试内容 第二节"
        doc2.metadata = {"page": 2, "book": "test_book"}
        mock_reader.load_data.return_value = [doc1, doc2]

        pipeline = IngestionPipeline(
            raw_dir=str(raw_dir),
            chroma_dir=str(chroma_dir),
            embedding=mock_embedding,
            vector_store=mock_store,
            reader=mock_reader,
        )

        with mock.patch("app.ingestion.image_extractor.settings") as mock_settings:
            mock_settings.DATA_IMAGES_DIR = str(images_dir)
            with mock.patch("app.ingestion.pipeline.settings") as mock_p_settings:
                mock_p_settings.DATA_IMAGES_DIR = str(images_dir)
                result = pipeline.ingest_book("test_book")

        # 验证图片被提取
        assert result["status"] == "success"
        assert result["image_count"] == 2
        book_images_dir = images_dir / "test_book"
        assert (book_images_dir / "page_1.png").exists()
        assert (book_images_dir / "page_2.png").exists()

    def test_pipeline_chunk_metadata_has_image_path(self, tmp_path):
        """pipeline 生成的 chunk 元数据应包含 image_path 字段。"""
        from app.ingestion.pipeline import IngestionPipeline
        from unittest.mock import MagicMock

        pdf_path = _create_test_pdf(1, tmp_path)
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        shutil.copy(str(pdf_path), str(raw_dir / "test_book.pdf"))

        images_dir = tmp_path / "images"
        chroma_dir = tmp_path / "chroma"

        captured_documents = []

        mock_embedding = MagicMock()
        mock_embedding.get_text_embedding_batch.return_value = [[0.1] * 1024]

        mock_store = MagicMock()
        mock_store.count.return_value = 0
        def capture_upsert(docs):
            captured_documents.extend(docs)
        mock_store.upsert = capture_upsert

        mock_reader = MagicMock()
        doc1 = MagicMock()
        doc1.text = "这是一段测试文本"
        doc1.metadata = {"page": 1, "book": "test_book"}
        mock_reader.load_data.return_value = [doc1]

        pipeline = IngestionPipeline(
            raw_dir=str(raw_dir),
            chroma_dir=str(chroma_dir),
            embedding=mock_embedding,
            vector_store=mock_store,
            reader=mock_reader,
        )

        with mock.patch("app.ingestion.image_extractor.settings") as mock_settings:
            mock_settings.DATA_IMAGES_DIR = str(images_dir)
            with mock.patch("app.ingestion.pipeline.settings") as mock_p_settings:
                mock_p_settings.DATA_IMAGES_DIR = str(images_dir)
                result = pipeline.ingest_book("test_book")

        # 验证 chunk 元数据包含 image_path
        assert result["status"] == "success"
        assert len(captured_documents) > 0
        for doc in captured_documents:
            assert "image_path" in doc.metadata
            assert "page_1.png" in doc.metadata["image_path"]

    def test_pipeline_fails_when_image_extraction_fails(self, tmp_path):
        """pipeline 中图片提取失败时，整体入库应失败。"""
        from app.ingestion.pipeline import IngestionPipeline
        from unittest.mock import MagicMock

        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        # 在 raw_dir 中直接创建 PDF
        _create_test_pdf(1, raw_dir)

        images_dir = tmp_path / "images"
        chroma_dir = tmp_path / "chroma"

        mock_embedding = MagicMock()
        mock_store = MagicMock()

        mock_reader = MagicMock()
        doc1 = MagicMock()
        doc1.text = "测试内容"
        doc1.metadata = {"page": 1, "book": "test_book"}
        mock_reader.load_data.return_value = [doc1]

        pipeline = IngestionPipeline(
            raw_dir=str(raw_dir),
            chroma_dir=str(chroma_dir),
            embedding=mock_embedding,
            vector_store=mock_store,
            reader=mock_reader,
        )

        with mock.patch("app.ingestion.image_extractor.settings") as mock_settings:
            mock_settings.DATA_IMAGES_DIR = str(images_dir)
            with mock.patch("app.ingestion.pipeline.settings") as mock_p_settings:
                mock_p_settings.DATA_IMAGES_DIR = str(images_dir)
                # Mock extract_page_images 抛出异常
                with mock.patch(
                    "app.ingestion.pipeline.extract_page_images",
                    side_effect=RuntimeError("提取失败"),
                ):
                    result = pipeline.ingest_book("test_book")

        # 图片提取失败应导致整体入库失败
        assert result["status"] == "failed"

    def test_pipeline_reingest_preserves_old_images_on_failure(self, tmp_path):
        """重新入库失败时，旧图片应保持完整。"""
        from app.ingestion.pipeline import IngestionPipeline
        from unittest.mock import MagicMock

        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        _create_test_pdf(1, raw_dir)

        images_dir = tmp_path / "images"
        chroma_dir = tmp_path / "chroma"

        # 第一次入库：创建图片
        mock_embedding = MagicMock()
        mock_embedding.get_text_embedding_batch.return_value = [[0.1] * 1024]
        mock_store = MagicMock()
        mock_store.count.return_value = 0
        mock_store.upsert.return_value = None

        mock_reader = MagicMock()
        doc1 = MagicMock()
        doc1.text = "测试内容"
        doc1.metadata = {"page": 1, "book": "test_book"}
        mock_reader.load_data.return_value = [doc1]

        pipeline = IngestionPipeline(
            raw_dir=str(raw_dir),
            chroma_dir=str(chroma_dir),
            embedding=mock_embedding,
            vector_store=mock_store,
            reader=mock_reader,
        )

        with mock.patch("app.ingestion.image_extractor.settings") as mock_settings:
            mock_settings.DATA_IMAGES_DIR = str(images_dir)
            with mock.patch("app.ingestion.pipeline.settings") as mock_p_settings:
                mock_p_settings.DATA_IMAGES_DIR = str(images_dir)
                # 第一次成功
                result1 = pipeline.ingest_book("test_book")
                assert result1["status"] == "success"
                assert (images_dir / "test_book" / "page_1.png").exists()

                # 第二次入库：图片提取失败
                with mock.patch(
                    "app.ingestion.pipeline.extract_page_images",
                    side_effect=RuntimeError("提取失败"),
                ):
                    result2 = pipeline.ingest_book("test_book")

                assert result2["status"] == "failed"
                # 旧图片应保持完整（原子替换策略）
                assert (images_dir / "test_book" / "page_1.png").exists()

    def test_pipeline_fails_when_image_path_missing_for_chunks(self, tmp_path):
        """当 chunk 对应的页码没有图片时，入库应失败。"""
        from app.ingestion.pipeline import IngestionPipeline
        from unittest.mock import MagicMock

        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        _create_test_pdf(1, raw_dir)

        images_dir = tmp_path / "images"
        chroma_dir = tmp_path / "chroma"

        mock_embedding = MagicMock()
        mock_store = MagicMock()

        mock_reader = MagicMock()
        doc1 = MagicMock()
        doc1.text = "测试内容"
        # 模拟页码为 99（不在图片范围内）
        doc1.metadata = {"page": 99, "book": "test_book"}
        mock_reader.load_data.return_value = [doc1]

        pipeline = IngestionPipeline(
            raw_dir=str(raw_dir),
            chroma_dir=str(chroma_dir),
            embedding=mock_embedding,
            vector_store=mock_store,
            reader=mock_reader,
        )

        with mock.patch("app.ingestion.image_extractor.settings") as mock_settings:
            mock_settings.DATA_IMAGES_DIR = str(images_dir)
            with mock.patch("app.ingestion.pipeline.settings") as mock_p_settings:
                mock_p_settings.DATA_IMAGES_DIR = str(images_dir)
                result = pipeline.ingest_book("test_book")

        # 因为 chunk 页码 99 没有对应图片，入库应失败
        assert result["status"] == "failed"
