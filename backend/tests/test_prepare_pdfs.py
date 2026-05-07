"""
prepare_pdfs.py 单元测试。

测试场景：
- 正常：PDF 文件复制到 data/raw/ 目录
- 正常：分卷文件（.pdf.1 + .pdf.2）合并为单个 PDF
- 正常：每个 PDF 可被 PyMuPDF 打开且页数 > 0
- 正常：记录每个 PDF 的文件名、大小、页数到日志
- 边界：目标目录不存在时自动创建
- 边界：合并目标已存在时跳过（幂等）
- 边界：源目录无 PDF 文件时正常处理
- 边界：源和目标为同一目录时跳过复制
- 异常：损坏的 PDF 文件能被检测并报告
- 异常：分卷编号不连续时抛出异常
- 异常：验证失败时 main() 抛出异常

隔离策略：
- 使用 tmp_path fixture 创建临时目录作为源和目标
- 使用 PyMuPDF 创建临时测试 PDF，不依赖真实教材文件
- mock settings.DATA_RAW_DIR 指向临时目录
"""

from pathlib import Path
from unittest import mock

import fitz  # PyMuPDF
import pytest


def _create_test_pdf(path: Path, num_pages: int = 3) -> Path:
    """使用 PyMuPDF 创建一个包含指定页数的测试 PDF 文件。"""
    doc = fitz.open()
    for i in range(num_pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"Test page {i + 1}")
    doc.save(str(path))
    doc.close()
    return path


def _create_split_files(
    target_dir: Path, base_name: str, num_parts: int = 2, pages_per_part: int = 3
) -> list[Path]:
    """创建分卷 PDF 文件（.pdf.1, .pdf.2 等）。

    每个 part 是一个独立的 PDF 文件。
    """
    paths = []
    for i in range(1, num_parts + 1):
        part_path = target_dir / f"{base_name}.pdf.{i}"
        _create_test_pdf(part_path, pages_per_part)
        paths.append(part_path)
    return paths


class TestCopyPdfs:
    """测试 PDF 文件复制功能。"""

    def test_copy_pdf_to_raw_dir(self, tmp_path, caplog):
        """普通 PDF 文件应被复制到 data/raw/ 目录，并记录日志。"""
        import logging

        source_dir = tmp_path / "source"
        source_dir.mkdir()
        raw_dir = tmp_path / "raw"

        _create_test_pdf(source_dir / "math_book1.pdf", 5)

        from scripts.prepare_pdfs import copy_pdfs

        with caplog.at_level(logging.INFO, logger="scripts.prepare_pdfs"):
            copied = copy_pdfs(str(source_dir), str(raw_dir))

        assert len(copied) == 1
        assert (raw_dir / "math_book1.pdf").exists()
        assert "复制" in caplog.text
        assert "math_book1.pdf" in caplog.text

    def test_copy_multiple_pdfs(self, tmp_path):
        """多个 PDF 文件都应被复制。"""
        source_dir = tmp_path / "source"
        source_dir.mkdir()
        raw_dir = tmp_path / "raw"

        for name in ["book1.pdf", "book2.pdf", "book3.pdf"]:
            _create_test_pdf(source_dir / name, 3)

        from scripts.prepare_pdfs import copy_pdfs

        copied = copy_pdfs(str(source_dir), str(raw_dir))

        assert len(copied) == 3

    def test_skip_non_pdf_files(self, tmp_path):
        """非 PDF 文件不应被复制。"""
        source_dir = tmp_path / "source"
        source_dir.mkdir()
        raw_dir = tmp_path / "raw"

        _create_test_pdf(source_dir / "book.pdf", 3)
        (source_dir / "notes.txt").write_text("some notes")
        (source_dir / "image.png").write_bytes(b"\x89PNG")

        from scripts.prepare_pdfs import copy_pdfs

        copied = copy_pdfs(str(source_dir), str(raw_dir))

        assert len(copied) == 1
        assert not (raw_dir / "notes.txt").exists()
        assert not (raw_dir / "image.png").exists()

    def test_skip_split_part_files(self, tmp_path):
        """分卷文件（.pdf.1, .pdf.2）不应被当作普通 PDF 复制。"""
        source_dir = tmp_path / "source"
        source_dir.mkdir()
        raw_dir = tmp_path / "raw"

        _create_test_pdf(source_dir / "book.pdf.1", 3)
        _create_test_pdf(source_dir / "book.pdf.2", 3)
        _create_test_pdf(source_dir / "regular.pdf", 5)

        from scripts.prepare_pdfs import copy_pdfs

        copied = copy_pdfs(str(source_dir), str(raw_dir))

        # 只复制 regular.pdf，分卷文件不复制
        assert len(copied) == 1
        assert (raw_dir / "regular.pdf").exists()
        assert not (raw_dir / "book.pdf.1").exists()
        assert not (raw_dir / "book.pdf.2").exists()

    def test_create_target_dir_if_missing(self, tmp_path):
        """目标目录不存在时应自动创建。"""
        source_dir = tmp_path / "source"
        source_dir.mkdir()
        raw_dir = tmp_path / "nested" / "raw"

        _create_test_pdf(source_dir / "book.pdf", 3)

        from scripts.prepare_pdfs import copy_pdfs

        copied = copy_pdfs(str(source_dir), str(raw_dir))

        assert raw_dir.exists()
        assert len(copied) == 1

    def test_empty_source_dir(self, tmp_path):
        """源目录无 PDF 文件时返回空列表。"""
        source_dir = tmp_path / "source"
        source_dir.mkdir()
        raw_dir = tmp_path / "raw"

        from scripts.prepare_pdfs import copy_pdfs

        copied = copy_pdfs(str(source_dir), str(raw_dir))

        assert copied == []

    def test_same_source_and_target_dir_skips(self, tmp_path):
        """源和目标为同一目录时跳过复制但不报错。"""
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()

        _create_test_pdf(raw_dir / "book.pdf", 3)

        from scripts.prepare_pdfs import copy_pdfs

        copied = copy_pdfs(str(raw_dir), str(raw_dir))

        assert len(copied) == 1


class TestMergeSplitPdfs:
    """测试分卷 PDF 合并功能。"""

    def test_merge_two_parts(self, tmp_path):
        """两个分卷文件应合并为一个 PDF。"""
        source_dir = tmp_path / "source"
        source_dir.mkdir()
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()

        _create_split_files(source_dir, "必修第一册", num_parts=2, pages_per_part=3)

        from scripts.prepare_pdfs import merge_split_pdfs

        merged = merge_split_pdfs(str(source_dir), str(raw_dir))

        assert len(merged) == 1
        output_path = raw_dir / "必修第一册.pdf"
        assert output_path.exists()

        # 验证合并后的页数
        doc = fitz.open(str(output_path))
        assert doc.page_count == 6  # 3 + 3
        doc.close()

    def test_merge_three_parts(self, tmp_path):
        """三个分卷文件应合并为一个 PDF。"""
        source_dir = tmp_path / "source"
        source_dir.mkdir()
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()

        _create_split_files(source_dir, "big_book", num_parts=3, pages_per_part=2)

        from scripts.prepare_pdfs import merge_split_pdfs

        merged = merge_split_pdfs(str(source_dir), str(raw_dir))

        assert len(merged) == 1
        doc = fitz.open(str(raw_dir / "big_book.pdf"))
        assert doc.page_count == 6  # 2 * 3
        doc.close()

    def test_idempotent_merge_skip_existing(self, tmp_path):
        """目标已存在时应跳过合并（幂等）。"""
        source_dir = tmp_path / "source"
        source_dir.mkdir()
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()

        _create_split_files(source_dir, "必修第一册", num_parts=2, pages_per_part=3)

        # 预先创建目标文件（用不同内容）
        _create_test_pdf(raw_dir / "必修第一册.pdf", 1)

        from scripts.prepare_pdfs import merge_split_pdfs

        merged = merge_split_pdfs(str(source_dir), str(raw_dir))

        # 应该跳过
        assert len(merged) == 1
        # 原文件应保持不变（1 页，不是 6 页）
        doc = fitz.open(str(raw_dir / "必修第一册.pdf"))
        assert doc.page_count == 1
        doc.close()

    def test_no_split_files(self, tmp_path):
        """源目录没有分卷文件时返回空列表。"""
        source_dir = tmp_path / "source"
        source_dir.mkdir()
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()

        _create_test_pdf(source_dir / "regular.pdf", 3)

        from scripts.prepare_pdfs import merge_split_pdfs

        merged = merge_split_pdfs(str(source_dir), str(raw_dir))

        assert merged == []

    def test_incomplete_split_parts_raises(self, tmp_path):
        """分卷编号不连续（缺少 .pdf.2）时应抛出 PreparePdfError。"""
        source_dir = tmp_path / "source"
        source_dir.mkdir()
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()

        # 只创建 .pdf.1 和 .pdf.3，缺少 .pdf.2
        _create_test_pdf(source_dir / "book.pdf.1", 3)
        _create_test_pdf(source_dir / "book.pdf.3", 3)

        from scripts.prepare_pdfs import PreparePdfError, merge_split_pdfs

        with pytest.raises(PreparePdfError, match="编号不连续"):
            merge_split_pdfs(str(source_dir), str(raw_dir))

    def test_split_missing_part_1_raises(self, tmp_path):
        """缺少 .pdf.1（从 .pdf.2 开始）时应抛出 PreparePdfError。"""
        source_dir = tmp_path / "source"
        source_dir.mkdir()
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()

        _create_test_pdf(source_dir / "book.pdf.2", 3)

        from scripts.prepare_pdfs import PreparePdfError, merge_split_pdfs

        with pytest.raises(PreparePdfError, match="编号不连续"):
            merge_split_pdfs(str(source_dir), str(raw_dir))


class TestValidatePdfs:
    """测试 PDF 验证功能。"""

    def test_validate_valid_pdfs(self, tmp_path, caplog):
        """有效的 PDF 文件应通过验证并返回页数，日志记录文件名、大小、页数。"""
        import logging

        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()

        _create_test_pdf(raw_dir / "book1.pdf", 5)
        _create_test_pdf(raw_dir / "book2.pdf", 10)

        from scripts.prepare_pdfs import validate_pdfs

        with caplog.at_level(logging.INFO, logger="scripts.prepare_pdfs"):
            results = validate_pdfs(str(raw_dir))

        assert len(results) == 2
        # 验证结果包含文件名、大小、页数
        for r in results:
            assert r["filename"] in ("book1.pdf", "book2.pdf")
            assert r["pages"] > 0
            assert r["size_bytes"] > 0
            assert r["valid"] is True

        # 验证日志输出包含文件名、页数、大小
        assert "验证通过" in caplog.text
        assert "book1.pdf" in caplog.text
        assert "验证完成" in caplog.text

    def test_detect_corrupted_pdf(self, tmp_path, caplog):
        """损坏的 PDF 文件应被检测并标记为无效，日志记录错误。"""
        import logging

        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()

        _create_test_pdf(raw_dir / "good.pdf", 3)
        (raw_dir / "bad.pdf").write_bytes(b"this is not a real pdf file")

        from scripts.prepare_pdfs import validate_pdfs

        with caplog.at_level(logging.INFO, logger="scripts.prepare_pdfs"):
            results = validate_pdfs(str(raw_dir))

        assert len(results) == 2
        good = [r for r in results if r["filename"] == "good.pdf"][0]
        bad = [r for r in results if r["filename"] == "bad.pdf"][0]

        assert good["valid"] is True
        assert good["pages"] > 0

        assert bad["valid"] is False
        assert bad["pages"] == 0

        # 验证日志记录了失败
        assert "验证失败" in caplog.text
        assert "bad.pdf" in caplog.text

    def test_empty_directory(self, tmp_path):
        """空目录应返回空列表。"""
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()

        from scripts.prepare_pdfs import validate_pdfs

        results = validate_pdfs(str(raw_dir))

        assert results == []


class TestMainIntegration:
    """集成测试：模拟完整流程。"""

    def test_full_pipeline(self, tmp_path):
        """完整流程：复制普通 PDF + 合并分卷 + 验证。"""
        source_dir = tmp_path / "source"
        source_dir.mkdir()
        raw_dir = tmp_path / "raw"

        # 创建普通 PDF
        for name in ["必修第二册.pdf", "选择性必修第一册.pdf"]:
            _create_test_pdf(source_dir / name, 5)

        # 创建分卷文件
        _create_split_files(source_dir, "必修第一册", num_parts=2, pages_per_part=4)

        from scripts.prepare_pdfs import main

        with mock.patch("scripts.prepare_pdfs.settings") as mock_settings:
            mock_settings.DATA_RAW_DIR = str(raw_dir)
            results = main(source_dir=str(source_dir))

        # 验证 raw_dir 包含所有文件
        pdf_files = list(raw_dir.glob("*.pdf"))
        assert len(pdf_files) == 3

        # 验证合并后的必修第一册
        doc = fitz.open(str(raw_dir / "必修第一册.pdf"))
        assert doc.page_count == 8  # 4 + 4
        doc.close()

        # 验证结果包含所有文件信息
        assert len(results) == 3
        for r in results:
            assert r["valid"] is True
            assert r["pages"] > 0

    def test_source_dir_argument(self, tmp_path):
        """source_dir 参数应正确传递到 main()。"""
        source_dir = tmp_path / "source"
        source_dir.mkdir()
        raw_dir = tmp_path / "raw"

        _create_test_pdf(source_dir / "test.pdf", 2)

        from scripts.prepare_pdfs import main

        with mock.patch("scripts.prepare_pdfs.settings") as mock_settings:
            mock_settings.DATA_RAW_DIR = str(raw_dir)
            results = main(source_dir=str(source_dir))

        assert len(results) == 1
        assert results[0]["valid"] is True

    def test_default_source_dir_from_config(self, tmp_path):
        """不传 source_dir 时使用 settings.DATA_RAW_DIR 作为源。"""
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()

        # 在 raw_dir 里直接放文件（source = target）
        _create_test_pdf(raw_dir / "test.pdf", 2)

        from scripts.prepare_pdfs import main

        with mock.patch("scripts.prepare_pdfs.settings") as mock_settings:
            mock_settings.DATA_RAW_DIR = str(raw_dir)
            results = main()

        assert len(results) == 1
        assert results[0]["valid"] is True

    def test_main_raises_on_invalid_pdf(self, tmp_path):
        """验证失败时 main() 应抛出 PreparePdfError。"""
        source_dir = tmp_path / "source"
        source_dir.mkdir()
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()

        # 放一个损坏的 PDF
        (source_dir / "corrupted.pdf").write_bytes(b"not a real pdf")

        from scripts.prepare_pdfs import PreparePdfError, main

        with mock.patch("scripts.prepare_pdfs.settings") as mock_settings:
            mock_settings.DATA_RAW_DIR = str(raw_dir)
            with pytest.raises(PreparePdfError, match="PDF 验证失败"):
                main(source_dir=str(source_dir))

    def test_main_logs_summary(self, tmp_path, caplog):
        """main() 应在日志中记录每个文件的汇总信息。"""
        import logging

        source_dir = tmp_path / "source"
        source_dir.mkdir()
        raw_dir = tmp_path / "raw"

        _create_test_pdf(source_dir / "book.pdf", 3)

        from scripts.prepare_pdfs import main

        with mock.patch("scripts.prepare_pdfs.settings") as mock_settings:
            mock_settings.DATA_RAW_DIR = str(raw_dir)
            with caplog.at_level(logging.INFO, logger="scripts.prepare_pdfs"):
                main(source_dir=str(source_dir))

        # 验证日志包含汇总信息
        assert "PDF 预处理开始" in caplog.text
        assert "PDF 预处理完成" in caplog.text
        assert "book.pdf" in caplog.text

    def test_full_five_book_pipeline(self, tmp_path):
        """完整 5 本书流程：4 本普通 + 1 本分卷合并，使用 expected_count=5 验证。"""
        source_dir = tmp_path / "source"
        source_dir.mkdir()
        raw_dir = tmp_path / "raw"

        # 4 本普通 PDF
        for name in [
            "必修第二册.pdf",
            "选择性必修第一册.pdf",
            "选择性必修第二册.pdf",
            "选择性必修第三册.pdf",
        ]:
            _create_test_pdf(source_dir / name, 5)

        # 1 本分卷（必修第一册）
        _create_split_files(source_dir, "必修第一册", num_parts=2, pages_per_part=4)

        from scripts.prepare_pdfs import main

        with mock.patch("scripts.prepare_pdfs.settings") as mock_settings:
            mock_settings.DATA_RAW_DIR = str(raw_dir)
            results = main(source_dir=str(source_dir), expected_count=5)

        assert len(results) == 5
        assert all(r["valid"] for r in results)

    def test_expected_count_mismatch_raises(self, tmp_path):
        """文件数量与 expected_count 不匹配时应抛出异常。"""
        source_dir = tmp_path / "source"
        source_dir.mkdir()
        raw_dir = tmp_path / "raw"

        _create_test_pdf(source_dir / "book1.pdf", 3)
        _create_test_pdf(source_dir / "book2.pdf", 3)

        from scripts.prepare_pdfs import PreparePdfError, main

        with mock.patch("scripts.prepare_pdfs.settings") as mock_settings:
            mock_settings.DATA_RAW_DIR = str(raw_dir)
            with pytest.raises(PreparePdfError, match="文件数量不匹配"):
                main(source_dir=str(source_dir), expected_count=5)
