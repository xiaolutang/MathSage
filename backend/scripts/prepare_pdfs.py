"""
PDF 文件预处理脚本。

将 PDF 教材文件复制到 data/raw/ 目录，合并分卷文件，
并验证所有 PDF 文件可被 PyMuPDF 正常读取。

用法：
    python scripts/prepare_pdfs.py --source-dir /path/to/pdfs
    python scripts/prepare_pdfs.py  # 使用 settings.DATA_RAW_DIR 作为源和目标
"""

from __future__ import annotations

import argparse
import logging
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

# 确保可以从 scripts/ 目录运行
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402

logger = logging.getLogger(__name__)


class PreparePdfError(Exception):
    """PDF 预处理过程中的严重错误。"""


def copy_pdfs(source_dir: str, raw_dir: str) -> list[Path]:
    """将源目录中的普通 PDF 文件（非分卷）复制到 raw_dir。

    Args:
        source_dir: 源文件目录路径。
        raw_dir: 目标目录路径（data/raw/）。

    Returns:
        复制的文件路径列表。
    """
    source = Path(source_dir)
    target = Path(raw_dir)

    if not source.exists():
        logger.warning("源目录不存在: %s", source)
        return []

    target.mkdir(parents=True, exist_ok=True)

    copied: list[Path] = []
    for f in sorted(source.iterdir()):
        # 只处理 .pdf 文件
        if not f.is_file() or not f.name.endswith(".pdf"):
            continue
        # 跳过分卷文件（.pdf.1, .pdf.2 等）
        if re.search(r"\.pdf\.\d+$", f.name):
            continue

        dest = target / f.name
        if dest.resolve() == f.resolve():
            logger.info("跳过（源和目标相同）: %s", f.name)
            copied.append(dest)
        else:
            shutil.copy2(str(f), str(dest))
            logger.info("复制: %s -> %s (%d bytes)", f.name, dest, dest.stat().st_size)
            copied.append(dest)

    logger.info("共复制 %d 个 PDF 文件", len(copied))
    return copied


def merge_split_pdfs(source_dir: str, raw_dir: str) -> list[Path]:
    """将分卷 PDF 文件（.pdf.1, .pdf.2, ...）合并为单个 PDF。

    分卷文件命名模式: 某某书.pdf.1, 某某书.pdf.2, ...
    合并后输出: 某某书.pdf

    合并操作幂等：目标已存在则跳过。

    要求分卷编号从 1 开始连续（1, 2, 3, ...），缺失中间编号会抛异常。

    Args:
        source_dir: 源文件目录路径。
        raw_dir: 目标目录路径（data/raw/）。

    Returns:
        合并后的文件路径列表。

    Raises:
        PreparePdfError: 分卷编号不连续时。
    """
    source = Path(source_dir)
    target = Path(raw_dir)

    if not source.exists():
        logger.warning("源目录不存在: %s", source)
        return []

    target.mkdir(parents=True, exist_ok=True)

    # 收集分卷文件组：{base_name: [.pdf.1, .pdf.2, ...]}
    split_pattern = re.compile(r"^(.+)\.pdf\.(\d+)$")
    groups: dict[str, list[tuple[int, Path]]] = {}

    for f in sorted(source.iterdir()):
        if not f.is_file():
            continue
        m = split_pattern.match(f.name)
        if m:
            base_name = m.group(1)
            part_num = int(m.group(2))
            groups.setdefault(base_name, []).append((part_num, f))

    merged: list[Path] = []
    for base_name, parts in sorted(groups.items()):
        parts.sort(key=lambda x: x[0])  # 按 part 编号排序
        part_nums = [p[0] for p in parts]

        # 检查分卷编号连续性：必须从 1 开始，无间断
        expected = list(range(1, len(parts) + 1))
        if part_nums != expected:
            raise PreparePdfError(
                f"分卷 '{base_name}' 编号不连续: "
                f"找到 {part_nums}, 期望 {expected}"
            )

        output_path = target / f"{base_name}.pdf"

        # 幂等：目标已存在则跳过
        if output_path.exists():
            logger.info("跳过（目标已存在）: %s", output_path.name)
            merged.append(output_path)
            continue

        # 合并所有分卷
        out_doc = fitz.open()
        total_pages = 0
        for part_num, part_path in parts:
            try:
                part_doc = fitz.open(str(part_path))
                out_doc.insert_pdf(part_doc)
                total_pages += part_doc.page_count
                part_doc.close()
            except Exception as e:
                out_doc.close()
                raise PreparePdfError(
                    f"读取分卷文件失败: {part_path.name} - {e}"
                ) from e

        out_doc.save(str(output_path))
        out_doc.close()
        logger.info(
            "合并: %d 个分卷 -> %s (%d 页)",
            len(parts),
            output_path.name,
            total_pages,
        )
        merged.append(output_path)

    logger.info("共合并 %d 组分卷文件", len(merged))
    return merged


def validate_pdfs(raw_dir: str) -> list[dict[str, Any]]:
    """验证 raw_dir 中的所有 PDF 文件可被 PyMuPDF 正常读取。

    Args:
        raw_dir: PDF 文件所在目录。

    Returns:
        每个文件的验证结果列表，包含 filename, size_bytes, pages, valid 字段。
    """
    target = Path(raw_dir)

    if not target.exists():
        logger.warning("目录不存在: %s", target)
        return []

    results: list[dict[str, Any]] = []
    pdf_files = sorted(target.glob("*.pdf"))

    for f in pdf_files:
        size_bytes = f.stat().st_size
        result: dict[str, Any] = {
            "filename": f.name,
            "size_bytes": size_bytes,
            "pages": 0,
            "valid": False,
        }

        try:
            doc = fitz.open(str(f))
            page_count = doc.page_count
            doc.close()

            if page_count > 0:
                result["pages"] = page_count
                result["valid"] = True
                logger.info(
                    "验证通过: %s (%d 字节, %d 页)",
                    f.name,
                    size_bytes,
                    page_count,
                )
            else:
                logger.warning("验证失败（页数为 0）: %s", f.name)

        except Exception as e:
            logger.error("验证失败: %s - %s", f.name, e)

        results.append(result)

    valid_count = sum(1 for r in results if r["valid"])
    logger.info(
        "验证完成: %d/%d 个文件有效", valid_count, len(results)
    )
    return results


def main(
    source_dir: str | None = None,
    expected_count: int | None = None,
) -> list[dict[str, Any]]:
    """主入口函数。

    执行 PDF 复制、分卷合并和验证。如果任何最终 PDF 验证失败，
    抛出 PreparePdfError。

    Args:
        source_dir: PDF 源文件目录。为 None 时使用 settings.DATA_RAW_DIR。
        expected_count: 期望的最终 PDF 文件数量。如果最终文件数不匹配，
            抛出 PreparePdfError。为 None 时不检查数量。

    Returns:
        所有 PDF 文件的验证结果列表。

    Raises:
        PreparePdfError: PDF 验证失败或文件数量不匹配时。
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    raw_dir = settings.DATA_RAW_DIR
    src = source_dir or raw_dir

    logger.info("=" * 60)
    logger.info("PDF 预处理开始")
    logger.info("源目录: %s", src)
    logger.info("目标目录: %s", raw_dir)
    if expected_count is not None:
        logger.info("期望文件数: %d", expected_count)
    logger.info("=" * 60)

    # 1. 复制普通 PDF 文件
    copy_pdfs(src, raw_dir)

    # 2. 合并分卷文件
    merge_split_pdfs(src, raw_dir)

    # 3. 验证所有 PDF
    results = validate_pdfs(raw_dir)

    # 4. 检查文件数量
    if expected_count is not None and len(results) != expected_count:
        raise PreparePdfError(
            f"PDF 文件数量不匹配: 期望 {expected_count} 个, "
            f"实际 {len(results)} 个"
        )

    # 5. 检查验证结果，任何无效文件都应报错
    invalid = [r for r in results if not r["valid"]]
    if invalid:
        names = ", ".join(r["filename"] for r in invalid)
        raise PreparePdfError(
            f"PDF 验证失败，以下文件无效: {names}"
        )

    # 打印汇总
    logger.info("=" * 60)
    logger.info("PDF 预处理完成")
    for r in results:
        status = "OK" if r["valid"] else "FAIL"
        logger.info(
            "  [%s] %s - %d 页, %d 字节",
            status,
            r["filename"],
            r["pages"],
            r["size_bytes"],
        )
    logger.info("=" * 60)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PDF 文件预处理脚本")
    parser.add_argument(
        "--source-dir",
        type=str,
        default=None,
        help="PDF 源文件目录（默认使用 settings.DATA_RAW_DIR）",
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=None,
        help="期望的最终 PDF 文件数量（不匹配则报错）",
    )
    args = parser.parse_args()
    main(source_dir=args.source_dir, expected_count=args.expected_count)
