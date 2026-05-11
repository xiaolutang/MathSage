#!/usr/bin/env python3
"""
入库流水线 CLI 入口。

用法：
  # 入库单本书
  python scripts/ingest.py --book 选择性必修第三册

  # 入库全部书籍
  python scripts/ingest.py --all

  # 指定配置
  python scripts/ingest.py --book 选择性必修第三册 --raw-dir /path/to/pdfs --chroma-dir /path/to/chroma
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# 将 backend 目录加入 Python 路径
BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.config import settings
from app.ingestion.pipeline import IngestionPipeline


def setup_logging(verbose: bool = False) -> None:
    """配置日志格式。"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def main() -> int:
    """CLI 主入口。"""
    parser = argparse.ArgumentParser(
        description="教材入库流水线 - 将 PDF 教材入库到 Chroma 向量数据库",
    )
    parser.add_argument(
        "--book",
        type=str,
        help="入库单本书（书名，不含 .pdf 后缀）",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        dest="ingest_all",
        help="入库 raw 目录中的所有书籍",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=None,
        help=f"PDF 文件目录（默认: {settings.DATA_RAW_DIR}）",
    )
    parser.add_argument(
        "--chroma-dir",
        type=str,
        default=None,
        help=f"Chroma 持久化目录（默认: {settings.CHROMA_PERSIST_DIR}）",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="输出详细日志",
    )

    args = parser.parse_args()

    if not args.book and not args.ingest_all:
        parser.error("请指定 --book <书名> 或 --all")

    setup_logging(args.verbose)

    pipeline_kwargs = {}
    if args.raw_dir:
        pipeline_kwargs["raw_dir"] = args.raw_dir
    if args.chroma_dir:
        pipeline_kwargs["chroma_dir"] = args.chroma_dir

    pipeline = IngestionPipeline(**pipeline_kwargs)

    if args.ingest_all:
        result = pipeline.ingest_all()
    else:
        result = pipeline.ingest_book(args.book)

    # 输出结果摘要
    print("\n" + "=" * 60)
    print("入库结果摘要")
    print("=" * 60)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    # 返回退出码
    if result.get("status") in ("success", "partial"):
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
