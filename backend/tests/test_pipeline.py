"""
入库流水线编排测试。

测试 IngestionPipeline 类，覆盖以下场景：
  - 正常：单本书入库无报错，chunk 数 > 0
  - 正常：全部入库后 Chroma 可查询
  - 边界：已入库的书籍重复入库（幂等处理）
  - 异常：PDF 文件损坏时跳过并记录错误，不中断整体流水线
  - 异常：Embedding API 超时时重试机制

所有外部 API 调用（Embedding、glm-4v）必须 mock。
使用临时目录测试，不写入真实 data/ 目录。
"""

import os
import shutil
import tempfile
from pathlib import Path
from typing import List
from unittest import mock

import pytest

from app.ingestion.pipeline import IngestionPipeline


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


@pytest.fixture
def mock_embedding():
    """Mock DashScopeEmbeddingWrapper，返回固定维度的随机向量。"""
    with mock.patch("app.ingestion.pipeline.DashScopeEmbeddingWrapper") as MockEmbedding:
        instance = MockEmbedding.return_value
        # get_text_embedding_batch 返回与输入数量一致的向量列表
        def fake_batch(texts, show_progress=False):
            return [[0.1] * 1024 for _ in range(len(texts))]
        instance.get_text_embedding_batch = fake_batch
        yield instance


@pytest.fixture
def mock_vector_store():
    """Mock ChromaVectorStore，记录 upsert/delete 调用。"""
    with mock.patch("app.ingestion.pipeline.ChromaVectorStore") as MockStore:
        instance = MockStore.return_value
        instance._documents = []
        instance._deleted_ids = []
        instance._stored_metadata = {}  # id -> metadata 映射，用于模拟 get 查询

        # 模拟 Chroma collection 的 get 方法（用于幂等删除）
        mock_collection = mock.MagicMock()

        def fake_collection_get(where=None, include=None):
            """根据 where 条件查找已存储的文档 ID。"""
            if where and "book" in where:
                book_name = where["book"]
                matching_ids = [
                    doc_id
                    for doc_id, meta in instance._stored_metadata.items()
                    if meta.get("book") == book_name
                ]
                return {"ids": matching_ids, "metadatas": []}
            return {"ids": [], "metadatas": []}

        mock_collection.get = fake_collection_get
        instance._collection = mock_collection

        def fake_upsert(docs):
            for doc in docs:
                instance._stored_metadata[doc.id] = doc.metadata
            instance._documents.extend(docs)

        def fake_delete(ids):
            instance._deleted_ids.extend(ids)
            for doc_id in ids:
                instance._stored_metadata.pop(doc_id, None)

        def fake_count():
            return len(instance._documents)

        instance.upsert = fake_upsert
        instance.delete = fake_delete
        instance.count = fake_count
        yield instance


@pytest.fixture
def mock_reader():
    """Mock MathPDFReader，返回预设的 Document 列表。"""
    with mock.patch("app.ingestion.pipeline.MathPDFReader") as MockReader:
        from llama_index.core import Document

        def fake_load_data(file_path, book=""):
            # 根据文件路径生成不同的文档内容
            docs = [
                Document(
                    text="第一章 集合与函数\n1.1 集合的概念\n"
                    "集合是数学中的一个基本概念。"
                    "设A是一个集合，x是集合A的元素，记作x∈A。",
                    metadata={"page": 1, "book": book or Path(file_path).stem},
                ),
                Document(
                    text="1.2 集合的表示方法\n"
                    "列举法：把集合的元素一一列举出来。"
                    "描述法：用确定的条件表示某些对象属于这个集合。",
                    metadata={"page": 2, "book": book or Path(file_path).stem},
                ),
            ]
            return docs

        instance = MockReader.return_value
        instance.load_data = fake_load_data
        yield instance


def _create_fake_pdf(directory: str, name: str) -> str:
    """在目录中创建一个假的 PDF 文件（空文件）。"""
    path = os.path.join(directory, name)
    Path(path).touch()
    return path


def _create_fake_pdfs(directory: str, names: List[str]) -> List[str]:
    """在目录中创建多个假的 PDF 文件。"""
    return [_create_fake_pdf(directory, n) for n in names]


# ---------------------------------------------------------------------------
# 测试：正常场景
# ---------------------------------------------------------------------------


class TestSingleBookIngestion:
    """单本书入库测试。"""

    def test_single_book_ingestion_no_error(
        self, tmp_dirs, mock_embedding, mock_vector_store, mock_reader
    ):
        """正常：单本书入库无报错，chunk 数 > 0。"""
        _create_fake_pdf(tmp_dirs["raw_dir"], "选择性必修第三册.pdf")

        pipeline = IngestionPipeline(
            raw_dir=tmp_dirs["raw_dir"],
            chroma_dir=tmp_dirs["chroma_dir"],
        )

        # Mock 图片提取相关方法
        fake_image_map = {
            1: f"{tmp_dirs['tmp_root']}/images/选择性必修第三册/page_1.png",
            2: f"{tmp_dirs['tmp_root']}/images/选择性必修第三册/page_2.png",
        }
        with mock.patch.object(pipeline, "_extract_images", return_value="/tmp/fake"):
            with mock.patch.object(pipeline, "_build_image_map", return_value=fake_image_map):
                with mock.patch.object(pipeline, "_commit_images"):
                    result = pipeline.ingest_book("选择性必修第三册")

        assert result["status"] == "success"
        assert result["chunk_count"] > 0
        assert result["book"] == "选择性必修第三册"

    def test_single_book_stores_chunks_with_metadata(
        self, tmp_dirs, mock_embedding, mock_vector_store, mock_reader
    ):
        """正常：每个 chunk 的元数据字段完整。"""
        _create_fake_pdf(tmp_dirs["raw_dir"], "选择性必修第三册.pdf")

        pipeline = IngestionPipeline(
            raw_dir=tmp_dirs["raw_dir"],
            chroma_dir=tmp_dirs["chroma_dir"],
        )

        fake_image_map = {
            1: f"{tmp_dirs['tmp_root']}/images/选择性必修第三册/page_1.png",
            2: f"{tmp_dirs['tmp_root']}/images/选择性必修第三册/page_2.png",
        }
        with mock.patch.object(pipeline, "_extract_images", return_value="/tmp/fake"):
            with mock.patch.object(pipeline, "_build_image_map", return_value=fake_image_map):
                with mock.patch.object(pipeline, "_commit_images"):
                    result = pipeline.ingest_book("选择性必修第三册")

        assert result["status"] == "success"
        # 检查存储的文档元数据字段完整性
        docs = mock_vector_store._documents
        assert len(docs) > 0
        for doc in docs:
            metadata = doc.metadata
            assert "book" in metadata
            assert "chunk_type" in metadata
            assert "page" in metadata
            assert "image_path" in metadata
            assert metadata["book"] == "选择性必修第三册"


class TestAllBooksIngestion:
    """全部入库测试。"""

    def test_ingest_all_books(
        self, tmp_dirs, mock_embedding, mock_vector_store, mock_reader
    ):
        """正常：全部入库后 Chroma 可查询（通过 count 验证）。"""
        books = [
            "选择性必修第三册",
            "选择性必修第二册",
            "必修第一册",
            "必修第二册",
            "必修第三册",
        ]
        for book in books:
            _create_fake_pdf(tmp_dirs["raw_dir"], f"{book}.pdf")

        pipeline = IngestionPipeline(
            raw_dir=tmp_dirs["raw_dir"],
            chroma_dir=tmp_dirs["chroma_dir"],
        )

        fake_image_map = {
            1: f"{tmp_dirs['tmp_root']}/images/book/page_1.png",
            2: f"{tmp_dirs['tmp_root']}/images/book/page_2.png",
        }
        with mock.patch.object(pipeline, "_extract_images", return_value="/tmp/fake"):
            with mock.patch.object(pipeline, "_build_image_map", return_value=fake_image_map):
                with mock.patch.object(pipeline, "_commit_images"):
                    result = pipeline.ingest_all()

        assert result["status"] == "success"
        assert result["total_books"] == 5
        assert result["total_chunks"] > 0
        assert mock_vector_store.count() > 0


# ---------------------------------------------------------------------------
# 测试：边界场景
# ---------------------------------------------------------------------------


class TestIdempotentIngestion:
    """幂等处理测试。"""

    def test_duplicate_ingestion_is_idempotent(
        self, tmp_dirs, mock_embedding, mock_vector_store, mock_reader
    ):
        """边界：已入库的书籍重复入库（幂等处理，先删除再插入）。"""
        _create_fake_pdf(tmp_dirs["raw_dir"], "选择性必修第三册.pdf")

        pipeline = IngestionPipeline(
            raw_dir=tmp_dirs["raw_dir"],
            chroma_dir=tmp_dirs["chroma_dir"],
        )

        fake_image_map = {
            1: f"{tmp_dirs['tmp_root']}/images/选择性必修第三册/page_1.png",
            2: f"{tmp_dirs['tmp_root']}/images/选择性必修第三册/page_2.png",
        }
        with mock.patch.object(pipeline, "_extract_images", return_value="/tmp/fake"):
            with mock.patch.object(pipeline, "_build_image_map", return_value=fake_image_map):
                with mock.patch.object(pipeline, "_commit_images"):
                    # 第一次入库
                    result1 = pipeline.ingest_book("选择性必修第三册")
                    first_count = result1["chunk_count"]
                    first_docs_count = len(mock_vector_store._documents)

                    # 第二次入库（应先删除旧数据再插入）
                    result2 = pipeline.ingest_book("选择性必修第三册")
                    second_count = result2["chunk_count"]

        assert result1["status"] == "success"
        assert result2["status"] == "success"
        # chunk 数量应一致（幂等）
        assert first_count == second_count
        # 应该先删除旧数据再插入，所以 deleted_ids 不为空
        assert len(mock_vector_store._deleted_ids) > 0


# ---------------------------------------------------------------------------
# 测试：异常场景
# ---------------------------------------------------------------------------


class TestCorruptedPdfHandling:
    """PDF 文件损坏时跳过并记录错误，不中断整体流水线。"""

    def test_corrupted_pdf_skipped(
        self, tmp_dirs, mock_embedding, mock_vector_store
    ):
        """异常：PDF 文件损坏时跳过并记录错误，不中断整体流水线。"""
        from llama_index.core import Document

        # 创建一个损坏的 PDF 文件
        corrupted_path = os.path.join(tmp_dirs["raw_dir"], "损坏的书.pdf")
        with open(corrupted_path, "w") as f:
            f.write("this is not a valid PDF file")

        # 创建一个正常的 PDF 文件
        _create_fake_pdf(tmp_dirs["raw_dir"], "正常的书.pdf")

        # 创建 mock reader，按文件名区分行为
        mock_reader = mock.MagicMock()

        def fake_load_data(file_path, book=""):
            if "损坏" in str(file_path):
                raise RuntimeError("PDF 文件损坏")
            return [
                Document(
                    text="正常内容。\n第一章 基础概念。",
                    metadata={"page": 1, "book": book or "正常的书"},
                ),
            ]

        mock_reader.load_data = fake_load_data

        pipeline = IngestionPipeline(
            raw_dir=tmp_dirs["raw_dir"],
            chroma_dir=tmp_dirs["chroma_dir"],
            reader=mock_reader,
        )

        fake_image_map = {
            1: f"{tmp_dirs['tmp_root']}/images/book/page_1.png",
        }
        with mock.patch.object(pipeline, "_extract_images", return_value="/tmp/fake"):
            with mock.patch.object(pipeline, "_build_image_map", return_value=fake_image_map):
                with mock.patch.object(pipeline, "_commit_images"):
                    result = pipeline.ingest_all()

        # 损坏的书被跳过，正常的书入库成功
        # 有部分失败时 status 为 "partial"，但整体流水线不中断
        assert result["status"] in ("success", "partial")
        assert result["failed_books"] == 1
        assert result["total_books"] == 2
        assert result["total_chunks"] > 0


class TestEmbeddingTimeoutRetry:
    """Embedding API 超时时重试机制。"""

    def test_embedding_timeout_retried(
        self, tmp_dirs, mock_vector_store, mock_reader
    ):
        """异常：Embedding API 超时时重试后成功。"""
        _create_fake_pdf(tmp_dirs["raw_dir"], "测试书.pdf")

        call_count = {"n": 0}

        with mock.patch("app.ingestion.pipeline.DashScopeEmbeddingWrapper") as MockEmb:
            instance = MockEmb.return_value

            def fake_batch(texts, show_progress=False):
                call_count["n"] += 1
                if call_count["n"] == 1:
                    raise TimeoutError("DashScope API timeout")
                return [[0.1] * 1024 for _ in range(len(texts))]

            instance.get_text_embedding_batch = fake_batch

            pipeline = IngestionPipeline(
                raw_dir=tmp_dirs["raw_dir"],
                chroma_dir=tmp_dirs["chroma_dir"],
            )

            fake_image_map = {
                1: f"{tmp_dirs['tmp_root']}/images/测试书/page_1.png",
                2: f"{tmp_dirs['tmp_root']}/images/测试书/page_2.png",
            }
            with mock.patch.object(pipeline, "_extract_images", return_value="/tmp/fake"):
                with mock.patch.object(pipeline, "_build_image_map", return_value=fake_image_map):
                    with mock.patch.object(pipeline, "_commit_images"):
                        result = pipeline.ingest_book("测试书")

        # 重试后成功
        assert result["status"] == "success"
        assert call_count["n"] >= 2  # 至少调用两次（第一次超时，第二次成功）

    def test_embedding_all_retries_exhausted(
        self, tmp_dirs, mock_vector_store, mock_reader
    ):
        """异常：Embedding API 持续超时，所有重试耗尽后跳过该书。"""
        _create_fake_pdf(tmp_dirs["raw_dir"], "坏书.pdf")

        with mock.patch("app.ingestion.pipeline.DashScopeEmbeddingWrapper") as MockEmb:
            instance = MockEmb.return_value

            def fake_batch(texts, show_progress=False):
                raise TimeoutError("DashScope API timeout")

            instance.get_text_embedding_batch = fake_batch

            pipeline = IngestionPipeline(
                raw_dir=tmp_dirs["raw_dir"],
                chroma_dir=tmp_dirs["chroma_dir"],
            )
            result = pipeline.ingest_book("坏书")

        # 所有重试耗尽，该书入库失败
        assert result["status"] == "failed"


class TestProgressLogging:
    """进度日志测试。"""

    def test_progress_logging_output(
        self, tmp_dirs, mock_embedding, mock_vector_store, mock_reader, caplog
    ):
        """正常：有进度日志输出，包含当前步骤和进度百分比。"""
        import logging

        _create_fake_pdf(tmp_dirs["raw_dir"], "测试书.pdf")

        pipeline = IngestionPipeline(
            raw_dir=tmp_dirs["raw_dir"],
            chroma_dir=tmp_dirs["chroma_dir"],
        )

        with caplog.at_level(logging.INFO, logger="app.ingestion.pipeline"):
            fake_image_map = {
                1: f"{tmp_dirs['tmp_root']}/images/测试书/page_1.png",
                2: f"{tmp_dirs['tmp_root']}/images/测试书/page_2.png",
            }
            with mock.patch.object(pipeline, "_extract_images", return_value="/tmp/fake"):
                with mock.patch.object(pipeline, "_build_image_map", return_value=fake_image_map):
                    with mock.patch.object(pipeline, "_commit_images"):
                        pipeline.ingest_book("测试书")

        # 检查日志中包含关键进度信息
        log_messages = [r.message for r in caplog.records]
        assert any("读取" in msg or "read" in msg.lower() for msg in log_messages)
        assert any(
            "入库完成" in msg or "完成" in msg or "success" in msg.lower()
            for msg in log_messages
        )


class TestBookNotFound:
    """书籍不存在测试。"""

    def test_book_not_found_in_raw_dir(
        self, tmp_dirs, mock_embedding, mock_vector_store
    ):
        """异常：请求入库的书籍在 raw 目录中不存在。"""
        pipeline = IngestionPipeline(
            raw_dir=tmp_dirs["raw_dir"],
            chroma_dir=tmp_dirs["chroma_dir"],
        )
        result = pipeline.ingest_book("不存在的书")

        assert result["status"] == "skipped"
        assert result["chunk_count"] == 0
