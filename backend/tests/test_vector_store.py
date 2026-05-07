"""
B008: Chroma VectorStore 封装测试。

所有 Chroma 操作均使用临时目录，不依赖真实 data/chroma_db/。

测试覆盖：
  - 初始化 Chroma 集合并持久化到指定目录
  - upsert documents with metadata
  - cosine similarity 查询 top-k
  - 持久化后重启数据不丢失
  - delete documents
  - 空集合查询返回空结果
"""

from __future__ import annotations

import os
import shutil
import tempfile
from typing import List
from unittest import mock

import pytest


# ---------------------------------------------------------------------------
# 辅助数据结构
# ---------------------------------------------------------------------------

EMBEDDING_DIM = 8  # 测试用小维度，加速测试


def _make_embedding(seed: int) -> List[float]:
    """根据 seed 生成确定性嵌入向量。"""
    import numpy as np

    rng = np.random.RandomState(seed=seed)
    return rng.randn(EMBEDDING_DIM).astype("float32").tolist()


def _make_documents(count: int, prefix: str = "doc") -> list:
    """生成测试用 Document 列表。

    返回 list[dict]，每个含 id, text, embedding, metadata。
    """
    from app.rag.vector_store import Document

    docs = []
    for i in range(count):
        docs.append(
            Document(
                id=f"{prefix}-{i}",
                text=f"这是第 {i} 段文本内容，用于测试。",
                embedding=_make_embedding(seed=i + 100),
                metadata={
                    "source": f"chapter_{i % 3}",
                    "page": i + 1,
                    "title": f"测试文档 {i}",
                },
            )
        )
    return docs


# ---------------------------------------------------------------------------
# 测试：初始化集合与持久化
# ---------------------------------------------------------------------------


class TestInitCollection:
    """正常：能初始化 Chroma 集合并持久化到指定目录。"""

    def test_creates_persist_directory(self):
        """初始化后应创建持久化目录。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            persist_dir = os.path.join(tmpdir, "chroma_db")

            from app.rag.vector_store import ChromaVectorStore

            store = ChromaVectorStore(
                persist_dir=persist_dir,
                collection_name="test_collection",
            )

            # 目录应被创建
            assert os.path.isdir(persist_dir)

    def test_collection_name_correct(self):
        """应使用指定的集合名称。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            persist_dir = os.path.join(tmpdir, "chroma_db")

            from app.rag.vector_store import ChromaVectorStore

            store = ChromaVectorStore(
                persist_dir=persist_dir,
                collection_name="my_collection",
            )

            assert store.collection_name == "my_collection"

    def test_initial_count_is_zero(self):
        """新集合的文档数量应为 0。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            persist_dir = os.path.join(tmpdir, "chroma_db")

            from app.rag.vector_store import ChromaVectorStore

            store = ChromaVectorStore(
                persist_dir=persist_dir,
                collection_name="test_collection",
            )

            assert store.count() == 0


# ---------------------------------------------------------------------------
# 测试：upsert documents
# ---------------------------------------------------------------------------


class TestUpsertDocuments:
    """正常：支持 upsert documents with metadata。"""

    def test_upsert_single_document(self):
        """应能 upsert 单条文档。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            persist_dir = os.path.join(tmpdir, "chroma_db")

            from app.rag.vector_store import ChromaVectorStore

            store = ChromaVectorStore(
                persist_dir=persist_dir,
                collection_name="test_collection",
            )

            docs = _make_documents(1)
            store.upsert(docs)

            assert store.count() == 1

    def test_upsert_multiple_documents(self):
        """应能 upsert 多条文档。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            persist_dir = os.path.join(tmpdir, "chroma_db")

            from app.rag.vector_store import ChromaVectorStore

            store = ChromaVectorStore(
                persist_dir=persist_dir,
                collection_name="test_collection",
            )

            docs = _make_documents(5)
            store.upsert(docs)

            assert store.count() == 5

    def test_upsert_preserves_metadata(self):
        """upsert 后应能通过查询检索到元数据。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            persist_dir = os.path.join(tmpdir, "chroma_db")

            from app.rag.vector_store import ChromaVectorStore

            store = ChromaVectorStore(
                persist_dir=persist_dir,
                collection_name="test_collection",
            )

            docs = _make_documents(1)
            store.upsert(docs)

            # 用相同 embedding 查询
            results = store.query(embedding=docs[0].embedding, top_k=1)
            assert len(results) == 1
            assert results[0]["metadata"]["source"] == "chapter_0"
            assert results[0]["metadata"]["page"] == 1

    def test_upsert_is_idempotent(self):
        """相同 ID 的文档 upsert 应更新而非重复插入。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            persist_dir = os.path.join(tmpdir, "chroma_db")

            from app.rag.vector_store import ChromaVectorStore

            store = ChromaVectorStore(
                persist_dir=persist_dir,
                collection_name="test_collection",
            )

            docs = _make_documents(3)
            store.upsert(docs)
            assert store.count() == 3

            # 再次 upsert 相同 ID 但不同内容
            updated_docs = _make_documents(3)
            updated_docs[0].text = "更新后的文本"
            store.upsert(updated_docs)

            # 数量不变，但内容已更新
            assert store.count() == 3


# ---------------------------------------------------------------------------
# 测试：cosine similarity 查询 top-k
# ---------------------------------------------------------------------------


class TestQueryTopK:
    """正常：支持 cosine similarity 查询 top-k。"""

    def _create_store_with_docs(self, tmpdir: str):
        """辅助方法：创建 store 并插入文档。"""
        persist_dir = os.path.join(tmpdir, "chroma_db")

        from app.rag.vector_store import ChromaVectorStore

        store = ChromaVectorStore(
            persist_dir=persist_dir,
            collection_name="test_collection",
        )

        docs = _make_documents(10)
        store.upsert(docs)
        return store, docs

    def test_query_returns_top_k(self):
        """查询应返回指定数量的结果。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            store, docs = self._create_store_with_docs(tmpdir)

            results = store.query(embedding=docs[0].embedding, top_k=3)
            assert len(results) == 3

    def test_query_top_1(self):
        """top_k=1 应返回 1 条结果。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            store, docs = self._create_store_with_docs(tmpdir)

            results = store.query(embedding=docs[0].embedding, top_k=1)
            assert len(results) == 1

    def test_query_results_contain_required_fields(self):
        """查询结果应包含 id, text, metadata, distance。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            store, docs = self._create_store_with_docs(tmpdir)

            results = store.query(embedding=docs[0].embedding, top_k=1)
            result = results[0]

            assert "id" in result
            assert "text" in result
            assert "metadata" in result
            assert "distance" in result

    def test_query_best_match_is_same_document(self):
        """用文档自身的 embedding 查询，第一个结果应是该文档。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            store, docs = self._create_store_with_docs(tmpdir)

            results = store.query(embedding=docs[0].embedding, top_k=1)
            assert results[0]["id"] == docs[0].id

    def test_query_distances_sorted_ascending(self):
        """查询结果应按距离升序排列（越相似的排在前面）。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            store, docs = self._create_store_with_docs(tmpdir)

            results = store.query(embedding=docs[0].embedding, top_k=5)
            distances = [r["distance"] for r in results]
            assert distances == sorted(distances)

    def test_query_with_custom_embedding(self):
        """使用全新的 embedding 向量查询应正常工作。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            store, docs = self._create_store_with_docs(tmpdir)

            # 使用一个自定义向量
            custom_embedding = _make_embedding(999)
            results = store.query(embedding=custom_embedding, top_k=3)
            assert len(results) == 3


# ---------------------------------------------------------------------------
# 测试：持久化后重启数据不丢失
# ---------------------------------------------------------------------------


class TestPersistence:
    """正常：持久化后重启数据不丢失。"""

    def test_data_survives_restart(self):
        """关闭 store 后重新打开，数据应完整保留。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            persist_dir = os.path.join(tmpdir, "chroma_db")

            from app.rag.vector_store import ChromaVectorStore

            # 第一次写入
            store1 = ChromaVectorStore(
                persist_dir=persist_dir,
                collection_name="test_collection",
            )
            docs = _make_documents(5)
            store1.upsert(docs)
            assert store1.count() == 5

            # 模拟重启：创建新实例连接同一目录
            store2 = ChromaVectorStore(
                persist_dir=persist_dir,
                collection_name="test_collection",
            )
            assert store2.count() == 5

            # 验证能查到数据
            results = store2.query(embedding=docs[0].embedding, top_k=1)
            assert len(results) == 1
            assert results[0]["id"] == docs[0].id

    def test_metadata_survives_restart(self):
        """重启后元数据应完整保留。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            persist_dir = os.path.join(tmpdir, "chroma_db")

            from app.rag.vector_store import ChromaVectorStore

            # 写入
            store1 = ChromaVectorStore(
                persist_dir=persist_dir,
                collection_name="test_collection",
            )
            docs = _make_documents(1)
            store1.upsert(docs)

            # 重启
            store2 = ChromaVectorStore(
                persist_dir=persist_dir,
                collection_name="test_collection",
            )
            results = store2.query(embedding=docs[0].embedding, top_k=1)
            assert results[0]["metadata"]["source"] == "chapter_0"
            assert results[0]["metadata"]["page"] == 1
            assert results[0]["metadata"]["title"] == "测试文档 0"


# ---------------------------------------------------------------------------
# 测试：delete documents
# ---------------------------------------------------------------------------


class TestDeleteDocuments:
    """正常：支持 delete documents。"""

    def test_delete_single_document(self):
        """应能删除单条文档。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            persist_dir = os.path.join(tmpdir, "chroma_db")

            from app.rag.vector_store import ChromaVectorStore

            store = ChromaVectorStore(
                persist_dir=persist_dir,
                collection_name="test_collection",
            )

            docs = _make_documents(3)
            store.upsert(docs)
            assert store.count() == 3

            store.delete(["doc-0"])
            assert store.count() == 2

    def test_delete_multiple_documents(self):
        """应能删除多条文档。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            persist_dir = os.path.join(tmpdir, "chroma_db")

            from app.rag.vector_store import ChromaVectorStore

            store = ChromaVectorStore(
                persist_dir=persist_dir,
                collection_name="test_collection",
            )

            docs = _make_documents(5)
            store.upsert(docs)
            assert store.count() == 5

            store.delete(["doc-0", "doc-1", "doc-2"])
            assert store.count() == 2

    def test_deleted_document_not_in_query(self):
        """删除后查询不应返回已删除的文档。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            persist_dir = os.path.join(tmpdir, "chroma_db")

            from app.rag.vector_store import ChromaVectorStore

            store = ChromaVectorStore(
                persist_dir=persist_dir,
                collection_name="test_collection",
            )

            docs = _make_documents(3)
            store.upsert(docs)

            store.delete(["doc-0"])
            results = store.query(embedding=docs[0].embedding, top_k=10)
            ids = [r["id"] for r in results]
            assert "doc-0" not in ids


# ---------------------------------------------------------------------------
# 测试：空集合查询
# ---------------------------------------------------------------------------


class TestEmptyCollection:
    """边界：空集合查询返回空结果。"""

    def test_query_empty_collection(self):
        """空集合查询应返回空列表。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            persist_dir = os.path.join(tmpdir, "chroma_db")

            from app.rag.vector_store import ChromaVectorStore

            store = ChromaVectorStore(
                persist_dir=persist_dir,
                collection_name="test_collection",
            )

            results = store.query(embedding=_make_embedding(1), top_k=5)
            assert results == []


# ---------------------------------------------------------------------------
# 测试：从 config 读取配置
# ---------------------------------------------------------------------------


class TestConfigIntegration:
    """集成：验证从 config.py 读取默认配置。"""

    def test_default_from_settings(self):
        """默认参数应从 settings 读取。"""
        from app.config import settings

        assert settings.CHROMA_PERSIST_DIR is not None
        assert settings.CHROMA_COLLECTION_NAME is not None
        assert settings.CHROMA_COLLECTION_NAME == "math_textbook"
