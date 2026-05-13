"""
Chroma VectorStore 封装模块。

提供 ChromaVectorStore，基于 chromadb PersistentClient 实现持久化存储，
支持 upsert/delete 操作和 cosine similarity 查询。

配置通过 app.config.settings 统一管理：
  - settings.CHROMA_PERSIST_DIR（默认 backend/data/chroma_db）
  - settings.CHROMA_COLLECTION_NAME（默认 "math_textbook"）
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import chromadb

from app.config import settings

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """
    向量存储文档数据结构。

    Attributes:
        id: 文档唯一标识符。
        text: 文档文本内容。
        embedding: 文档嵌入向量。
        metadata: 文档元数据（如 source、page 等）。
    """

    id: str
    text: str
    embedding: List[float]
    metadata: Dict[str, Any] = field(default_factory=dict)


class ChromaVectorStore:
    """
    Chroma 向量存储封装。

    基于 chromadb PersistentClient 实现持久化存储，
    支持 cosine similarity 查询（Chroma 默认距离度量）。

    Features:
      - 使用 PersistentClient 持久化到本地目录
      - upsert 支持幂等操作（相同 ID 覆盖更新）
      - query 支持返回 top-k 结果
      - delete 支持 按 ID 删除
    """

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
    ):
        """
        初始化 ChromaVectorStore。

        Args:
            persist_dir: 持久化目录路径，默认从 settings.CHROMA_PERSIST_DIR 读取。
            collection_name: 集合名称，默认从 settings.CHROMA_COLLECTION_NAME 读取。
        """
        self._persist_dir = persist_dir or settings.CHROMA_PERSIST_DIR
        self._collection_name = collection_name or settings.CHROMA_COLLECTION_NAME

        # 确保持久化目录存在
        os.makedirs(self._persist_dir, exist_ok=True)

        # 初始化 PersistentClient
        self._client = chromadb.PersistentClient(path=self._persist_dir)

        # 获取或创建集合（cosine similarity 是 Chroma 默认度量）
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
        )

        logger.info(
            "ChromaVectorStore 初始化完成: persist_dir=%s, collection=%s, count=%d",
            self._persist_dir,
            self._collection_name,
            self.count(),
        )

    @property
    def collection_name(self) -> str:
        """返回当前集合名称。"""
        return self._collection_name

    def count(self) -> int:
        """
        返回集合中的文档数量。

        Returns:
            文档数量。
        """
        return self._collection.count()

    def get_all_documents(self) -> List[Dict[str, Any]]:
        """
        获取集合中的全部文档（不含 embedding），用于构建 BM25 索引。

        Returns:
            文档列表，每个元素含 id、text、metadata。
        """
        if self.count() == 0:
            return []

        raw = self._collection.get(
            include=["documents", "metadatas"],
        )
        ids = raw.get("ids", [])
        documents = raw.get("documents", [])
        metadatas = raw.get("metadatas", [])

        results: List[Dict[str, Any]] = []
        for i, doc_id in enumerate(ids):
            results.append({
                "id": doc_id,
                "text": documents[i] if i < len(documents) else "",
                "metadata": metadatas[i] if i < len(metadatas) else {},
            })
        return results

    def upsert(self, documents: List[Document]) -> None:
        """
        插入或更新文档。

        相同 ID 的文档会被覆盖更新（幂等操作）。

        Args:
            documents: 文档列表，每个 Document 含 id, text, embedding, metadata。
        """
        if not documents:
            return

        ids = [doc.id for doc in documents]
        embeddings = [doc.embedding for doc in documents]
        texts = [doc.text for doc in documents]
        metadatas = [doc.metadata for doc in documents]

        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        logger.debug(
            "Upserted %d documents into collection '%s'",
            len(documents),
            self._collection_name,
        )

    def query(
        self,
        embedding: List[float],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        通过嵌入向量查询最相似的文档。

        使用 cosine similarity（Chroma 默认距离度量）。
        返回结果按距离升序排列（越相似排在前面）。

        Args:
            embedding: 查询嵌入向量。
            top_k: 返回的最大结果数。

        Returns:
            结果列表，每个结果包含:
              - id: 文档 ID
              - text: 文档文本
              - metadata: 文档元数据
              - distance: 距离分数
        """
        if self.count() == 0:
            return []

        raw_results = self._collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, self.count()),
            include=["documents", "metadatas", "distances"],
        )

        # 将 Chroma 返回的列式结果转换为行式列表
        results: List[Dict[str, Any]] = []
        ids = raw_results.get("ids", [[]])[0]
        documents = raw_results.get("documents", [[]])[0]
        metadatas = raw_results.get("metadatas", [[]])[0]
        distances = raw_results.get("distances", [[]])[0]

        for i in range(len(ids)):
            results.append(
                {
                    "id": ids[i],
                    "text": documents[i],
                    "metadata": metadatas[i],
                    "distance": distances[i],
                }
            )

        return results

    def get_by_ids(self, ids: List[str]) -> List[Dict[str, Any]]:
        """
        按 ID 列表获取文档（不含 embedding）。

        供 parent_promoter 等模块通过 ID 查找文档内容使用。
        对于不存在的 ID，不包含在返回结果中。

        Args:
            ids: 文档 ID 列表。

        Returns:
            文档列表，每个元素含 id、text、metadata。
        """
        if not ids:
            return []

        if self.count() == 0:
            return []

        raw = self._collection.get(
            ids=ids,
            include=["documents", "metadatas"],
        )
        raw_ids = raw.get("ids", [])
        documents = raw.get("documents", [])
        metadatas = raw.get("metadatas", [])

        results: List[Dict[str, Any]] = []
        for i, doc_id in enumerate(raw_ids):
            results.append({
                "id": doc_id,
                "text": documents[i] if i < len(documents) else "",
                "metadata": metadatas[i] if i < len(metadatas) else {},
            })
        return results

    def delete(self, ids: List[str]) -> None:
        """
        按 ID 删除文档。

        Args:
            ids: 要删除的文档 ID 列表。
        """
        if not ids:
            return

        self._collection.delete(ids=ids)

        logger.debug(
            "Deleted %d documents from collection '%s'",
            len(ids),
            self._collection_name,
        )
