"""
入库流水线编排模块。

整合 MathPDFReader + StructureParser + MathChunker + Embedding + Chroma，
编排完整的入库流水线：read -> parse structure -> chunk -> embed -> store。

支持单本书或全部入库，具有以下特性：
  - 幂等处理：已入库的书籍先删除旧数据再重新插入
  - 容错：单本书失败不中断整体流水线
  - 进度日志：输出当前步骤和进度百分比
  - Embedding 重试：指数退避重试机制
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import settings
from app.rag.chunkers.math_chunker import ChunkData, chunk_math_text
from app.rag.embeddings import DashScopeEmbeddingWrapper
from app.rag.readers.math_pdf_reader import MathPDFReader
from app.rag.vector_store import ChromaVectorStore, Document

logger = logging.getLogger(__name__)

# Embedding 重试配置
_EMBEDDING_MAX_RETRIES = 3
_EMBEDDING_BASE_BACKOFF = 1.0


class IngestionPipeline:
    """
    入库流水线编排器。

    编排完整流程：
      1. 读取 PDF（MathPDFReader）
      2. 切割文本（chunk_math_text，内含 parse_sections）
      3. 生成嵌入向量（DashScopeEmbeddingWrapper）
      4. 存入向量数据库（ChromaVectorStore）

    Args:
        raw_dir: PDF 文件目录，默认从 settings.DATA_RAW_DIR 读取。
        chroma_dir: Chroma 持久化目录，默认从 settings.CHROMA_PERSIST_DIR 读取。
        collection_name: Chroma 集合名称，默认从 settings.CHROMA_COLLECTION_NAME 读取。
        embedding: 可选的 Embedding 实例（便于测试注入）。
        vector_store: 可选的 VectorStore 实例（便于测试注入）。
        reader: 可选的 Reader 实例（便于测试注入）。
    """

    def __init__(
        self,
        raw_dir: Optional[str] = None,
        chroma_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
        embedding: Optional[DashScopeEmbeddingWrapper] = None,
        vector_store: Optional[ChromaVectorStore] = None,
        reader: Optional[MathPDFReader] = None,
    ):
        self._raw_dir = raw_dir or settings.DATA_RAW_DIR
        self._chroma_dir = chroma_dir or settings.CHROMA_PERSIST_DIR
        self._collection_name = collection_name or settings.CHROMA_COLLECTION_NAME

        self._reader = reader or MathPDFReader()
        self._embedding = embedding or DashScopeEmbeddingWrapper()
        self._vector_store = vector_store or ChromaVectorStore(
            persist_dir=self._chroma_dir,
            collection_name=self._collection_name,
        )

    def _find_pdf(self, book_name: str) -> Optional[str]:
        """
        在 raw_dir 中查找匹配的 PDF 文件。

        匹配规则：文件名（不含扩展名）等于 book_name。

        Args:
            book_name: 书名（如 "选择性必修第三册"）。

        Returns:
            PDF 文件完整路径，未找到则返回 None。
        """
        raw_path = Path(self._raw_dir)
        if not raw_path.exists():
            return None

        # 精确匹配
        target = raw_path / f"{book_name}.pdf"
        if target.exists():
            return str(target)

        return None

    def _list_available_books(self) -> List[str]:
        """
        列出 raw_dir 中所有可用的 PDF 书籍。

        Returns:
            书名列表（不含 .pdf 后缀）。
        """
        raw_path = Path(self._raw_dir)
        if not raw_path.exists():
            return []

        return [f.stem for f in sorted(raw_path.glob("*.pdf"))]

    def _read_pdf(self, pdf_path: str, book_name: str) -> List[Any]:
        """
        步骤 1：读取 PDF，返回 Document 列表。

        Args:
            pdf_path: PDF 文件路径。
            book_name: 书名。

        Returns:
            LlamaIndex Document 列表。

        Raises:
            Exception: PDF 读取失败时。
        """
        logger.info("[读取] 开始读取 PDF: %s (%s)", book_name, pdf_path)
        documents = self._reader.load_data(file_path=Path(pdf_path), book=book_name)
        logger.info("[读取] 完成，共 %d 页", len(documents))
        return documents

    def _chunk_documents(
        self, documents: List[Any], book_name: str
    ) -> List[ChunkData]:
        """
        步骤 2：将 Document 列表切割为 ChunkData 列表。

        每个 Document（代表一页）独立切割。

        Args:
            documents: LlamaIndex Document 列表。
            book_name: 书名。

        Returns:
            ChunkData 列表。
        """
        logger.info("[切割] 开始切割 %d 页文档", len(documents))
        all_chunks: List[ChunkData] = []

        for i, doc in enumerate(documents):
            page = doc.metadata.get("page", i + 1)
            text = doc.text

            if not text or not text.strip():
                continue

            chunks = chunk_math_text(
                text=text,
                book=book_name,
                page=page,
            )
            all_chunks.extend(chunks)

            progress_pct = (i + 1) / len(documents) * 100
            logger.info(
                "[切割] 页 %d/%d (%.0f%%)，本页 %d chunks",
                i + 1,
                len(documents),
                progress_pct,
                len(chunks),
            )

        logger.info("[切割] 完成，共 %d chunks", len(all_chunks))
        return all_chunks

    def _embed_chunks(self, chunks: List[ChunkData]) -> List[Document]:
        """
        步骤 3：为 chunks 生成嵌入向量。

        使用 DashScopeEmbeddingWrapper 批量生成向量，
        内置指数退避重试机制。

        Args:
            chunks: ChunkData 列表。

        Returns:
            向量存储 Document 列表（含 embedding）。

        Raises:
            TimeoutError: 重试耗尽后抛出。
        """
        if not chunks:
            return []

        logger.info("[嵌入] 开始生成嵌入向量，共 %d chunks", len(chunks))
        texts = [chunk.text for chunk in chunks]

        # 带重试的批量嵌入
        embeddings = self._embed_with_retry(texts)

        documents = []
        for chunk, embedding in zip(chunks, embeddings):
            documents.append(
                Document(
                    id=chunk.chunk_id,
                    text=chunk.text,
                    embedding=embedding,
                    metadata=chunk.metadata,
                )
            )

        logger.info("[嵌入] 完成，共 %d 向量", len(documents))
        return documents

    def _embed_with_retry(self, texts: List[str]) -> List[List[float]]:
        """
        带指数退避重试的批量嵌入调用。

        Args:
            texts: 待嵌入的文本列表。

        Returns:
            嵌入向量列表。

        Raises:
            TimeoutError: 重试耗尽后抛出。
        """
        last_exception: Optional[Exception] = None

        for attempt in range(_EMBEDDING_MAX_RETRIES):
            try:
                return self._embedding.get_text_embedding_batch(texts)
            except (TimeoutError, Exception) as exc:
                last_exception = exc
                if attempt < _EMBEDDING_MAX_RETRIES - 1:
                    backoff = _EMBEDDING_BASE_BACKOFF * (2 ** attempt)
                    logger.warning(
                        "[嵌入] 调用失败 (attempt %d/%d): %s, %.1fs 后重试",
                        attempt + 1,
                        _EMBEDDING_MAX_RETRIES,
                        exc,
                        backoff,
                    )
                    time.sleep(backoff)
                else:
                    logger.error(
                        "[嵌入] 重试耗尽 (%d 次): %s",
                        _EMBEDDING_MAX_RETRIES,
                        exc,
                    )

        raise last_exception  # type: ignore[misc]

    def _store_documents(self, documents: List[Document], book_name: str) -> None:
        """
        步骤 4：将文档存入向量数据库。

        幂等处理：先删除该书所有旧数据，再插入新数据。

        Args:
            documents: 向量存储 Document 列表。
            book_name: 书名（用于删除旧数据）。
        """
        if not documents:
            return

        # 幂等处理：先删除该书已有的数据
        self._delete_book_data(book_name)

        logger.info("[存储] 开始存储 %d documents", len(documents))

        # 分批存储，每批最多 100 条
        batch_size = 100
        for start in range(0, len(documents), batch_size):
            batch = documents[start : start + batch_size]
            self._vector_store.upsert(batch)

            progress_pct = min(
                (start + batch_size) / len(documents) * 100, 100
            )
            logger.info(
                "[存储] %d/%d (%.0f%%)",
                min(start + batch_size, len(documents)),
                len(documents),
                progress_pct,
            )

        logger.info("[存储] 完成")

    def _delete_book_data(self, book_name: str) -> None:
        """
        删除向量数据库中指定书籍的所有数据。

        通过 Chroma collection 的 get 方法按 metadata 过滤查询该书的所有 ID，
        然后批量删除。

        Args:
            book_name: 书名。
        """
        try:
            # 获取底层 Chroma collection 进行 where 查询
            collection = getattr(self._vector_store, "_collection", None)
            if collection is None:
                logger.warning("[幂等] 无法获取 collection 对象")
                return

            result = collection.get(
                where={"book": book_name},
                include=["metadatas"],
            )
            if result and result.get("ids"):
                ids_to_delete = result["ids"]
                if ids_to_delete:
                    self._vector_store.delete(ids_to_delete)
                    logger.info(
                        "[幂等] 删除旧数据: %s, %d 条",
                        book_name,
                        len(ids_to_delete),
                    )
        except Exception as exc:
            logger.warning("[幂等] 删除旧数据失败: %s, %s", book_name, exc)

    def ingest_book(self, book_name: str) -> Dict[str, Any]:
        """
        入库单本书。

        流程：read -> chunk -> embed -> store

        Args:
            book_name: 书名（不含 .pdf 后缀）。

        Returns:
            结果字典，包含 status、book、chunk_count 等信息。
        """
        logger.info("=" * 60)
        logger.info("开始入库: %s", book_name)
        logger.info("=" * 60)

        # 查找 PDF 文件
        pdf_path = self._find_pdf(book_name)
        if pdf_path is None:
            logger.warning("未找到 PDF 文件: %s", book_name)
            return {
                "status": "skipped",
                "book": book_name,
                "chunk_count": 0,
                "error": "PDF 文件未找到",
            }

        try:
            # 步骤 1：读取 PDF
            documents = self._read_pdf(pdf_path, book_name)

            # 步骤 2：切割文本
            chunks = self._chunk_documents(documents, book_name)

            if not chunks:
                logger.warning("切割结果为空: %s", book_name)
                return {
                    "status": "success",
                    "book": book_name,
                    "chunk_count": 0,
                }

            # 步骤 3：生成嵌入向量
            vector_docs = self._embed_chunks(chunks)

            # 步骤 4：存入向量数据库
            self._store_documents(vector_docs, book_name)

            logger.info(
                "入库完成: %s, %d chunks", book_name, len(vector_docs)
            )

            return {
                "status": "success",
                "book": book_name,
                "chunk_count": len(vector_docs),
            }

        except (TimeoutError, Exception) as exc:
            logger.error("入库失败: %s, %s", book_name, exc)
            return {
                "status": "failed",
                "book": book_name,
                "chunk_count": 0,
                "error": str(exc),
            }

    def ingest_all(self) -> Dict[str, Any]:
        """
        入库 raw_dir 中的全部书籍。

        单本书失败不中断整体流水线。

        Returns:
            结果字典，包含 status、total_books、total_chunks、failed_books 等。
        """
        books = self._list_available_books()

        if not books:
            logger.warning("raw_dir 中没有找到 PDF 文件: %s", self._raw_dir)
            return {
                "status": "success",
                "total_books": 0,
                "total_chunks": 0,
                "failed_books": 0,
                "results": [],
            }

        logger.info("=" * 60)
        logger.info("开始全部入库: 共 %d 本书", len(books))
        logger.info("=" * 60)

        total_chunks = 0
        failed_books = 0
        results = []

        for i, book_name in enumerate(books):
            progress_pct = (i + 1) / len(books) * 100
            logger.info(
                "--- 书 %d/%d (%.0f%%): %s ---",
                i + 1,
                len(books),
                progress_pct,
                book_name,
            )

            result = self.ingest_book(book_name)
            results.append(result)

            if result["status"] == "success":
                total_chunks += result["chunk_count"]
            else:
                failed_books += 1

        overall_status = "success" if failed_books == 0 else "partial"
        if failed_books == len(books):
            overall_status = "failed"

        logger.info(
            "全部入库完成: %d/%d 本成功, %d chunks",
            len(books) - failed_books,
            len(books),
            total_chunks,
        )

        return {
            "status": overall_status,
            "total_books": len(books),
            "total_chunks": total_chunks,
            "failed_books": failed_books,
            "results": results,
        }
