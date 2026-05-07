"""
BM25 Retriever（jieba 分词）模块。

基于 jieba 分词实现 BM25 检索，与 LlamaIndex Retriever 接口适配。
支持中文数学文本的关键词匹配。

核心功能：
  - 使用 jieba 进行中文分词
  - 实现标准 BM25Okapi 算法
  - 接受文档列表作为输入构建倒排索引
  - retrieve(query, top_k) 返回 List[RetrievalResult]

约束：
  - 不直接依赖 Chroma，通过文档列表构建索引
  - 模块放在 backend/app/rag/retrievers/ 下
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

import jieba

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class RetrievalResult:
    """
    BM25 检索结果数据结构。

    Attributes:
        chunk_id: 文档块唯一标识符。
        text: 文档块文本内容。
        score: BM25 相关性分数。
        metadata: 文档块元数据。
    """

    chunk_id: str
    text: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 分词函数
# ---------------------------------------------------------------------------


def tokenize(text: str) -> List[str]:
    """
    使用 jieba 对文本进行分词。

    对数学文本做了以下处理：
      - 过滤空白字符
      - 保留中文词汇和数学术语
      - 过滤单字符标点和空白

    Args:
        text: 待分词文本。

    Returns:
        分词结果列表（已过滤空白和短标点）。
    """
    if not text or not text.strip():
        return []

    tokens = jieba.lcut(text)

    # 过滤空白和单字符标点，保留有效 token
    filtered = []
    for t in tokens:
        t = t.strip()
        if not t:
            continue
        # 过滤单字符标点
        if len(t) == 1 and not t.isalnum():
            continue
        filtered.append(t)

    return filtered


# ---------------------------------------------------------------------------
# BM25Okapi 实现
# ---------------------------------------------------------------------------


class BM25Retriever:
    """
    基于 jieba 分词的 BM25 检索器。

    使用标准 BM25Okapi 算法，接受文档列表作为输入构建倒排索引。
    不直接依赖 Chroma，可从 ChromaVectorStore 的全量数据构建索引。

    Args:
        documents: 文档列表，每个元素为 dict，含 chunk_id, text, metadata。
        k1: BM25 参数 k1，控制词频饱和度。默认 1.5。
        b: BM25 参数 b，控制文档长度归一化。默认 0.75。
    """

    def __init__(
        self,
        documents: List[Dict[str, Any]],
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self._k1 = k1
        self._b = b
        self._documents = documents
        self._doc_count = len(documents)

        # 文档分词结果
        self._doc_tokens: List[List[str]] = []
        # 文档长度（token 数量）
        self._doc_lengths: List[int] = []
        # 平均文档长度
        self._avg_dl: float = 0.0
        # 倒排索引：token -> 出现该 token 的文档索引集合
        self._inverted_index: Dict[str, Set[int]] = {}
        # 每个 token 的 IDF 值
        self._idf: Dict[str, float] = {}
        # 每个文档中各 token 的词频
        self._term_freqs: List[Dict[str, int]] = []

        if self._doc_count > 0:
            self._build_index()

    # ---- 公共属性 ----

    @property
    def doc_count(self) -> int:
        """返回索引中的文档数量。"""
        return self._doc_count

    @property
    def k1(self) -> float:
        """返回 BM25 参数 k1。"""
        return self._k1

    @property
    def b(self) -> float:
        """返回 BM25 参数 b。"""
        return self._b

    # ---- 索引构建 ----

    def _build_index(self) -> None:
        """从文档列表构建倒排索引和 BM25 参数。"""
        # 1. 对每个文档分词
        for i, doc in enumerate(self._documents):
            tokens = tokenize(doc["text"])
            self._doc_tokens.append(tokens)
            self._doc_lengths.append(len(tokens))

            # 计算词频
            tf: Dict[str, int] = {}
            for token in tokens:
                tf[token] = tf.get(token, 0) + 1
                # 构建倒排索引
                if token not in self._inverted_index:
                    self._inverted_index[token] = set()
                self._inverted_index[token].add(i)

            self._term_freqs.append(tf)

        # 2. 计算平均文档长度
        self._avg_dl = sum(self._doc_lengths) / self._doc_count if self._doc_count > 0 else 0.0

        # 3. 计算 IDF
        for token, doc_ids in self._inverted_index.items():
            df = len(doc_ids)
            # 标准 BM25 IDF 公式
            self._idf[token] = math.log(
                (self._doc_count - df + 0.5) / (df + 0.5) + 1.0
            )

        logger.info(
            "BM25 索引构建完成: docs=%d, vocab=%d, avg_dl=%.1f",
            self._doc_count,
            len(self._inverted_index),
            self._avg_dl,
        )

    # ---- 检索 ----

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
    ) -> List[RetrievalResult]:
        """
        使用 BM25 算法检索与查询最相关的文档。

        Args:
            query: 查询文本。
            top_k: 返回的最大结果数。

        Returns:
            检索结果列表，按 score 降序排列。
            每个结果包含 chunk_id, text, score, metadata。
        """
        # 边界处理
        if top_k <= 0 or not query or not query.strip() or self._doc_count == 0:
            return []

        # 对查询分词
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        # 计算每个文档的 BM25 分数
        scores: List[tuple] = []  # (doc_index, score)
        for i in range(self._doc_count):
            score = self._compute_bm25_score(i, query_tokens)
            if score > 0:
                scores.append((i, score))

        # 按 score 降序排序
        scores.sort(key=lambda x: x[1], reverse=True)

        # 截取 top_k
        top_scores = scores[:top_k]

        # 构建结果
        results: List[RetrievalResult] = []
        for doc_idx, score in top_scores:
            doc = self._documents[doc_idx]
            results.append(
                RetrievalResult(
                    chunk_id=doc["chunk_id"],
                    text=doc["text"],
                    score=float(score),
                    metadata=doc.get("metadata", {}),
                )
            )

        return results

    def _compute_bm25_score(
        self,
        doc_idx: int,
        query_tokens: List[str],
    ) -> float:
        """
        计算单个文档对查询的 BM25 分数。

        使用 BM25Okapi 公式：
          score(D, Q) = Σ IDF(qi) * (f(qi, D) * (k1 + 1)) / (f(qi, D) + k1 * (1 - b + b * |D| / avgdl))

        Args:
            doc_idx: 文档索引。
            query_tokens: 查询分词结果。

        Returns:
            BM25 分数。
        """
        score = 0.0
        dl = self._doc_lengths[doc_idx]
        tf_dict = self._term_freqs[doc_idx]

        for token in query_tokens:
            if token not in self._idf:
                continue

            idf = self._idf[token]
            tf = tf_dict.get(token, 0)

            if tf == 0:
                continue

            # BM25Okapi TF 部分
            numerator = tf * (self._k1 + 1)
            denominator = tf + self._k1 * (
                1 - self._b + self._b * dl / self._avg_dl
            ) if self._avg_dl > 0 else tf + self._k1

            score += idf * numerator / denominator

        return score
