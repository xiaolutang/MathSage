"""
DashScope Reranker 集成模块。

调用 DashScope Reranker API（gte-rerank 模型）对 RRF 融合结果重排，
返回 top-N 高质量 chunks。

核心功能：
  - DashScopeReranker 封装 DashScope TextReRank API
  - 输入 List[HybridResult]，输出 List[RerankResult]
  - RerankResult 包含 chunk_id, text, score, metadata
  - API 超时/异常时 fallback 到输入前 top_n 个结果（保留原始分数）
  - score 为 DashScope Reranker 返回的 relevance_score，可用于后续质量评估

约束：
  - 使用 DashScope TextReRank.call() 接口
  - 从构造函数注入 api_key（由调用方从 config.py 读取）
  - 所有 API 调用均可 mock
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List

from dashscope import TextReRank

from app.rag.retrievers.hybrid import HybridResult

logger = logging.getLogger(__name__)


def has_fallback_results(results: List[Any]) -> bool:
    """检测 reranker 结果是否走了 fallback。"""
    return any(result.metadata.get("_fallback") is True for result in results)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class RerankResult:
    """
    Reranker 重排结果数据结构。

    Attributes:
        chunk_id: 文档块唯一标识符。
        text: 文档块文本内容。
        score: Reranker 相关性分数（0~1）。
        metadata: 文档块元数据。
    """

    chunk_id: str
    text: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# DashScopeReranker
# ---------------------------------------------------------------------------


class DashScopeReranker:
    """
    DashScope Reranker：调用 gte-rerank 模型对检索结果重排。

    接收 HybridRetriever 输出的 HybridResult 列表，
    调用 DashScope TextReRank API 进行语义重排序，
    返回 top-N 个高质量结果（默认 top_n=8，由 config.RERANK_TOP_K 配置）。

    Fallback 策略：
      当 API 调用失败（超时、网络错误、非 200 响应等）时，
      直接返回输入列表的前 top_n 个结果，source 标记为 "fallback"。

    Args:
        api_key: DashScope API Key。
        model: Reranker 模型名，默认 "gte-rerank"。
        timeout: API 调用超时时间（秒），默认 10。
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gte-rerank",
        timeout: int = 10,
    ):
        self._api_key = api_key
        self._model = model
        self._timeout = timeout

    @property
    def model(self) -> str:
        """返回 Reranker 模型名。"""
        return self._model

    @property
    def timeout(self) -> int:
        """返回 API 超时时间。"""
        return self._timeout

    def rerank(
        self,
        query: str,
        documents: List[HybridResult],
        top_n: int = 8,
    ) -> List[RerankResult]:
        """
        对检索结果进行 Reranker 重排。

        步骤：
          1. 边界处理：空输入直接返回空列表
          2. 调用 DashScope TextReRank API
          3. 解析 API 响应，构建 RerankResult 列表
          4. API 失败时 fallback 到输入前 top_n 个

        Args:
            query: 用户查询文本。
            documents: HybridRetriever 输出的结果列表。
            top_n: 返回的最大结果数，默认 8。

        Returns:
            重排后的结果列表，按相关度降序排列。
        """
        # 边界处理：空输入
        if not documents:
            return []

        # 提取文本列表
        texts = [doc.text for doc in documents]

        try:
            # 调用 DashScope Reranker API
            response = TextReRank.call(
                model=self._model,
                query=query,
                documents=texts,
                top_n=min(top_n, len(documents)),
                return_documents=True,
                api_key=self._api_key,
                request_timeout=self._timeout,
            )

            # 检查响应状态
            if response.status_code != 200:
                logger.warning(
                    "DashScope Reranker API 返回非 200 状态码: "
                    "status=%s, code=%s, message=%s, fallback 到原始结果",
                    response.status_code,
                    getattr(response, "code", ""),
                    getattr(response, "message", ""),
                )
                return self._fallback(documents, top_n)

            # 解析重排结果
            return self._parse_response(response, documents)

        except (TimeoutError, ConnectionError, RuntimeError, Exception) as e:
            logger.warning(
                "DashScope Reranker API 调用异常: %s: %s, fallback 到原始结果",
                type(e).__name__,
                e,
            )
            return self._fallback(documents, top_n)

    def _parse_response(
        self,
        response: Any,
        documents: List[HybridResult],
    ) -> List[RerankResult]:
        """
        解析 DashScope Reranker API 响应。

        Args:
            response: DashScope ReRankResponse 对象。
            documents: 原始输入文档列表。

        Returns:
            重排后的 RerankResult 列表。
        """
        results: List[RerankResult] = []
        rerank_items = response.output.get("results", [])

        for item in rerank_items:
            index = item.get("index", 0)
            relevance_score = item.get("relevance_score", 0.0)

            if 0 <= index < len(documents):
                original = documents[index]
                results.append(
                    RerankResult(
                        chunk_id=original.chunk_id,
                        text=original.text,
                        score=relevance_score,
                        metadata=original.metadata,
                    )
                )

        return results

    def _fallback(
        self,
        documents: List[HybridResult],
        top_n: int,
    ) -> List[RerankResult]:
        """
        Fallback 策略：API 失败时返回输入前 top_n 个结果。

        保留原始 RRF 分数，source 标记为 "fallback"，
        确保后续质量评估仍可使用分数。

        Args:
            documents: 原始输入文档列表。
            top_n: 返回的最大结果数。

        Returns:
            前 top_n 个输入结果的 RerankResult 列表。
        """
        fallback_count = min(top_n, len(documents))
        results: List[RerankResult] = []

        for doc in documents[:fallback_count]:
            results.append(
                RerankResult(
                    chunk_id=doc.chunk_id,
                    text=doc.text,
                    score=doc.score,
                    metadata={
                        **doc.metadata,
                        "_fallback": True,
                        "_original_source": doc.source,
                    },
                )
            )

        return results
