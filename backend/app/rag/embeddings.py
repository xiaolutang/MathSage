"""
DashScope Embedding 封装模块。

支持两种 API：
  - TextEmbedding: text-embedding-v3 等纯文本模型
  - MultiModalEmbedding: tongyi-embedding-vision-* 等多模态模型

提供 DashScopeEmbeddingWrapper，集成 LlamaIndex BaseEmbedding 接口，
支持批量 embed、自动分批和指数退避重试。

配置通过 app.config.settings 统一管理：
  - settings.DASHSCOPE_API_KEY
  - settings.EMBEDDING_MODEL（默认 "tongyi-embedding-vision-flash"）
  - settings.EMBEDDING_DIMENSION（默认 768）
"""

from __future__ import annotations

import logging
import time
from typing import List, Optional

from dashscope import MultiModalEmbedding, TextEmbedding
from llama_index.core.embeddings import BaseEmbedding
from langchain_core.embeddings import Embeddings
from pydantic import Field

from app.config import settings

logger = logging.getLogger(__name__)

# DashScope API 单次最大文本数
_BATCH_SIZE = 6

# 重试配置
_MAX_RETRIES = 3
_BASE_BACKOFF_SECONDS = 1.0

# vision 模型前缀，这些模型使用 MultiModalEmbedding API
_VISION_MODEL_PREFIXES = ("tongyi-embedding-vision",)


def _is_vision_model(model_name: str) -> bool:
    """判断是否为多模态 vision 模型。"""
    return any(model_name.startswith(prefix) for prefix in _VISION_MODEL_PREFIXES)


class DashScopeEmbeddingWrapper(BaseEmbedding):
    """
    DashScope Embedding 的 LlamaIndex BaseEmbedding 封装。

    自动检测模型类型，选择 TextEmbedding 或 MultiModalEmbedding API。

    特性：
      - 继承 LlamaIndex BaseEmbedding，可直接用于 LlamaIndex 管线
      - 支持纯文本和多模态 embedding 模型
      - 支持单条 / 批量 embed
      - 批量超限时自动分批
      - 内置指数退避重试（最多 3 次）
    """

    api_key: str = Field(default="", description="DashScope API key")
    model_name: str = Field(default="tongyi-embedding-vision-flash", description="Embedding 模型名")
    dimension: int = Field(default=768, description="向量维度")

    def __init__(self, **kwargs):
        """
        初始化 Embedding 封装。

        参数从 app.config.settings 读取，也可通过 kwargs 覆盖。
        """
        kwargs.setdefault("api_key", settings.DASHSCOPE_API_KEY)
        kwargs.setdefault("model_name", settings.EMBEDDING_MODEL)
        kwargs.setdefault("dimension", settings.EMBEDDING_DIMENSION)
        super().__init__(**kwargs)

    # ------------------------------------------------------------------
    # 内部调用方法（带重试）
    # ------------------------------------------------------------------

    def _call_with_retry(self, texts: List[str]) -> List[List[float]]:
        """
        调用 DashScope Embedding API，带指数退避重试。

        自动根据模型名选择 TextEmbedding 或 MultiModalEmbedding API。

        Args:
            texts: 待 embed 的文本列表（1~BATCH_SIZE 条）。

        Returns:
            嵌入向量列表，顺序与输入一致。

        Raises:
            ValueError: API 返回业务错误。
            RuntimeError: 重试耗尽后仍然失败。
        """
        last_exception: Optional[Exception] = None
        use_vision = _is_vision_model(self.model_name)

        for attempt in range(_MAX_RETRIES):
            try:
                if use_vision:
                    # MultiModalEmbedding API: input 为 [{"text": "..."}] 格式
                    mm_input = [{"text": t} for t in texts]
                    response = MultiModalEmbedding.call(
                        model=self.model_name,
                        input=mm_input,
                        api_key=self.api_key,
                    )
                else:
                    # TextEmbedding API: input 为 ["...", "..."] 格式
                    response = TextEmbedding.call(
                        model=self.model_name,
                        input=texts,
                        api_key=self.api_key,
                    )

                if response.status_code != 200:
                    error_msg = getattr(response, "message", "Unknown error")
                    error_code = getattr(response, "code", "UNKNOWN")
                    raise ValueError(
                        f"DashScope API error: code={error_code}, "
                        f"message={error_msg}"
                    )

                embeddings_data = response.output["embeddings"]
                # TextEmbedding 返回带 text_index，MultiModalEmbedding 不带
                if embeddings_data and "text_index" in embeddings_data[0]:
                    embeddings_data.sort(key=lambda x: x["text_index"])
                return [item["embedding"] for item in embeddings_data]

            except ValueError:
                raise
            except Exception as exc:
                last_exception = exc
                if attempt < _MAX_RETRIES - 1:
                    backoff = _BASE_BACKOFF_SECONDS * (2 ** attempt)
                    logger.warning(
                        "DashScope embedding 调用失败 (attempt %d/%d): %s, "
                        "%.1fs 后重试",
                        attempt + 1,
                        _MAX_RETRIES,
                        exc,
                        backoff,
                    )
                    time.sleep(backoff)
                else:
                    logger.error(
                        "DashScope embedding 调用失败，已耗尽 %d 次重试: %s",
                        _MAX_RETRIES,
                        exc,
                    )

        raise last_exception  # type: ignore[misc]

    # ------------------------------------------------------------------
    # BaseEmbedding 抽象方法实现
    # ------------------------------------------------------------------

    def _get_text_embedding(self, text: str) -> List[float]:
        """获取单条文本的嵌入向量。"""
        results = self._call_with_retry([text])
        return results[0]

    def _get_query_embedding(self, query: str) -> List[float]:
        """获取查询文本的嵌入向量。"""
        return self._get_text_embedding(query)

    async def _aget_query_embedding(self, query: str) -> List[float]:
        """异步获取查询文本的嵌入向量（内部使用同步调用）。"""
        return self._get_text_embedding(query)

    # ------------------------------------------------------------------
    # 批量 embed
    # ------------------------------------------------------------------

    def get_text_embedding_batch(
        self,
        texts: List[str],
        show_progress: bool = False,
    ) -> List[List[float]]:
        """
        批量获取文本嵌入向量，自动分批。

        Args:
            texts: 待 embed 的文本列表。
            show_progress: 是否显示进度（暂未实现）。

        Returns:
            嵌入向量列表，顺序与输入一致。
        """
        if not texts:
            return []

        all_embeddings: List[List[float]] = []

        for start in range(0, len(texts), _BATCH_SIZE):
            batch = texts[start : start + _BATCH_SIZE]
            logger.debug(
                "Embedding batch %d-%d / %d",
                start,
                start + len(batch),
                len(texts),
            )
            batch_results = self._call_with_retry(batch)
            all_embeddings.extend(batch_results)

        return all_embeddings

    @classmethod
    def class_name(cls) -> str:
        """返回类名，供 LlamaIndex 序列化使用。"""
        return "DashScopeEmbeddingWrapper"


# ---------------------------------------------------------------------------
# LangChain Embeddings 适配器
# ---------------------------------------------------------------------------


class DashScopeLangChainEmb(Embeddings):
    """将 DashScopeEmbeddingWrapper 适配为 LangChain Embeddings 接口。

    用于评估脚本等需要 LangChain Embeddings 接口的场景。
    继承 langchain_core.embeddings.Embeddings 以通过 isinstance 检查。
    """

    def __init__(self) -> None:
        self._wrapper = DashScopeEmbeddingWrapper()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._wrapper.get_text_embedding_batch(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._wrapper.get_text_embedding(text)
