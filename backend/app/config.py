"""
项目统一配置管理模块。

使用 pydantic-settings 管理所有外部配置项。
所有模块应通过 from app.config import settings 读取配置。

路径处理策略：
  默认值基于 backend/ 目录解析为绝对路径。
  若用户通过 .env 或环境变量传入相对路径，会在加载时自动
  基于 backend/ 目录解析为绝对路径，确保路径始终确定性。
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend 目录（所有路径的基准目录）
_BACKEND_DIR = Path(__file__).resolve().parent.parent

def _resolve_path(value: str) -> str:
    """将相对路径基于 _BACKEND_DIR 解析为绝对路径。"""
    p = Path(value)
    if not p.is_absolute():
        p = _BACKEND_DIR / p
    return str(p.resolve())


class Settings(BaseSettings):
    """
    应用全局配置。

    所有配置项通过环境变量或 .env 文件加载。
    必填项在缺失时会抛出 ValidationError。

    路径默认值基于 backend/ 目录解析为绝对路径，
    确保无论从哪个目录启动服务，路径都指向正确的位置。
    即使用户在 .env 中配置了相对路径，也会被自动规范化。
    """

    model_config = SettingsConfigDict(
        env_file=str(_BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---- API 配置 (newapi, OpenAI 兼容协议) ----
    NEWAPI_API_KEY: str
    NEWAPI_BASE_URL: str = "http://localhost:3000/v1"
    LLM_MODEL: str = "glm-5.1"
    LLM_MAX_TOKENS: int = 4096
    LLM_TEMPERATURE: float = 0.7

    # ---- DashScope 配置 ----
    DASHSCOPE_API_KEY: str
    EMBEDDING_MODEL: str = "tongyi-embedding-vision-flash"
    EMBEDDING_DIMENSION: int = 768
    OCR_MODEL: str = "qwen3.5-omni-plus"

    # ---- Chroma 配置 ----
    CHROMA_PERSIST_DIR: str = str(_BACKEND_DIR / "data" / "chroma_db")
    CHROMA_COLLECTION_NAME: str = "math_textbook"

    # ---- 数据路径 ----
    DATA_RAW_DIR: str = str(_BACKEND_DIR / "data" / "raw")
    DATA_PARSED_DIR: str = str(_BACKEND_DIR / "data" / "parsed")
    DATA_IMAGES_DIR: str = str(_BACKEND_DIR / "data" / "images")
    CONVERSATIONS_DB: str = str(_BACKEND_DIR / "data" / "conversations.db")
    CHECKPOINT_DB: str = str(_BACKEND_DIR / "data" / "checkpoints.db")
    SQLITE_TIMEOUT: float = 30.0

    # ---- Agent 配置 ----
    MAX_HISTORY_TURNS: int = 10
    RETRIEVAL_TOP_K: int = 30
    RERANK_TOP_K: int = 12
    RERANKER_TIMEOUT: int = 10
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50
    MAX_RETRY_COUNT: int = 2
    RETRIEVAL_SCORE_THRESHOLD: float = 0.6

    # ---- Promote 阶段 score 过滤 ----
    PROMOTE_SCORE_RATIO: float = 0.0

    # ---- Source Key Diversity 后处理 ----
    SOURCE_KEY_MAX_PER: int = 0  # 0=禁用

    # ---- RRF 融合参数 ----
    RRF_K: int = 20

    # ---- Langfuse 可观测性配置 ----
    LANGFUSE_PUBLIC_KEY: str = ""
    LANGFUSE_SECRET_KEY: str = ""
    LANGFUSE_HOST: str = "https://cloud.langfuse.com"

    # ---- API 服务配置 ----
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    CORS_ORIGINS: List[str] = ["http://localhost:5173", "http://localhost:3000"]

    # ---- 路径规范化验证器 ----

    @field_validator(
        "CHROMA_PERSIST_DIR",
        "DATA_RAW_DIR",
        "DATA_PARSED_DIR",
        "DATA_IMAGES_DIR",
        "CONVERSATIONS_DB",
        "CHECKPOINT_DB",
    )
    @classmethod
    def resolve_to_absolute(cls, v: str) -> str:
        """自动将相对路径解析为基于 backend/ 的绝对路径。"""
        return _resolve_path(v)

    # ---- 语义验证器 ----

    @field_validator("LLM_TEMPERATURE")
    @classmethod
    def temperature_in_range(cls, v: float) -> float:
        if not 0.0 <= v <= 2.0:
            raise ValueError("LLM_TEMPERATURE must be between 0.0 and 2.0")
        return v

    @field_validator("LLM_MAX_TOKENS")
    @classmethod
    def max_tokens_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("LLM_MAX_TOKENS must be positive")
        return v

    @field_validator("EMBEDDING_DIMENSION")
    @classmethod
    def embedding_dimension_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("EMBEDDING_DIMENSION must be positive")
        return v

    @field_validator("RETRIEVAL_TOP_K", "RERANK_TOP_K", "RERANKER_TIMEOUT", "CHUNK_SIZE", "MAX_HISTORY_TURNS")
    @classmethod
    def positive_int_fields(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("must be positive")
        return v

    @field_validator("CHUNK_OVERLAP")
    @classmethod
    def chunk_overlap_non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("CHUNK_OVERLAP must be non-negative")
        return v

    @field_validator("MAX_RETRY_COUNT")
    @classmethod
    def retry_count_non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("MAX_RETRY_COUNT must be non-negative")
        return v

    @field_validator("RRF_K")
    @classmethod
    def rrf_k_at_least_one(cls, v: int) -> int:
        if v < 1:
            raise ValueError("RRF_K must be >= 1")
        return v

    @field_validator("RETRIEVAL_SCORE_THRESHOLD")
    @classmethod
    def score_threshold_in_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("RETRIEVAL_SCORE_THRESHOLD must be between 0.0 and 1.0")
        return v

    @field_validator("PROMOTE_SCORE_RATIO")
    @classmethod
    def promote_score_ratio_in_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("PROMOTE_SCORE_RATIO must be between 0.0 and 1.0")
        return v

    @field_validator("SOURCE_KEY_MAX_PER")
    @classmethod
    def source_key_max_per_non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("SOURCE_KEY_MAX_PER must be >= 0")
        return v

    @field_validator("API_PORT")
    @classmethod
    def port_in_range(cls, v: int) -> int:
        if not 1 <= v <= 65535:
            raise ValueError("API_PORT must be between 1 and 65535")
        return v

    @model_validator(mode="after")
    def cross_field_constraints(self) -> "Settings":
        if self.CHUNK_OVERLAP >= self.CHUNK_SIZE:
            raise ValueError(
                f"CHUNK_OVERLAP ({self.CHUNK_OVERLAP}) must be less than "
                f"CHUNK_SIZE ({self.CHUNK_SIZE})"
            )
        if self.RERANK_TOP_K > self.RETRIEVAL_TOP_K:
            raise ValueError(
                f"RERANK_TOP_K ({self.RERANK_TOP_K}) must not exceed "
                f"RETRIEVAL_TOP_K ({self.RETRIEVAL_TOP_K})"
            )
        return self

    @property
    def langfuse_enabled(self) -> bool:
        """判断 Langfuse 是否已配置（PUBLIC_KEY 和 SECRET_KEY 非空）。"""
        return bool(self.LANGFUSE_PUBLIC_KEY and self.LANGFUSE_SECRET_KEY)


settings = Settings()
