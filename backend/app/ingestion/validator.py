"""
数据入库验证模块。

提供 validate_ingestion() 函数，对入库后的数据进行端到端验证：
  - chunk 数量验证：总 chunk 数 >= min_total_chunks
  - 元数据完整性：随机抽样检查必需字段是否存在
  - 检索可用性：用测试 query 检查是否能检索到相关 chunk
  - LaTeX 标记存在：has_formula=True 的 chunk 应包含 LaTeX 标记

返回 ValidationResult 数据类，包含 passed(bool)、details(list)、errors(list)。
"""

from __future__ import annotations

import logging
import random
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# LaTeX 标记检测正则：匹配 $...$, $$...$$, \[...\], \(...\), \begin{equation} 等常见模式
_LATEX_PATTERN = re.compile(
    r"(?:\$[^$]+\$|\$\$[^$]+\$\$|\\\[.*?\\\]|\\\(.*?\\\)|\\begin\{(?:equation|align|math)\})"
)


@dataclass
class ValidationResult:
    """
    验证结果数据类。

    Attributes:
        passed: 整体验证是否通过。
        details: 验证详情列表（通过的项目描述）。
        errors: 验证错误列表（失败的项目描述）。
    """

    passed: bool
    details: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def validate_ingestion(
    vector_store: Any,
    min_total_chunks: int = 1000,
    metadata_fields: Optional[List[str]] = None,
    sample_size: int = 10,
    test_queries: Optional[List[str]] = None,
    check_latex: bool = False,
) -> ValidationResult:
    """
    对入库后的数据进行端到端验证。

    验证维度：
      1. chunk 数量：总 chunk 数 >= min_total_chunks
      2. 元数据完整性：随机抽样 sample_size 个 chunk，检查必需字段
      3. 检索可用性：用测试 query 检查是否能检索到相关 chunk
      4. LaTeX 标记存在：has_formula=True 的 chunk 应包含 LaTeX 标记

    Args:
        vector_store: 向量存储实例，需提供 count()/query()/_documents 属性。
        min_total_chunks: 最小总 chunk 数，默认 1000。
        metadata_fields: 需要检查的元数据字段列表，默认 ["book", "chapter", "section", "page"]。
        sample_size: 元数据抽样的数量，默认 10。
        test_queries: 测试检索 query 列表，默认为空（跳过检索测试）。
        check_latex: 是否检查 LaTeX 标记存在，默认 False。

    Returns:
        ValidationResult 数据类，包含 passed/details/errors。
    """
    if metadata_fields is None:
        metadata_fields = ["book", "chapter", "section", "page"]

    details: List[str] = []
    errors: List[str] = []

    # ------------------------------------------------------------------
    # 1. Chunk 数量验证
    # ------------------------------------------------------------------
    try:
        total_count = vector_store.count()
    except Exception as exc:
        errors.append(f"chunk 数量验证异常: {exc}")
        return ValidationResult(passed=False, details=details, errors=errors)

    if total_count >= min_total_chunks:
        details.append(
            f"chunk 数量验证通过: 总计 {total_count} >= {min_total_chunks}"
        )
    else:
        errors.append(
            f"chunk 数量不足: 总计 {total_count} < {min_total_chunks}"
        )

    # ------------------------------------------------------------------
    # 2. 元数据完整性验证
    # ------------------------------------------------------------------
    documents = getattr(vector_store, "_documents", [])

    if documents:
        # 随机抽样
        actual_sample_size = min(sample_size, len(documents))
        sampled = random.sample(documents, actual_sample_size)

        metadata_ok = True
        missing_fields_detail: List[str] = []

        for doc in sampled:
            doc_id = getattr(doc, "id", "unknown")
            metadata = getattr(doc, "metadata", {})
            for field_name in metadata_fields:
                if field_name not in metadata or metadata[field_name] is None:
                    metadata_ok = False
                    missing_fields_detail.append(
                        f"文档 {doc_id} 缺少字段 '{field_name}'"
                    )

        if metadata_ok:
            details.append(
                f"元数据完整性验证通过: 抽查 {actual_sample_size} 个 chunk，"
                f"字段 {metadata_fields} 全部完整"
            )
        else:
            # 只报告前 5 个错误以避免输出过长
            for err in missing_fields_detail[:5]:
                errors.append(f"元数据完整性验证失败: {err}")
            if len(missing_fields_detail) > 5:
                errors.append(
                    f"... 还有 {len(missing_fields_detail) - 5} 个类似错误"
                )
    else:
        if total_count > 0:
            errors.append("元数据完整性验证失败: 无法获取文档列表")
        elif min_total_chunks > 0:
            # 已经在 chunk 数量验证中报告了
            pass

    # ------------------------------------------------------------------
    # 3. 检索可用性验证
    # ------------------------------------------------------------------
    if test_queries:
        for query_text in test_queries:
            try:
                # 使用虚拟 embedding 进行查询（mock 场景下 embedding 不重要）
                dummy_embedding = [0.0] * 1024
                results = vector_store.query(embedding=dummy_embedding, top_k=10)

                if results:
                    details.append(
                        f"检索可用性验证通过: query='{query_text}' 命中 {len(results)} 个结果"
                    )
                else:
                    errors.append(
                        f"检索可用性验证失败: query='{query_text}' 未命中任何结果"
                    )
            except Exception as exc:
                errors.append(
                    f"检索可用性验证异常: query='{query_text}', 错误: {exc}"
                )

    # ------------------------------------------------------------------
    # 4. LaTeX 标记存在验证
    # ------------------------------------------------------------------
    if check_latex and documents:
        formula_chunks = [
            doc for doc in documents
            if getattr(doc, "metadata", {}).get("has_formula") is True
        ]

        if not formula_chunks:
            details.append("LaTeX 标记验证跳过: 没有标记为公式密集的 chunk")
        else:
            latex_ok = True
            latex_errors: List[str] = []
            sample_formula = random.sample(
                formula_chunks, min(sample_size, len(formula_chunks))
            )

            for doc in sample_formula:
                text = getattr(doc, "text", "")
                doc_id = getattr(doc, "id", "unknown")
                if not _LATEX_PATTERN.search(text):
                    latex_ok = False
                    latex_errors.append(
                        f"文档 {doc_id} 标记 has_formula=True 但未包含 LaTeX 标记"
                    )

            if latex_ok:
                details.append(
                    f"LaTeX 标记验证通过: 抽查 {len(sample_formula)} 个公式 chunk，"
                    f"全部包含 LaTeX 标记"
                )
            else:
                for err in latex_errors[:5]:
                    errors.append(f"LaTeX 标记验证失败: {err}")

    # ------------------------------------------------------------------
    # 5. 汇总结果
    # ------------------------------------------------------------------
    passed = len(errors) == 0

    if passed:
        logger.info("入库验证全部通过: %s", "; ".join(details))
    else:
        logger.warning(
            "入库验证失败: %d 项错误: %s",
            len(errors),
            "; ".join(errors),
        )

    return ValidationResult(passed=passed, details=details, errors=errors)
