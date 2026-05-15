"""
B19: source_key diversity 后处理单元测试。

覆盖场景：
  1. 正常：3 个 source_key 各 2 个结果，max_per=2，输出不变
  2. 正常：1 个 source_key 占 5 个，max_per=2，输出该 key 最多 2 个
  3. 边界：所有结果同一 source_key，max_per=2，输出最多 2 个 + min_results fallback
  4. 边界：max_per=0，输出与输入完全一致
  5. 异常：空列表输入，返回空列表
  6. 异常：metadata 中 book/chapter/section 缺失时，source_key 用空字符串拼接
  7. 异常：results 中包含 _fallback=True 的结果，diversity 不影响 fallback 结果
  8. 边界：多个结果 score 完全相同时，按原始输入顺序处理
"""

from __future__ import annotations

import pytest

from app.rag.retrievers.pipeline import (
    _extract_source_key,
    ensure_source_diversity,
)
from app.rag.retrievers.reranker import RerankResult


# ---------------------------------------------------------------------------
# 工具函数：快速构建 RerankResult
# ---------------------------------------------------------------------------

def _make_result(
    chunk_id: str,
    score: float,
    *,
    book: str = "math",
    chapter: str = "ch1",
    section: str = "s1",
    fallback: bool = False,
) -> RerankResult:
    metadata: dict = {
        "book": book,
        "chapter": chapter,
        "section": section,
    }
    if fallback:
        metadata["_fallback"] = True
    return RerankResult(
        chunk_id=chunk_id,
        text=f"text-{chunk_id}",
        score=score,
        metadata=metadata,
    )


# ===========================================================================
# _extract_source_key 单元测试
# ===========================================================================


class TestExtractSourceKey:
    """测试 _extract_source_key 辅助函数。"""

    def test_normal_metadata(self):
        result = _make_result("c1", 0.9, book="A", chapter="B", section="C")
        assert _extract_source_key(result) == "A|B|C"

    def test_missing_book(self):
        r = RerankResult(chunk_id="c1", text="t", score=0.9,
                         metadata={"chapter": "B", "section": "C"})
        assert _extract_source_key(r) == "|B|C"

    def test_missing_chapter(self):
        r = RerankResult(chunk_id="c1", text="t", score=0.9,
                         metadata={"book": "A", "section": "C"})
        assert _extract_source_key(r) == "A||C"

    def test_missing_section(self):
        r = RerankResult(chunk_id="c1", text="t", score=0.9,
                         metadata={"book": "A", "chapter": "B"})
        assert _extract_source_key(r) == "A|B|"

    def test_all_missing(self):
        r = RerankResult(chunk_id="c1", text="t", score=0.9, metadata={})
        assert _extract_source_key(r) == "||"

    def test_none_metadata(self):
        r = RerankResult(chunk_id="c1", text="t", score=0.9, metadata={})
        assert _extract_source_key(r) == "||"


# ===========================================================================
# ensure_source_diversity 场景测试
# ===========================================================================


class TestEnsureSourceDiversity:
    """测试 ensure_source_diversity 主函数。"""

    # 场景 1：3 个 source_key 各 2 个结果，max_per=2，输出不变
    def test_balanced_source_keys_no_change(self):
        results = [
            _make_result("c1", 0.95, book="A", chapter="1", section="1"),
            _make_result("c2", 0.90, book="A", chapter="1", section="1"),
            _make_result("c3", 0.85, book="B", chapter="1", section="1"),
            _make_result("c4", 0.80, book="B", chapter="1", section="1"),
            _make_result("c5", 0.75, book="C", chapter="1", section="1"),
            _make_result("c6", 0.70, book="C", chapter="1", section="1"),
        ]
        output = ensure_source_diversity(results, max_per_source_key=2, min_results=3)
        assert len(output) == 6
        assert [r.chunk_id for r in output] == ["c1", "c2", "c3", "c4", "c5", "c6"]

    # 场景 2：1 个 source_key 占 5 个，max_per=2，输出该 key 最多 2 个
    def test_single_dominant_source_key(self):
        results = [
            _make_result("c1", 0.95, book="A", chapter="1", section="1"),
            _make_result("c2", 0.90, book="A", chapter="1", section="1"),
            _make_result("c3", 0.85, book="A", chapter="1", section="1"),
            _make_result("c4", 0.80, book="A", chapter="1", section="1"),
            _make_result("c5", 0.75, book="A", chapter="1", section="1"),
            _make_result("c6", 0.70, book="B", chapter="1", section="1"),
        ]
        output = ensure_source_diversity(results, max_per_source_key=2, min_results=3)
        # 保留的 A: c1, c2; B: c6; 溢出 c3, c4, c5
        # kept=2+1=3 >= min_results=3, 不补充
        assert len(output) == 3
        # 按原始全局排序: c1, c2, c6
        assert [r.chunk_id for r in output] == ["c1", "c2", "c6"]

    # 场景 3：所有结果同一 source_key，max_per=2，输出最多 2 个 + min_results fallback
    def test_all_same_source_key_with_fallback(self):
        results = [
            _make_result("c1", 0.95, book="A", chapter="1", section="1"),
            _make_result("c2", 0.90, book="A", chapter="1", section="1"),
            _make_result("c3", 0.85, book="A", chapter="1", section="1"),
            _make_result("c4", 0.80, book="A", chapter="1", section="1"),
            _make_result("c5", 0.75, book="A", chapter="1", section="1"),
        ]
        output = ensure_source_diversity(results, max_per_source_key=2, min_results=4)
        # 保留 2 个，min_results=4 需要从溢出池补充 2 个
        assert len(output) == 4
        # 按原始全局排序补充: c1, c2, c3, c4
        assert output[0].chunk_id == "c1"
        assert output[1].chunk_id == "c2"
        assert output[2].chunk_id == "c3"
        assert output[3].chunk_id == "c4"

    # 场景 4：max_per=0，输出与输入完全一致
    def test_max_per_zero_disabled(self):
        results = [
            _make_result("c1", 0.95),
            _make_result("c2", 0.90),
            _make_result("c3", 0.85),
        ]
        output = ensure_source_diversity(results, max_per_source_key=0, min_results=3)
        assert output is results  # 直接返回原列表引用
        assert len(output) == 3

    # 场景 5：空列表输入，返回空列表
    def test_empty_input(self):
        output = ensure_source_diversity([], max_per_source_key=2, min_results=3)
        assert output == []

    # 场景 6：metadata 中 book/chapter/section 缺失时，source_key 用空字符串拼接
    def test_missing_metadata_fields(self):
        results = [
            RerankResult(chunk_id="c1", text="t", score=0.9,
                         metadata={"book": "A"}),  # 缺 chapter, section
            RerankResult(chunk_id="c2", text="t", score=0.8,
                         metadata={"chapter": "B"}),  # 缺 book, section
            RerankResult(chunk_id="c3", text="t", score=0.7,
                         metadata={}),  # 全缺
        ]
        # 三个不同的 source_key: "A||", "|B|", "||"
        output = ensure_source_diversity(results, max_per_source_key=2, min_results=3)
        assert len(output) == 3

    # 场景 7：results 中包含 _fallback=True 的结果，diversity 不影响 fallback 结果
    def test_fallback_results_preserved(self):
        results = [
            _make_result("c1", 0.95, book="A", chapter="1", section="1"),
            _make_result("c2", 0.90, book="A", chapter="1", section="1"),
            _make_result("c3", 0.85, book="A", chapter="1", section="1"),
            _make_result("c4", 0.80, book="A", chapter="1", section="1", fallback=True),
            _make_result("c5", 0.75, book="A", chapter="1", section="1", fallback=True),
        ]
        # min_results=3: kept=2 + fallback=2 = 4 >= 3, 不需要从溢出池补充
        output = ensure_source_diversity(results, max_per_source_key=2, min_results=3)
        # fallback 结果不计入 diversity 限制，始终保留
        fallback_ids = [r.chunk_id for r in output if r.metadata.get("_fallback")]
        assert "c4" in fallback_ids
        assert "c5" in fallback_ids
        # non-fallback 中 A 最多 2 个（min_results=3, 2 kept + 2 fallback >= 3, 不补充）
        non_fallback = [r for r in output if not r.metadata.get("_fallback")]
        assert len(non_fallback) == 2
        assert non_fallback[0].chunk_id == "c1"
        assert non_fallback[1].chunk_id == "c2"
        # fallback 保持原始全局排序（c4 在 c1/c2 之后）
        output_ids = [r.chunk_id for r in output]
        assert output_ids == ["c1", "c2", "c4", "c5"]

    # 场景 8：多个结果 score 完全相同时，按原始输入顺序处理
    def test_equal_scores_preserve_input_order(self):
        results = [
            _make_result("c1", 0.85, book="A", chapter="1", section="1"),
            _make_result("c2", 0.85, book="A", chapter="1", section="1"),
            _make_result("c3", 0.85, book="A", chapter="1", section="1"),
            _make_result("c4", 0.85, book="B", chapter="1", section="1"),
        ]
        output = ensure_source_diversity(results, max_per_source_key=2, min_results=4)
        # A 保留 c1, c2（前两个，按输入顺序），溢出 c3
        # min_results=4，需要补充 c3
        # 按原始全局排序: c1, c2, c3, c4
        assert output[0].chunk_id == "c1"
        assert output[1].chunk_id == "c2"
        assert output[2].chunk_id == "c3"
        assert output[3].chunk_id == "c4"

    # 额外验证：min_results 足够大时从溢出池补充的结果保持原始全局排序
    def test_overflow_supplement_sorted_by_score(self):
        results = [
            _make_result("c1", 0.99, book="A", chapter="1", section="1"),
            _make_result("c2", 0.98, book="A", chapter="1", section="1"),
            _make_result("c3", 0.95, book="A", chapter="1", section="1"),
            _make_result("c4", 0.90, book="A", chapter="1", section="1"),
            _make_result("c5", 0.80, book="B", chapter="1", section="1"),
        ]
        output = ensure_source_diversity(results, max_per_source_key=2, min_results=5)
        assert len(output) == 5
        # 按原始全局排序: c1, c2, c3, c4, c5
        # diversity 保留: c1(A), c2(A), c5(B)，溢出 c3(A), c4(A)
        # min_results=5 补充 c3, c4 → 最终按原始顺序
        assert [r.chunk_id for r in output] == ["c1", "c2", "c3", "c4", "c5"]

    # 验证 min_results 不够时不多补充
    def test_min_results_not_exceeding_total(self):
        results = [
            _make_result("c1", 0.95, book="A", chapter="1", section="1"),
            _make_result("c2", 0.90, book="A", chapter="1", section="1"),
            _make_result("c3", 0.85, book="B", chapter="1", section="1"),
        ]
        # min_results=10 但总共只有 3 个结果
        output = ensure_source_diversity(results, max_per_source_key=2, min_results=10)
        assert len(output) == 3


# ---------------------------------------------------------------------------
# Pipeline 集成测试：reranker 降级 + diversity 交互
# ---------------------------------------------------------------------------


class TestPipelineDiversityIntegration:
    """测试 run_retrieval_pipeline 中 diversity 与 reranker 降级的交互。"""

    def test_diversity_skipped_when_reranker_degraded(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """reranker 降级时 diversity 不生效，避免误伤 fallback 结果。"""
        from app.rag.retrievers.pipeline import run_retrieval_pipeline

        # 准备 reranker 返回 fallback 结果
        fallback_results = [
            _make_result("fb1", 0.5, book="A", chapter="1", section="1"),
            _make_result("fb2", 0.4, book="A", chapter="1", section="1"),
            _make_result("fb3", 0.3, book="A", chapter="1", section="1"),
        ]
        for r in fallback_results:
            r.metadata["_fallback"] = True

        mock_retriever = _MockRetriever(fallback_results)
        mock_reranker = _MockReranker(fallback_results, has_fallback=True)

        monkeypatch.setattr("app.config.settings.SOURCE_KEY_MAX_PER", 2)
        monkeypatch.setattr("app.config.settings.RETRIEVAL_TOP_K", 30)
        monkeypatch.setattr("app.config.settings.RERANK_TOP_K", 12)
        monkeypatch.setattr("app.config.settings.PROMOTE_SCORE_RATIO", 0.0)

        result = run_retrieval_pipeline(
            query="test",
            retriever=mock_retriever,
            reranker=mock_reranker,
            embedder=_MockEmbedder(),
            vector_store=_MockVectorStore(),
            promote_fallback_results=False,
        )

        # reranker 降级时跳过 diversity，所有 fallback 结果保留
        assert len(result.chunks) == 3
        chunk_ids = [c.chunk_id for c in result.chunks]
        assert "fb1" in chunk_ids
        assert "fb2" in chunk_ids
        assert "fb3" in chunk_ids


class _MockRetriever:
    def __init__(self, results: list[RerankResult]):
        self._results = results

    def retrieve(self, **kwargs: object) -> list[RerankResult]:
        return self._results


class _MockReranker:
    def __init__(self, results: list[RerankResult], has_fallback: bool = False):
        self._results = results
        self._has_fallback = has_fallback

    def rerank(self, **kwargs: object) -> list[RerankResult]:
        return self._results


class _MockEmbedder:
    def get_text_embedding(self, query: str) -> list[float]:
        return [0.1] * 768


class _MockVectorStore:
    def get_by_ids(self, ids: list[str]) -> list[dict]:
        return []
