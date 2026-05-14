"""
test_eval_l3.py — L3 评估脚本单元测试。

覆盖 compute_l3_metrics 的 6 个指标计算逻辑，含：
  - 正常场景：全部命中、部分命中、全部未命中
  - 边界场景：空结果、空真值、reranker fallback
  - ANY/ALL 模式分组
  - Promote Effect 正负均可
"""

from __future__ import annotations

import sys
from pathlib import Path

# 将 backend 加入 path
BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import pytest

from scripts.eval_l3 import (
    Source,
    RetrievalTruth,
    ChunkResult,
    L3SampleResult,
    SourceDetail,
    compute_l3_metrics,
    _chunk_hits_source,
    _count_correct_chunks,
    _any_source_hit,
    _all_sources_hit,
    _parse_chunks_from_stage,
    _build_stats,
    parse_truth,
)
from scripts.eval_shared import (
    Source as SharedSource,
    RetrievalTruth as SharedRetrievalTruth,
    ChunkResult as SharedChunkResult,
)


# ---------------------------------------------------------------------------
# 辅助工具
# ---------------------------------------------------------------------------

def make_source(book: str = "必修第一册", page_start: int = 10, page_end: int = 15,
                required: bool = True) -> Source:
    return Source(book=book, page_start=page_start, page_end=page_end, required=required)


def make_chunk(book: str = "必修第一册", page: int = 12, chunk_id: str = "",
               text: str = "", score: float = 0.9) -> ChunkResult:
    return ChunkResult(chunk_id=chunk_id, text=text, score=score, book=book, page=page)


def make_truth(mode: str = "ANY", sources: list[Source] | None = None) -> RetrievalTruth:
    if sources is None:
        sources = [make_source()]
    return RetrievalTruth(mode=mode, sources=sources)


# ===========================================================================
# 1. _chunk_hits_source 测试
# ===========================================================================

class TestChunkHitsSource:
    """source 匹配逻辑测试。"""

    def test_exact_match(self):
        """chunk 在 source page 范围内。"""
        chunk = make_chunk(book="必修第一册", page=12)
        source = make_source(book="必修第一册", page_start=10, page_end=15)
        assert _chunk_hits_source(chunk, source) is True

    def test_page_at_boundary_start(self):
        """chunk page 恰好等于 page_start。"""
        chunk = make_chunk(book="必修第一册", page=10)
        source = make_source(book="必修第一册", page_start=10, page_end=15)
        assert _chunk_hits_source(chunk, source) is True

    def test_page_at_boundary_end(self):
        """chunk page 恰好等于 page_end。"""
        chunk = make_chunk(book="必修第一册", page=15)
        source = make_source(book="必修第一册", page_start=10, page_end=15)
        assert _chunk_hits_source(chunk, source) is True

    def test_page_out_of_range(self):
        """chunk page 超出范围。"""
        chunk = make_chunk(book="必修第一册", page=16)
        source = make_source(book="必修第一册", page_start=10, page_end=15)
        assert _chunk_hits_source(chunk, source) is False

    def test_book_mismatch(self):
        """book 不同。"""
        chunk = make_chunk(book="必修第二册", page=12)
        source = make_source(book="必修第一册", page_start=10, page_end=15)
        assert _chunk_hits_source(chunk, source) is False

    def test_page_below_range(self):
        """chunk page 低于 page_start。"""
        chunk = make_chunk(book="必修第一册", page=9)
        source = make_source(book="必修第一册", page_start=10, page_end=15)
        assert _chunk_hits_source(chunk, source) is False


# ===========================================================================
# 2. _count_correct_chunks 测试
# ===========================================================================

class TestCountCorrectChunks:
    """正确 chunk 计数测试。"""

    def test_all_correct(self):
        """所有 chunks 都是正确的。"""
        chunks = [make_chunk(page=10), make_chunk(page=11), make_chunk(page=15)]
        sources = [make_source(page_start=10, page_end=15)]
        assert _count_correct_chunks(chunks, sources) == 3

    def test_none_correct(self):
        """没有 chunk 命中。"""
        chunks = [make_chunk(page=20), make_chunk(page=25)]
        sources = [make_source(page_start=10, page_end=15)]
        assert _count_correct_chunks(chunks, sources) == 0

    def test_mixed(self):
        """部分命中。"""
        chunks = [make_chunk(page=12), make_chunk(page=20), make_chunk(page=13)]
        sources = [make_source(page_start=10, page_end=15)]
        assert _count_correct_chunks(chunks, sources) == 2

    def test_empty_chunks(self):
        """空 chunks 列表。"""
        assert _count_correct_chunks([], [make_source()]) == 0

    def test_no_required_sources(self):
        """没有 required source。"""
        chunks = [make_chunk(page=12)]
        sources = [make_source(required=False)]
        assert _count_correct_chunks(chunks, sources) == 0

    def test_multiple_sources(self):
        """多个 required source。"""
        chunks = [
            make_chunk(book="必修第一册", page=12),
            make_chunk(book="必修第二册", page=22),
            make_chunk(book="必修第一册", page=30),
        ]
        sources = [
            make_source(book="必修第一册", page_start=10, page_end=15),
            make_source(book="必修第二册", page_start=20, page_end=25),
        ]
        assert _count_correct_chunks(chunks, sources) == 2


# ===========================================================================
# 3. compute_l3_metrics — 基本指标测试
# ===========================================================================

class TestComputeL3MetricsBasic:
    """compute_l3_metrics 基本场景测试。"""

    def test_all_hit_any_mode(self):
        """ANY 模式：所有 chunks 命中。"""
        truth = make_truth(mode="ANY", sources=[make_source(page_start=10, page_end=15)])
        pre_rerank = [make_chunk(page=12), make_chunk(page=13)]
        post_rerank = [make_chunk(page=12), make_chunk(page=13)]
        post_promote = [make_chunk(page=12), make_chunk(page=13)]
        metrics = compute_l3_metrics(truth, pre_rerank, post_rerank, post_promote)

        assert metrics["rerank_hit_rate"] == 1.0
        assert metrics["rerank_precision"] == 1.0
        assert metrics["context_recall"] == 1.0
        assert metrics["evidence_coverage"] == -1.0  # ANY 模式不计算
        assert metrics["context_noise_ratio"] == 0.0
        assert metrics["promote_effect"] == 0.0  # 前后数量相同

    def test_no_hit(self):
        """所有 chunks 均未命中。"""
        truth = make_truth(mode="ANY", sources=[make_source(page_start=10, page_end=15)])
        post_rerank = [make_chunk(page=20), make_chunk(page=25)]
        post_promote = [make_chunk(page=20), make_chunk(page=25)]
        metrics = compute_l3_metrics(truth, [], post_rerank, post_promote)

        assert metrics["rerank_hit_rate"] == 0.0
        assert metrics["rerank_precision"] == 0.0
        assert metrics["context_recall"] == 0.0
        assert metrics["context_noise_ratio"] == 1.0
        assert metrics["promote_effect"] == 0.0

    def test_partial_hit_any_mode(self):
        """ANY 模式：部分 chunks 命中。"""
        truth = make_truth(mode="ANY", sources=[make_source(page_start=10, page_end=15)])
        post_rerank = [make_chunk(page=12), make_chunk(page=20)]
        post_promote = [make_chunk(page=12), make_chunk(page=20), make_chunk(page=30)]
        metrics = compute_l3_metrics(truth, [], post_rerank, post_promote)

        assert metrics["rerank_hit_rate"] == 1.0
        assert metrics["rerank_precision"] == 0.5
        assert metrics["context_recall"] == 1.0
        assert metrics["context_noise_ratio"] == pytest.approx(2.0 / 3.0)
        # post_rerank: 1 correct (page=12), post_promote: 1 correct (page=12) → effect = 0
        assert metrics["promote_effect"] == 0.0

    def test_partial_hit_rerank(self):
        """rerank 中部分命中，promote 后完全未命中。"""
        truth = make_truth(mode="ANY", sources=[make_source(page_start=10, page_end=15)])
        post_rerank = [make_chunk(page=12), make_chunk(page=20)]
        post_promote = [make_chunk(page=25), make_chunk(page=30)]
        metrics = compute_l3_metrics(truth, [], post_rerank, post_promote)

        assert metrics["rerank_hit_rate"] == 1.0
        assert metrics["rerank_precision"] == 0.5
        assert metrics["context_recall"] == 0.0
        assert metrics["context_noise_ratio"] == 1.0
        assert metrics["promote_effect"] == -1.0  # 0 - 1 = -1


# ===========================================================================
# 4. compute_l3_metrics — 空结果和边界测试
# ===========================================================================

class TestComputeL3MetricsEdgeCases:
    """compute_l3_metrics 边界场景测试。"""

    def test_empty_both(self):
        """rerank 和 promote 均为空。"""
        truth = make_truth(mode="ANY", sources=[make_source()])
        metrics = compute_l3_metrics(truth, [], [], [])

        assert metrics["rerank_hit_rate"] == 0.0
        assert metrics["rerank_precision"] == 0.0
        assert metrics["context_recall"] == 0.0
        assert metrics["context_noise_ratio"] == 0.0
        assert metrics["promote_effect"] == 0.0

    def test_empty_rerank_nonempty_promote(self):
        """rerank 为空但 promote 非空。"""
        truth = make_truth(mode="ANY", sources=[make_source(page_start=10, page_end=15)])
        post_promote = [make_chunk(page=12)]
        metrics = compute_l3_metrics(truth, [], [], post_promote)

        assert metrics["rerank_hit_rate"] == 0.0
        assert metrics["rerank_precision"] == 0.0
        assert metrics["context_recall"] == 1.0
        assert metrics["promote_effect"] == 1.0  # 1 - 0 = 1

    def test_empty_truth(self):
        """没有 required source。"""
        truth = make_truth(mode="ANY", sources=[make_source(required=False)])
        post_rerank = [make_chunk(page=12)]
        post_promote = [make_chunk(page=12)]
        metrics = compute_l3_metrics(truth, [], post_rerank, post_promote)

        assert metrics["rerank_hit_rate"] == 0.0
        assert metrics["rerank_precision"] == 0.0
        assert metrics["context_recall"] == 0.0
        assert metrics["promote_effect"] == 0.0

    def test_no_sources_at_all(self):
        """完全没有任何 source。"""
        truth = make_truth(mode="ANY", sources=[])
        post_rerank = [make_chunk(page=12)]
        post_promote = [make_chunk(page=12)]
        metrics = compute_l3_metrics(truth, [], post_rerank, post_promote)

        assert metrics["rerank_hit_rate"] == 0.0
        assert metrics["promote_effect"] == 0.0


# ===========================================================================
# 5. ALL 模式测试
# ===========================================================================

class TestComputeL3MetricsAllMode:
    """ALL 模式的指标测试。"""

    def test_all_sources_hit_all_mode(self):
        """ALL 模式：所有 required source 都被命中。"""
        truth = make_truth(mode="ALL", sources=[
            make_source(book="必修第一册", page_start=10, page_end=15),
            make_source(book="必修第二册", page_start=20, page_end=25),
        ])
        post_rerank = [
            make_chunk(book="必修第一册", page=12),
            make_chunk(book="必修第二册", page=22),
        ]
        post_promote = [
            make_chunk(book="必修第一册", page=12),
            make_chunk(book="必修第二册", page=22),
        ]
        metrics = compute_l3_metrics(truth, [], post_rerank, post_promote)

        assert metrics["evidence_coverage"] == 1.0
        assert metrics["rerank_hit_rate"] == 1.0
        assert metrics["context_recall"] == 1.0

    def test_partial_sources_hit_all_mode(self):
        """ALL 模式：只有部分 required source 被命中。"""
        truth = make_truth(mode="ALL", sources=[
            make_source(book="必修第一册", page_start=10, page_end=15),
            make_source(book="必修第二册", page_start=20, page_end=25),
        ])
        post_rerank = [make_chunk(book="必修第一册", page=12)]
        post_promote = [make_chunk(book="必修第一册", page=12)]
        metrics = compute_l3_metrics(truth, [], post_rerank, post_promote)

        assert metrics["evidence_coverage"] == 0.0
        assert metrics["context_recall"] == 0.5

    def test_all_mode_no_required(self):
        """ALL 模式但无 required source → evidence_coverage 为 0。"""
        truth = make_truth(mode="ALL", sources=[make_source(required=False)])
        post_rerank = [make_chunk(page=12)]
        post_promote = [make_chunk(page=12)]
        metrics = compute_l3_metrics(truth, [], post_rerank, post_promote)

        assert metrics["evidence_coverage"] == 0.0

    def test_all_mode_empty_results(self):
        """ALL 模式空结果。"""
        truth = make_truth(mode="ALL", sources=[make_source()])
        metrics = compute_l3_metrics(truth, [], [], [])

        assert metrics["evidence_coverage"] == 0.0
        assert metrics["context_recall"] == 0.0


# ===========================================================================
# 6. Promote Effect 测试
# ===========================================================================

class TestPromoteEffect:
    """Promote Effect 正负变化测试。"""

    def test_promote_improves(self):
        """promote 后正确 source 增加。"""
        truth = make_truth(mode="ANY", sources=[
            make_source(page_start=10, page_end=15),
            make_source(page_start=20, page_end=25),
        ])
        post_rerank = [make_chunk(page=12)]  # 1 correct
        post_promote = [make_chunk(page=12), make_chunk(page=22)]  # 2 correct
        metrics = compute_l3_metrics(truth, [], post_rerank, post_promote)

        assert metrics["promote_effect"] == 1.0

    def test_promote_worsens(self):
        """promote 后正确 source 减少。"""
        truth = make_truth(mode="ANY", sources=[make_source(page_start=10, page_end=15)])
        post_rerank = [make_chunk(page=12), make_chunk(page=13)]  # 2 correct
        post_promote = [make_chunk(page=20)]  # 0 correct
        metrics = compute_l3_metrics(truth, [], post_rerank, post_promote)

        assert metrics["promote_effect"] == -2.0

    def test_promote_no_change(self):
        """promote 前后无变化。"""
        truth = make_truth(mode="ANY", sources=[make_source(page_start=10, page_end=15)])
        post_rerank = [make_chunk(page=12)]
        post_promote = [make_chunk(page=12)]
        metrics = compute_l3_metrics(truth, [], post_rerank, post_promote)

        assert metrics["promote_effect"] == 0.0


# ===========================================================================
# 7. Reranker fallback 测试
# ===========================================================================

class TestRerankerFallback:
    """reranker fallback（degraded）时的指标一致性测试。"""

    def test_fallback_context_recall_equals_rerank_hit_rate(self):
        """reranker fallback 时 context（post_promote = post_rerank）应与 rerank 一致。"""
        truth = make_truth(mode="ANY", sources=[make_source(page_start=10, page_end=15)])
        # fallback 时 post_promote == post_rerank
        post_rerank = [make_chunk(page=12), make_chunk(page=20)]
        post_promote = [make_chunk(page=12), make_chunk(page=20)]
        metrics = compute_l3_metrics(truth, [], post_rerank, post_promote)

        # context_recall 按 source 维度: 1/1 = 1.0
        # rerank_hit_rate: 1.0 (任一 source 被命中)
        assert metrics["context_recall"] == metrics["rerank_hit_rate"]
        assert metrics["promote_effect"] == 0.0  # 前后一致


# ===========================================================================
# 8. Noise Ratio 测试
# ===========================================================================

class TestContextNoiseRatio:
    """Context Noise Ratio 测试。"""

    def test_all_noise(self):
        """所有 chunks 都是噪音。"""
        truth = make_truth(mode="ANY", sources=[make_source(page_start=10, page_end=15)])
        post_promote = [make_chunk(page=20), make_chunk(page=25), make_chunk(page=30)]
        metrics = compute_l3_metrics(truth, [], [], post_promote)

        assert metrics["context_noise_ratio"] == 1.0

    def test_no_noise(self):
        """没有噪音。"""
        truth = make_truth(mode="ANY", sources=[make_source(page_start=10, page_end=15)])
        post_promote = [make_chunk(page=10), make_chunk(page=15)]
        metrics = compute_l3_metrics(truth, [], [], post_promote)

        assert metrics["context_noise_ratio"] == 0.0

    def test_half_noise(self):
        """一半是噪音。"""
        truth = make_truth(mode="ANY", sources=[make_source(page_start=10, page_end=15)])
        post_promote = [make_chunk(page=12), make_chunk(page=20)]
        metrics = compute_l3_metrics(truth, [], [], post_promote)

        assert metrics["context_noise_ratio"] == 0.5

    def test_empty_promote_no_noise(self):
        """空 promote → noise ratio 为 0。"""
        truth = make_truth(mode="ANY", sources=[make_source()])
        metrics = compute_l3_metrics(truth, [], [make_chunk(page=12)], [])

        assert metrics["context_noise_ratio"] == 0.0


# ===========================================================================
# 9. parse_truth 测试
# ===========================================================================

class TestParseTruth:
    """数据解析测试。"""

    def test_parse_valid_item(self):
        item = {
            "id": "q001",
            "retrieval_truth": {
                "mode": "ANY",
                "sources": [
                    {"book": "必修第一册", "page_start": 10, "page_end": 15, "required": True}
                ],
            },
        }
        truth = parse_truth(item)
        assert truth is not None
        assert truth.mode == "ANY"
        assert len(truth.sources) == 1
        assert truth.sources[0].book == "必修第一册"

    def test_parse_no_truth(self):
        item = {"id": "q002", "question": "test"}
        assert parse_truth(item) is None

    def test_parse_default_required(self):
        item = {
            "retrieval_truth": {
                "mode": "ALL",
                "sources": [
                    {"book": "必修第一册", "page_start": 10, "page_end": 15}
                ],
            },
        }
        truth = parse_truth(item)
        assert truth.sources[0].required is True


# ===========================================================================
# 10. _parse_chunks_from_stage 测试
# ===========================================================================

class TestParseChunksFromStage:
    """API 响应 chunk 解析测试。"""

    def test_parse_valid_stage(self):
        stage = [
            {"chunk_id": "c1", "text": "hello", "score": 0.9,
             "metadata": {"book": "必修第一册", "page": 12}},
            {"chunk_id": "c2", "text": "world", "score": 0.8,
             "metadata": {"book": "必修第二册", "page": 22}},
        ]
        chunks = _parse_chunks_from_stage(stage)
        assert len(chunks) == 2
        assert chunks[0].book == "必修第一册"
        assert chunks[0].page == 12
        assert chunks[1].score == 0.8

    def test_parse_empty_stage(self):
        chunks = _parse_chunks_from_stage([])
        assert chunks == []

    def test_parse_missing_metadata(self):
        stage = [{"chunk_id": "c1", "text": "hello", "score": 0.9}]
        chunks = _parse_chunks_from_stage(stage)
        assert len(chunks) == 1
        assert chunks[0].book == ""
        assert chunks[0].page == 0


# ===========================================================================
# 11. 指标范围验证
# ===========================================================================

class TestMetricRanges:
    """验证所有指标在合法范围内。"""

    def test_metrics_in_range(self):
        """所有指标在 [0, 1] 或合法范围。"""
        truth = make_truth(mode="ANY", sources=[make_source(page_start=10, page_end=15)])
        post_rerank = [make_chunk(page=12), make_chunk(page=20)]
        post_promote = [make_chunk(page=12)]
        metrics = compute_l3_metrics(truth, [], post_rerank, post_promote)

        assert 0.0 <= metrics["rerank_hit_rate"] <= 1.0
        assert 0.0 <= metrics["rerank_precision"] <= 1.0
        assert 0.0 <= metrics["context_recall"] <= 1.0
        assert metrics["evidence_coverage"] == -1.0  # ANY 模式
        assert 0.0 <= metrics["context_noise_ratio"] <= 1.0
        # post_rerank: 1 correct (page=12), post_promote: 1 correct (page=12) → effect = 0
        assert metrics["promote_effect"] == 0.0

    def test_all_mode_metrics_in_range(self):
        """ALL 模式下 evidence_coverage 在 [0, 1]。"""
        truth = make_truth(mode="ALL", sources=[
            make_source(page_start=10, page_end=15),
            make_source(page_start=20, page_end=25),
        ])
        post_rerank = [make_chunk(page=12)]
        post_promote = [make_chunk(page=12)]
        metrics = compute_l3_metrics(truth, [], post_rerank, post_promote)

        assert 0.0 <= metrics["evidence_coverage"] <= 1.0
        assert 0.0 <= metrics["context_recall"] <= 1.0


# ===========================================================================
# 12. _any_source_hit / _all_sources_hit 测试
# ===========================================================================

class TestSourceHitHelpers:
    """_any_source_hit 和 _all_sources_hit 辅助函数测试。"""

    def test_any_source_hit_true(self):
        chunks = [make_chunk(page=12)]
        sources = [make_source(page_start=10, page_end=15)]
        assert _any_source_hit(chunks, sources) is True

    def test_any_source_hit_false(self):
        chunks = [make_chunk(page=20)]
        sources = [make_source(page_start=10, page_end=15)]
        assert _any_source_hit(chunks, sources) is False

    def test_any_source_hit_empty_chunks(self):
        sources = [make_source()]
        assert _any_source_hit([], sources) is False

    def test_any_source_hit_no_required(self):
        chunks = [make_chunk(page=12)]
        sources = [make_source(required=False)]
        assert _any_source_hit(chunks, sources) is False

    def test_all_sources_hit_true(self):
        chunks = [make_chunk(page=12), make_chunk(page=22)]
        sources = [
            make_source(page_start=10, page_end=15),
            make_source(page_start=20, page_end=25),
        ]
        assert _all_sources_hit(chunks, sources) is True

    def test_all_sources_hit_false(self):
        chunks = [make_chunk(page=12)]
        sources = [
            make_source(page_start=10, page_end=15),
            make_source(page_start=20, page_end=25),
        ]
        assert _all_sources_hit(chunks, sources) is False

    def test_all_sources_hit_empty_required(self):
        """没有 required source → 视为全部命中。"""
        assert _all_sources_hit([], [make_source(required=False)]) is True


# ===========================================================================
# 13. source_details 测试
# ===========================================================================

class TestSourceDetails:
    """source_details 诊断数据测试。"""

    def test_source_details_all_present(self):
        """所有 required source 在三阶段均存在。"""
        truth = make_truth(mode="ALL", sources=[
            make_source(book="必修第一册", page_start=10, page_end=15),
            make_source(book="必修第二册", page_start=20, page_end=25),
        ])
        pre_rerank = [make_chunk(book="必修第一册", page=12), make_chunk(book="必修第二册", page=22)]
        post_rerank = [make_chunk(book="必修第一册", page=12), make_chunk(book="必修第二册", page=22)]
        post_promote = [make_chunk(book="必修第一册", page=12), make_chunk(book="必修第二册", page=22)]
        metrics = compute_l3_metrics(truth, pre_rerank, post_rerank, post_promote)

        details = metrics["source_details"]
        assert len(details) == 2
        assert details[0].in_pre_rerank is True
        assert details[0].in_post_rerank is True
        assert details[0].in_post_promote is True
        assert details[1].in_pre_rerank is True
        assert details[1].in_post_rerank is True
        assert details[1].in_post_promote is True

    def test_source_details_hybrid_miss(self):
        """source 未在 pre_rerank 出现 → hybrid_miss。"""
        truth = make_truth(mode="ALL", sources=[
            make_source(book="必修第一册", page_start=10, page_end=15),
            make_source(book="必修第二册", page_start=20, page_end=25),
        ])
        pre_rerank = [make_chunk(book="必修第一册", page=12)]  # 缺必修第二册
        post_rerank = [make_chunk(book="必修第一册", page=12)]
        post_promote = [make_chunk(book="必修第一册", page=12)]
        metrics = compute_l3_metrics(truth, pre_rerank, post_rerank, post_promote)

        details = metrics["source_details"]
        assert details[0].in_pre_rerank is True
        assert details[1].in_pre_rerank is False  # hybrid_miss

    def test_source_details_rerank_drop(self):
        """source 在 pre_rerank 有但 post_rerank 丢失 → rerank_drop。"""
        truth = make_truth(mode="ALL", sources=[
            make_source(book="必修第一册", page_start=10, page_end=15),
            make_source(book="必修第二册", page_start=20, page_end=25),
        ])
        pre_rerank = [make_chunk(book="必修第一册", page=12), make_chunk(book="必修第二册", page=22)]
        post_rerank = [make_chunk(book="必修第一册", page=12)]  # 必修第二册被 rerank 丢弃
        post_promote = [make_chunk(book="必修第一册", page=12)]
        metrics = compute_l3_metrics(truth, pre_rerank, post_rerank, post_promote)

        details = metrics["source_details"]
        assert details[1].in_pre_rerank is True
        assert details[1].in_post_rerank is False  # rerank_drop

    def test_source_details_promote_drop(self):
        """source 在 post_rerank 有但 post_promote 丢失 → promote_drop。"""
        truth = make_truth(mode="ALL", sources=[
            make_source(book="必修第一册", page_start=10, page_end=15),
        ])
        pre_rerank = [make_chunk(book="必修第一册", page=12)]
        post_rerank = [make_chunk(book="必修第一册", page=12)]
        post_promote = [make_chunk(book="必修第二册", page=22)]  # promote 后换了
        metrics = compute_l3_metrics(truth, pre_rerank, post_rerank, post_promote)

        details = metrics["source_details"]
        assert details[0].in_pre_rerank is True
        assert details[0].in_post_rerank is True
        assert details[0].in_post_promote is False  # promote_drop

    def test_source_details_empty(self):
        """没有 required source 时 source_details 为空列表。"""
        truth = make_truth(mode="ANY", sources=[])
        metrics = compute_l3_metrics(truth, [], [], [])
        assert metrics["source_details"] == []


# ===========================================================================
# 14. _build_stats 测试
# ===========================================================================

class TestBuildStats:
    """_build_stats 汇总统计测试。"""

    def _make_result(self, mode="ANY", rerank_hit_rate=1.0, skip_reason=None,
                     evidence_coverage=-1.0, degraded=False) -> L3SampleResult:
        return L3SampleResult(
            sample_id="q001", question="test", mode=mode,
            rerank_hit_rate=rerank_hit_rate, rerank_precision=0.5,
            context_recall=1.0, evidence_coverage=evidence_coverage,
            context_noise_ratio=0.3, promote_effect=0.0,
            skip_reason=skip_reason, degraded=degraded,
        )

    def test_basic_stats(self):
        """基本统计计算。"""
        results = [
            self._make_result(rerank_hit_rate=1.0),
            self._make_result(rerank_hit_rate=0.0),
        ]
        stats = _build_stats(results)
        assert stats["valid_samples"] == 2
        assert stats["skip_count"] == 0
        assert stats["rerank_hit_rate"] == 0.5

    def test_skip_excluded(self):
        """跳过的样本不参与指标计算。"""
        results = [
            self._make_result(rerank_hit_rate=1.0),
            self._make_result(skip_reason="timeout"),
        ]
        stats = _build_stats(results)
        assert stats["valid_samples"] == 1
        assert stats["skip_count"] == 1
        assert stats["rerank_hit_rate"] == 1.0

    def test_any_all_grouping(self):
        """ANY/ALL 分组统计。"""
        results = [
            self._make_result(mode="ANY", rerank_hit_rate=1.0),
            self._make_result(mode="ANY", rerank_hit_rate=0.0),
            self._make_result(mode="ALL", rerank_hit_rate=1.0, evidence_coverage=1.0),
        ]
        stats = _build_stats(results)
        assert "any_mode" in stats
        assert "all_mode" in stats
        assert stats["any_mode"]["count"] == 2
        assert stats["any_mode"]["rerank_hit_rate"] == 0.5
        assert stats["all_mode"]["count"] == 1
        assert stats["all_mode"]["rerank_hit_rate"] == 1.0
        assert stats["all_mode"]["evidence_coverage"] == 1.0

    def test_degraded_counted(self):
        """降级样本仍参与指标计算。"""
        results = [
            self._make_result(rerank_hit_rate=1.0, degraded=True),
        ]
        stats = _build_stats(results)
        assert stats["degraded_count"] == 1
        assert stats["valid_samples"] == 1
        assert stats["rerank_hit_rate"] == 1.0


# ===========================================================================
# 15. eval_shared 共享模块测试
# ===========================================================================

class TestEvalShared:
    """共享数据类验证。"""

    def test_source_is_shared(self):
        """eval_l3 的 Source 来自 eval_shared。"""
        assert Source is SharedSource

    def test_chunk_result_is_shared(self):
        assert ChunkResult is SharedChunkResult

    def test_retrieval_truth_is_shared(self):
        assert RetrievalTruth is SharedRetrievalTruth
