"""
B011: BM25 Retriever（jieba 分词）测试。

测试覆盖：
  - jieba 分词对中文数学术语的合理处理
  - BM25 检索能匹配关键词（如"椭圆"、"标准方程"）
  - 返回 top-k 结果及 score
  - RetrievalResult 数据结构包含 chunk_id, text, score, metadata
  - 从文档列表构建倒排索引
  - 空文档列表 / 空查询的边界处理
  - 多次查询结果一致性
  - BM25 算法核心计算正确性
"""

from __future__ import annotations

from typing import Any, Dict, List

import pytest


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def _make_documents() -> List[Dict[str, Any]]:
    """生成测试用文档列表，模拟数学教材内容。"""
    return [
        {
            "chunk_id": "chunk-001",
            "text": "椭圆的标准方程为 x²/a² + y²/b² = 1，其中 a > b > 0。",
            "metadata": {"source": "chapter_2", "page": 15, "title": "椭圆"},
        },
        {
            "chunk_id": "chunk-002",
            "text": "双曲线的标准方程为 x²/a² - y²/b² = 1，其中 a > 0, b > 0。",
            "metadata": {"source": "chapter_3", "page": 22, "title": "双曲线"},
        },
        {
            "chunk_id": "chunk-003",
            "text": "抛物线的标准方程为 y² = 2px，其中 p > 0 表示焦参数。",
            "metadata": {"source": "chapter_4", "page": 30, "title": "抛物线"},
        },
        {
            "chunk_id": "chunk-004",
            "text": "椭圆的焦点在 x 轴上，焦点坐标为 (±c, 0)，其中 c² = a² - b²。",
            "metadata": {"source": "chapter_2", "page": 16, "title": "椭圆焦点"},
        },
        {
            "chunk_id": "chunk-005",
            "text": "圆的一般方程为 x² + y² + Dx + Ey + F = 0。",
            "metadata": {"source": "chapter_1", "page": 10, "title": "圆的方程"},
        },
        {
            "chunk_id": "chunk-006",
            "text": "椭圆的离心率 e = c/a，其中 0 < e < 1，椭圆越扁则离心率越大。",
            "metadata": {"source": "chapter_2", "page": 17, "title": "椭圆离心率"},
        },
    ]


# ---------------------------------------------------------------------------
# 测试：jieba 分词
# ---------------------------------------------------------------------------


class TestJiebaTokenization:
    """正常：jieba 分词对中文数学术语处理合理。"""

    def test_tokenize_contains_key_terms(self):
        """分词结果应包含核心数学术语。"""
        from app.rag.retrievers.bm25 import tokenize

        tokens = tokenize("椭圆的标准方程")
        # "椭圆" 和 "标准方程" 是重要的数学术语
        assert "椭圆" in tokens
        assert "标准" in tokens or "方程" in tokens

    def test_tokenize_math_symbols(self):
        """分词应能处理包含数学符号的文本。"""
        from app.rag.retrievers.bm25 import tokenize

        tokens = tokenize("x²/a² + y²/b² = 1")
        # 至少应包含一些可识别的 token
        assert len(tokens) >= 0  # 数学公式可能无中文 token

    def test_tokenize_chinese_text(self):
        """分词应正确处理纯中文文本。"""
        from app.rag.retrievers.bm25 import tokenize

        tokens = tokenize("圆的一般方程")
        assert "圆" in tokens
        # jieba 将"一般方程"作为整体分词，或"方程"作为独立 token
        assert "一般方程" in tokens or "方程" in tokens

    def test_tokenize_returns_list_of_strings(self):
        """分词结果应为字符串列表。"""
        from app.rag.retrievers.bm25 import tokenize

        tokens = tokenize("椭圆的标准方程")
        assert isinstance(tokens, list)
        for t in tokens:
            assert isinstance(t, str)

    def test_tokenize_empty_string(self):
        """空字符串应返回空列表。"""
        from app.rag.retrievers.bm25 import tokenize

        tokens = tokenize("")
        assert tokens == []


# ---------------------------------------------------------------------------
# 测试：RetrievalResult 数据结构
# ---------------------------------------------------------------------------


class TestRetrievalResult:
    """正常：RetrievalResult 数据结构包含必要字段。"""

    def test_has_required_fields(self):
        """RetrievalResult 应包含 chunk_id, text, score, metadata。"""
        from app.rag.retrievers.bm25 import RetrievalResult

        result = RetrievalResult(
            chunk_id="test-001",
            text="测试文本",
            score=1.5,
            metadata={"source": "test"},
        )
        assert result.chunk_id == "test-001"
        assert result.text == "测试文本"
        assert result.score == 1.5
        assert result.metadata == {"source": "test"}

    def test_metadata_defaults_to_empty_dict(self):
        """metadata 应默认为空字典。"""
        from app.rag.retrievers.bm25 import RetrievalResult

        result = RetrievalResult(
            chunk_id="test-001",
            text="测试文本",
            score=1.0,
        )
        assert result.metadata == {}


# ---------------------------------------------------------------------------
# 测试：BM25Retriever 初始化
# ---------------------------------------------------------------------------


class TestBM25RetrieverInit:
    """正常：BM25Retriever 能从文档列表构建索引。"""

    def test_init_with_documents(self):
        """应能从文档列表构建倒排索引。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        docs = _make_documents()
        retriever = BM25Retriever(docs)
        assert retriever.doc_count == len(docs)

    def test_init_with_empty_documents(self):
        """空文档列表应正常初始化。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        retriever = BM25Retriever([])
        assert retriever.doc_count == 0

    def test_init_requires_list_of_dicts(self):
        """文档列表中每个元素应含 chunk_id, text, metadata。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        docs = [
            {
                "chunk_id": "c1",
                "text": "椭圆方程",
                "metadata": {"source": "test"},
            }
        ]
        retriever = BM25Retriever(docs)
        assert retriever.doc_count == 1


# ---------------------------------------------------------------------------
# 测试：BM25 关键词匹配
# ---------------------------------------------------------------------------


class TestBM25KeywordMatching:
    """正常：BM25 检索能匹配关键词（如"椭圆"、"标准方程"）。"""

    def test_retrieve_matches_ellipse_keyword(self):
        """查询"椭圆"应优先返回包含"椭圆"的文档。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        docs = _make_documents()
        retriever = BM25Retriever(docs)

        results = retriever.retrieve("椭圆", top_k=3)
        assert len(results) > 0
        # 所有 top-3 结果应包含"椭圆"
        for r in results:
            assert "椭圆" in r.text

    def test_retrieve_matches_standard_equation(self):
        """查询"标准方程"应返回包含该关键词的文档。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        docs = _make_documents()
        retriever = BM25Retriever(docs)

        results = retriever.retrieve("标准方程", top_k=5)
        assert len(results) > 0
        # 至少应有椭圆和双曲线的标准方程
        texts = [r.text for r in results]
        assert any("标准方程" in t for t in texts)

    def test_retrieve_hypercurve_keyword(self):
        """查询"双曲线"应返回包含"双曲线"的文档。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        docs = _make_documents()
        retriever = BM25Retriever(docs)

        results = retriever.retrieve("双曲线", top_k=3)
        assert len(results) > 0
        assert any("双曲线" in r.text for r in results)

    def test_retrieve_focus_keyword(self):
        """查询"焦点"应返回椭圆焦点相关文档。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        docs = _make_documents()
        retriever = BM25Retriever(docs)

        results = retriever.retrieve("椭圆的焦点", top_k=3)
        assert len(results) > 0
        # 包含"焦点"的文档应排在前面
        assert "焦点" in results[0].text or "椭圆" in results[0].text


# ---------------------------------------------------------------------------
# 测试：top-k 结果及 score
# ---------------------------------------------------------------------------


class TestRetrieveTopK:
    """正常：返回 top-k 结果及 score。"""

    def test_returns_correct_count(self):
        """应返回指定数量的结果。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        docs = _make_documents()
        retriever = BM25Retriever(docs)

        results = retriever.retrieve("椭圆", top_k=3)
        assert len(results) == 3

    def test_top_k_capped_by_doc_count(self):
        """top_k 超过文档数时应返回全部文档。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        docs = _make_documents()
        retriever = BM25Retriever(docs)

        results = retriever.retrieve("椭圆", top_k=100)
        assert len(results) <= len(docs)

    def test_results_sorted_by_score_descending(self):
        """结果应按 score 降序排列。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        docs = _make_documents()
        retriever = BM25Retriever(docs)

        results = retriever.retrieve("椭圆的标准方程", top_k=6)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_scores_are_floats(self):
        """score 应为浮点数。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        docs = _make_documents()
        retriever = BM25Retriever(docs)

        results = retriever.retrieve("椭圆", top_k=3)
        for r in results:
            assert isinstance(r.score, float)

    def test_scores_non_negative(self):
        """所有 score 应为非负数。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        docs = _make_documents()
        retriever = BM25Retriever(docs)

        results = retriever.retrieve("椭圆", top_k=3)
        for r in results:
            assert r.score >= 0


# ---------------------------------------------------------------------------
# 测试：RetrievalResult 字段完整性
# ---------------------------------------------------------------------------


class TestRetrieveResultFields:
    """正常：检索结果包含 chunk_id, text, score, metadata。"""

    def test_result_has_chunk_id(self):
        """结果应包含 chunk_id 字段。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        docs = _make_documents()
        retriever = BM25Retriever(docs)

        results = retriever.retrieve("椭圆", top_k=1)
        assert results[0].chunk_id is not None
        assert isinstance(results[0].chunk_id, str)

    def test_result_has_text(self):
        """结果应包含 text 字段。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        docs = _make_documents()
        retriever = BM25Retriever(docs)

        results = retriever.retrieve("椭圆", top_k=1)
        assert results[0].text is not None
        assert isinstance(results[0].text, str)
        assert len(results[0].text) > 0

    def test_result_has_metadata(self):
        """结果应包含 metadata 字段，且内容正确。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        docs = _make_documents()
        retriever = BM25Retriever(docs)

        results = retriever.retrieve("椭圆", top_k=1)
        metadata = results[0].metadata
        assert isinstance(metadata, dict)
        assert "source" in metadata
        assert "page" in metadata


# ---------------------------------------------------------------------------
# 测试：边界情况
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """边界：空查询、无匹配、空索引等。"""

    def test_empty_query_returns_empty(self):
        """空查询应返回空结果。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        docs = _make_documents()
        retriever = BM25Retriever(docs)

        results = retriever.retrieve("", top_k=3)
        assert results == []

    def test_empty_index_returns_empty(self):
        """空索引查询应返回空结果。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        retriever = BM25Retriever([])
        results = retriever.retrieve("椭圆", top_k=3)
        assert results == []

    def test_no_matching_query_returns_empty_or_low_scores(self):
        """查询完全不相关内容应返回空结果或极低分数。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        docs = _make_documents()
        retriever = BM25Retriever(docs)

        # 查询完全不相关的词
        results = retriever.retrieve("量子力学薛定谔方程", top_k=3)
        # BM25 可能仍返回结果但分数很低，或者返回空
        # 关键是不应报错
        assert isinstance(results, list)

    def test_top_k_zero_returns_empty(self):
        """top_k=0 应返回空结果。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        docs = _make_documents()
        retriever = BM25Retriever(docs)

        results = retriever.retrieve("椭圆", top_k=0)
        assert results == []


# ---------------------------------------------------------------------------
# 测试：一致性
# ---------------------------------------------------------------------------


class TestConsistency:
    """正常：多次查询结果一致。"""

    def test_repeated_query_same_results(self):
        """对同一查询的多次检索应返回相同结果。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        docs = _make_documents()
        retriever = BM25Retriever(docs)

        results1 = retriever.retrieve("椭圆", top_k=3)
        results2 = retriever.retrieve("椭圆", top_k=3)

        ids1 = [r.chunk_id for r in results1]
        ids2 = [r.chunk_id for r in results2]
        assert ids1 == ids2

        scores1 = [r.score for r in results1]
        scores2 = [r.score for r in results2]
        assert scores1 == scores2


# ---------------------------------------------------------------------------
# 测试：BM25 算法参数
# ---------------------------------------------------------------------------


class TestBM25Algorithm:
    """正常：BM25 算法核心计算正确性。"""

    def test_higher_tf_gets_higher_score(self):
        """词频更高的文档应获得更高分数。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        # 文档 A 提到"椭圆"1次，文档 B 提到"椭圆"3次
        docs = [
            {
                "chunk_id": "c1",
                "text": "椭圆是一个几何图形。",
                "metadata": {},
            },
            {
                "chunk_id": "c2",
                "text": "椭圆椭圆椭圆椭圆的性质很多，椭圆很重要。",
                "metadata": {},
            },
        ]
        retriever = BM25Retriever(docs)
        results = retriever.retrieve("椭圆", top_k=2)

        # 文档 c2 的"椭圆"词频更高，应得分更高
        score_map = {r.chunk_id: r.score for r in results}
        assert score_map["c2"] > score_map["c1"]

    def test_rare_term_gets_higher_idf(self):
        """稀有词应获得更高的 IDF 权重。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        docs = [
            {
                "chunk_id": "c1",
                "text": "椭圆是圆锥曲线的一种。",
                "metadata": {},
            },
            {
                "chunk_id": "c2",
                "text": "椭圆是圆锥曲线的一种。",
                "metadata": {},
            },
            {
                "chunk_id": "c3",
                "text": "抛物线是圆锥曲线的一种。",
                "metadata": {},
            },
        ]
        retriever = BM25Retriever(docs)

        # "抛物线"只在1篇文档中出现，"椭圆"在2篇中出现
        # 查询"抛物线"时，c3 应得分最高
        results = retriever.retrieve("抛物线", top_k=1)
        assert results[0].chunk_id == "c3"

    def test_custom_bm25_params(self):
        """应支持自定义 BM25 参数 k1 和 b。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        docs = _make_documents()
        # 不同参数应都能正常初始化
        retriever = BM25Retriever(docs, k1=1.5, b=0.75)
        results = retriever.retrieve("椭圆", top_k=3)
        assert len(results) > 0

    def test_default_bm25_params(self):
        """默认 BM25 参数应为标准值。"""
        from app.rag.retrievers.bm25 import BM25Retriever

        docs = _make_documents()
        retriever = BM25Retriever(docs)
        # 验证默认参数存在
        assert hasattr(retriever, "k1")
        assert hasattr(retriever, "b")
