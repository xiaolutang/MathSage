"""
单元测试：eval_l1_quality.py L1 数据集质量度量脚本

覆盖场景：
1. 正常：对 153 条数据运行输出 5 个指标分数
2. 正常：故意破坏一条数据检测到并报告
3. 正常：--verbose 模式输出逐条详情
4. 边界：构造 5 条已知数据集手动验证分数
5. 边界：空数据集输入不崩溃
6. 回归：5 个 proxy 指标的 is_proxy 字段存在
"""

import json
import os
import sys
import tempfile

import pytest

# 将 scripts 目录加入 sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from eval_l1_quality import (
    compute_any_all_correctness,
    compute_evidence_coverage,
    compute_not_in_textbook_correctness,
    compute_structure_validity,
    compute_truth_completeness,
    run_quality_eval,
    load_json,
)

EVALS_DIR = os.path.join(os.path.dirname(__file__), "..", "evals")


def _load_schema():
    path = os.path.join(EVALS_DIR, "schema_retrieval.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _make_base_record(**overrides):
    """构造一条合法的记录，用于测试"""
    record = {
        "id": "q999",
        "question": "测试问题",
        "category": "概念",
        "expected_intent": "math_concept",
        "difficulty": "easy",
        "retrieval_truth": {
            "mode": "ANY",
            "sources": [
                {"book": "必修第一册", "page_start": 1, "page_end": 10, "required": True}
            ],
        },
        "evidence": [
            {"page": 5, "source_index": 0, "confidence": "high", "source": "retrieval_verified"}
        ],
        "must_include_facts": ["测试事实"],
        "not_in_textbook": False,
    }
    record.update(overrides)
    return record


def _make_all_record(qid="q998"):
    """构造一条 ALL 模式的合法记录"""
    return {
        "id": qid,
        "question": "跨册测试问题",
        "category": "跨册",
        "expected_intent": "math_reasoning",
        "difficulty": "hard",
        "retrieval_truth": {
            "mode": "ALL",
            "sources": [
                {"book": "必修第一册", "page_start": 1, "page_end": 10, "required": True},
                {"book": "必修第二册", "page_start": 20, "page_end": 30, "required": True},
            ],
        },
        "evidence": [
            {"page": 5, "source_index": 0, "confidence": "high", "source": "retrieval_verified"},
            {"page": 25, "source_index": 1, "confidence": "high", "source": "chroma_verified"},
        ],
        "must_include_facts": ["事实1", "事实2"],
        "not_in_textbook": False,
    }


def _make_nit_record(qid="q997"):
    """构造一条教材外记录"""
    return {
        "id": qid,
        "question": "今天天气怎么样",
        "category": "chitchat",
        "expected_intent": "chitchat",
        "difficulty": "easy",
        "retrieval_truth": {
            "mode": "ANY",
            "sources": [],
        },
        "evidence": [],
        "must_include_facts": [],
        "not_in_textbook": True,
    }


def _make_out_of_scope_with_sources(qid="q996"):
    """构造一条 expected_intent=out_of_scope 但有 sources 的记录（应产生 warning）"""
    return {
        "id": qid,
        "question": "复利和等比数列有什么关系",
        "category": "推理",
        "expected_intent": "out_of_scope",
        "difficulty": "medium",
        "retrieval_truth": {
            "mode": "ANY",
            "sources": [
                {"book": "选择性必修第二册", "page_start": 10, "page_end": 20, "required": True}
            ],
        },
        "evidence": [
            {"page": 15, "source_index": 0, "confidence": "high", "source": "manual"},
        ],
        "must_include_facts": ["等比数列", "复利公式"],
        "not_in_textbook": False,
    }


def _make_no_evidence_record(qid="q995"):
    """构造一条缺 evidence 的记录"""
    return {
        "id": qid,
        "question": "缺证据的测试题",
        "category": "概念",
        "expected_intent": "math_concept",
        "difficulty": "easy",
        "retrieval_truth": {
            "mode": "ANY",
            "sources": [
                {"book": "必修第一册", "page_start": 1, "page_end": 10, "required": True}
            ],
        },
        "evidence": [],  # 空 evidence
        "must_include_facts": ["测试事实"],
        "not_in_textbook": False,
    }


# ---------- 场景 1: 正常对 153 条数据运行 ----------

class TestRealDataset:
    def test_five_metrics_scores(self):
        """对 153 条数据运行输出 5 个指标分数"""
        dataset_path = os.path.join(EVALS_DIR, "golden_dataset_retrieval_v1.json")
        report = run_quality_eval(dataset_path, verbose=False)

        assert report["total_records"] > 0
        assert report["valid_records"] > 0
        assert report["total_records"] == report["valid_records"] + report["not_in_textbook_records"]

        metrics = report["metrics"]
        assert len(metrics) == 5

        # 每个指标都有 score 且在 [0, 1] 范围内
        for name, metric in metrics.items():
            assert "score" in metric, f"{name} 缺少 score"
            assert 0.0 <= metric["score"] <= 1.0, f"{name} score={metric['score']} 超出 [0,1]"
            assert "is_proxy" in metric, f"{name} 缺少 is_proxy"

    def test_structure_validity_perfect(self):
        """结构合法率应为 1.0（数据集已通过校验）"""
        dataset_path = os.path.join(EVALS_DIR, "golden_dataset_retrieval_v1.json")
        report = run_quality_eval(dataset_path)
        assert report["metrics"]["structure_validity"]["score"] == 1.0

    def test_any_all_correctness_perfect(self):
        """ANY/ALL 标注正确率应为 1.0"""
        dataset_path = os.path.join(EVALS_DIR, "golden_dataset_retrieval_v1.json")
        report = run_quality_eval(dataset_path)
        assert report["metrics"]["any_all_correctness"]["score"] == 1.0


# ---------- 场景 2: 故意破坏一条数据 ----------

class TestBrokenData:
    def test_not_in_textbook_with_sources_detected(self):
        """not_in_textbook=true 但 sources 非空被检测到"""
        data = [_make_base_record(), _make_nit_record()]
        # 破坏: nit 记录加上 sources
        data[1]["retrieval_truth"]["sources"] = [
            {"book": "必修第一册", "page_start": 1, "page_end": 10, "required": True}
        ]

        result = compute_not_in_textbook_correctness(data, verbose=True)
        assert result["hard_fail_count"] == 1
        assert len(result["hard_fails"]) == 1
        assert result["hard_fails"][0]["id"] == "q997"

    def test_single_source_with_all_mode_detected(self):
        """单来源 + ALL 模式被检测到（同时触发两条规则）"""
        data = [_make_base_record()]
        data[0]["retrieval_truth"]["mode"] = "ALL"
        # 单来源但 mode=ALL，违反规则（single_source_must_be_any + all_mode_min_required）

        result = compute_any_all_correctness(data, verbose=True)
        # 单来源 ALL 同时触发: single_source_must_be_any 和 all_mode_min_required
        assert result["violation_count"] == 2
        violations = result["violations"]
        rules = [v["rule"] for v in violations]
        assert "all_mode_min_required" in rules
        assert "single_source_must_be_any" in rules

    def test_broken_structure_detected(self):
        """破坏结构被检测到"""
        schema = _load_schema()
        data = [_make_base_record()]
        data[0]["retrieval_truth"]["sources"][0]["page_start"] = 100
        data[0]["retrieval_truth"]["sources"][0]["page_end"] = 1  # page_start > page_end

        result = compute_structure_validity(data, schema, verbose=True)
        assert result["pass_count"] < result["total_count"]


# ---------- 场景 3: --verbose 模式 ----------

class TestVerboseMode:
    def test_verbose_shows_details(self):
        """--verbose 模式输出详情"""
        data = [_make_base_record(), _make_no_evidence_record()]
        result = compute_evidence_coverage(data, verbose=True)
        # 应该有 fail_list
        assert "fail_list" in result
        # no_evidence 记录应在 fail_list 中
        fail_ids = [f["id"] for f in result.get("fail_list", [])]
        assert "q995" in fail_ids

    def test_verbose_truth_completeness(self):
        """verbose 模式显示真值完整度详情"""
        data = [_make_base_record()]
        # 清空 must_include_facts
        data[0]["must_include_facts"] = []
        result = compute_truth_completeness(data, verbose=True)
        assert "fail_list" in result
        assert len(result["fail_list"]) == 1
        assert result["fail_list"][0]["id"] == "q999"


# ---------- 场景 4: 构造 5 条已知数据集手动验证 ----------

class TestKnownDataset:
    def _build_known_dataset(self):
        """构造 5 条已知数据：
        1. q001: 正常 ANY 单来源（有 evidence，有 facts）
        2. q002: ALL 模式双来源（有 evidence，有 facts）
        3. q003: 教材外（not_in_textbook=true）
        4. q004: 缺 evidence（source 无 evidence 覆盖）
        5. q005: out_of_scope + not_in_textbook=false + 有 sources（warning）
        """
        return [
            _make_base_record(id="q001"),
            _make_all_record(qid="q002"),
            _make_nit_record(qid="q003"),
            _make_no_evidence_record(qid="q004"),
            _make_out_of_scope_with_sources(qid="q005"),
        ]

    def test_structure_validity_score(self):
        """5 条合法数据，结构合法率应为 1.0"""
        schema = _load_schema()
        data = self._build_known_dataset()
        result = compute_structure_validity(data, schema)
        assert result["score"] == 1.0
        assert result["pass_count"] == 5

    def test_evidence_coverage_score(self):
        """
        有效记录 = q001, q002, q004, q005（4 条）
        sources:
          q001: 1 source (有 1 evidence) -> covered
          q002: 2 sources (各有 1 evidence) -> 2 covered
          q004: 1 source (0 evidence) -> 0 covered
          q005: 1 source (有 1 evidence) -> covered
        总 sources = 5, covered = 4
        score = 4/5 = 0.8
        """
        data = self._build_known_dataset()
        result = compute_evidence_coverage(data, verbose=True)
        assert result["total_sources"] == 5
        assert result["sources_with_evidence"] == 4
        assert result["score"] == 0.8

    def test_truth_completeness_score(self):
        """
        有效记录 = q001, q002, q004, q005（4 条）
        must_include_facts:
          q001: ["测试事实"] -> nonempty
          q002: ["事实1", "事实2"] -> nonempty
          q004: ["测试事实"] -> nonempty
          q005: ["等比数列", "复利公式"] -> nonempty
        facts_nonempty_rate = 4/4 = 1.0

        binary_coverage:
          sources_with_evidence: q001(1/1) + q002(2/2) + q004(0/1) + q005(1/1) = 4
          total_sources = 1+2+1+1 = 5
          binary_coverage = 4/5 = 0.8

        score = 0.5 * 1.0 + 0.5 * 0.8 = 0.9
        """
        data = self._build_known_dataset()
        result = compute_truth_completeness(data)
        assert result["must_include_facts_nonempty_rate"] == 1.0
        assert result["evidence_binary_coverage"] == 0.8
        assert result["score"] == 0.9

    def test_any_all_correctness_score(self):
        """
        有效记录 = q001(ANY,1src), q002(ALL,2src), q004(ANY,1src), q005(ANY,1src)
        全部合规 -> score = 1.0
        """
        data = self._build_known_dataset()
        result = compute_any_all_correctness(data)
        assert result["score"] == 1.0
        assert result["violation_count"] == 0

    def test_not_in_textbook_correctness_score(self):
        """
        教材外记录: q003（not_in_textbook=true, sources=[]）-> 合规
        out_of_scope 有 sources: q005 -> warning
        hard_fail_count = 0, warning_count = 1
        score = 1/1 = 1.0
        """
        data = self._build_known_dataset()
        result = compute_not_in_textbook_correctness(data, verbose=True)
        assert result["hard_fail_count"] == 0
        assert result["warning_count"] == 1
        assert result["score"] == 1.0


# ---------- 场景 5: 空数据集 ----------

class TestEmptyDataset:
    def test_empty_structure_validity(self):
        """空数据集不崩溃"""
        schema = _load_schema()
        result = compute_structure_validity([], schema)
        assert result["score"] == 0.0
        assert result["total_count"] == 0
        assert result["pass_count"] == 0

    def test_empty_evidence_coverage(self):
        """空数据集不崩溃"""
        result = compute_evidence_coverage([])
        assert result["score"] == 0.0
        assert result["total_sources"] == 0

    def test_empty_truth_completeness(self):
        """空数据集不崩溃"""
        result = compute_truth_completeness([])
        assert result["score"] == 0.0

    def test_empty_any_all(self):
        """空数据集不崩溃"""
        result = compute_any_all_correctness([])
        assert result["score"] == 0.0
        assert result["total_count"] == 0

    def test_empty_not_in_textbook(self):
        """空数据集不崩溃"""
        result = compute_not_in_textbook_correctness([])
        assert result["score"] == 0.0

    def test_run_quality_eval_empty(self):
        """空数据集完整评估不崩溃"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump([], f)
            f.flush()
            try:
                report = run_quality_eval(f.name)
                assert report["total_records"] == 0
                assert report["valid_records"] == 0
                assert report["not_in_textbook_records"] == 0
                for name, metric in report["metrics"].items():
                    assert metric["score"] == 0.0
            finally:
                os.unlink(f.name)


# ---------- 场景 6: 回归 is_proxy 字段 ----------

class TestIsProxyField:
    def test_all_metrics_have_is_proxy(self):
        """所有 5 个指标都有 is_proxy 字段"""
        dataset_path = os.path.join(EVALS_DIR, "golden_dataset_retrieval_v1.json")
        report = run_quality_eval(dataset_path)

        expected_proxy = {
            "structure_validity": False,
            "evidence_coverage": True,
            "truth_completeness": True,
            "any_all_correctness": False,
            "not_in_textbook_correctness": False,
        }

        for name, expected in expected_proxy.items():
            metric = report["metrics"][name]
            assert "is_proxy" in metric, f"{name} 缺少 is_proxy 字段"
            assert metric["is_proxy"] == expected, (
                f"{name}.is_proxy={metric['is_proxy']}, expected={expected}"
            )

    def test_proxy_metrics_labeled(self):
        """proxy 指标标明 is_proxy=True"""
        data = [_make_base_record()]
        assert compute_evidence_coverage(data)["is_proxy"] is True
        assert compute_truth_completeness(data)["is_proxy"] is True

    def test_non_proxy_metrics_labeled(self):
        """非 proxy 指标标明 is_proxy=False"""
        schema = _load_schema()
        data = [_make_base_record()]
        assert compute_structure_validity(data, schema)["is_proxy"] is False
        assert compute_any_all_correctness(data)["is_proxy"] is False
        assert compute_not_in_textbook_correctness(data)["is_proxy"] is False


# ---------- 额外测试：ANY/ALL 规则覆盖 ----------

class TestAnyAllRules:
    def test_single_source_all_mode_violation(self):
        """单来源 ALL 模式违反两条规则"""
        data = [_make_base_record()]
        data[0]["retrieval_truth"]["mode"] = "ALL"
        result = compute_any_all_correctness(data, verbose=True)
        assert result["violation_count"] >= 1
        rules = [v["rule"] for v in result["violations"]]
        # 应同时触发 single_source_must_be_any 和 all_mode_min_required
        assert "single_source_must_be_any" in rules
        assert "all_mode_min_required" in rules

    def test_multi_source_any_all_required_legal(self):
        """多来源 ANY + 全 required 是合法的"""
        data = [{
            "id": "q900",
            "question": "测试题",
            "category": "概念",
            "expected_intent": "math_concept",
            "difficulty": "easy",
            "retrieval_truth": {
                "mode": "ANY",
                "sources": [
                    {"book": "必修第一册", "page_start": 1, "page_end": 10, "required": True},
                    {"book": "必修第二册", "page_start": 20, "page_end": 30, "required": True},
                ],
            },
            "evidence": [
                {"page": 5, "source_index": 0, "confidence": "high", "source": "retrieval_verified"},
                {"page": 25, "source_index": 1, "confidence": "high", "source": "chroma_verified"},
            ],
            "must_include_facts": ["事实1"],
            "not_in_textbook": False,
        }]
        result = compute_any_all_correctness(data)
        assert result["score"] == 1.0
        assert result["violation_count"] == 0

    def test_all_mode_with_optional_source(self):
        """ALL 模式 + optional source（required=false）合法"""
        data = [{
            "id": "q901",
            "question": "测试题",
            "category": "跨册",
            "expected_intent": "math_reasoning",
            "difficulty": "hard",
            "retrieval_truth": {
                "mode": "ALL",
                "sources": [
                    {"book": "必修第一册", "page_start": 1, "page_end": 10, "required": True},
                    {"book": "必修第二册", "page_start": 20, "page_end": 30, "required": True},
                    {"book": "选择性必修第一册", "page_start": 50, "page_end": 60, "required": False},
                ],
            },
            "evidence": [
                {"page": 5, "source_index": 0, "confidence": "high", "source": "retrieval_verified"},
                {"page": 25, "source_index": 1, "confidence": "high", "source": "chroma_verified"},
            ],
            "must_include_facts": ["事实1"],
            "not_in_textbook": False,
        }]
        result = compute_any_all_correctness(data)
        assert result["score"] == 1.0
        assert result["violation_count"] == 0


# ---------- 额外测试：教材外标注规则覆盖 ----------

class TestNotInTextbookRules:
    def test_nit_with_sources_hard_fail(self):
        """not_in_textbook=true + sources 非空 = hard fail"""
        data = [_make_nit_record()]
        data[0]["retrieval_truth"]["sources"] = [
            {"book": "必修第一册", "page_start": 1, "page_end": 10, "required": True}
        ]
        result = compute_not_in_textbook_correctness(data, verbose=True)
        assert result["hard_fail_count"] == 1
        assert result["score"] == 0.0

    def test_out_of_scope_with_sources_warning(self):
        """out_of_scope + not_in_textbook=false + sources = warning"""
        data = [_make_out_of_scope_with_sources()]
        result = compute_not_in_textbook_correctness(data, verbose=True)
        assert result["warning_count"] == 1
        assert result["hard_fail_count"] == 0
        assert result["score"] == 1.0  # score 只看 hard fail

    def test_chitchat_with_sources_warning(self):
        """chitchat + not_in_textbook=false + sources = warning"""
        data = [{
            "id": "q910",
            "question": "你好",
            "category": "chitchat",
            "expected_intent": "chitchat",
            "difficulty": "easy",
            "retrieval_truth": {
                "mode": "ANY",
                "sources": [
                    {"book": "必修第一册", "page_start": 1, "page_end": 10, "required": True}
                ],
            },
            "evidence": [],
            "must_include_facts": [],
            "not_in_textbook": False,
        }]
        result = compute_not_in_textbook_correctness(data, verbose=True)
        assert result["warning_count"] == 1

    def test_normal_record_no_warning(self):
        """正常 math_concept 记录不产生 warning"""
        data = [_make_base_record()]
        result = compute_not_in_textbook_correctness(data, verbose=True)
        assert result["hard_fail_count"] == 0
        assert result["warning_count"] == 0
