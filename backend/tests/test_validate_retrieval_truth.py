"""
单元测试：validate_retrieval_truth.py 校验脚本和抽样算法

覆盖场景：
1. 校验脚本对 20 条试点数据全部通过
2. pilot_sample_ids.txt 与 pilot.json 的 id 集合完全一致
3. 抽样算法正确性：分桶优先级、去重、回填
4. page_start > page_end 被检出
5. not_in_textbook=true 但 sources 非空被检出
6. mode=ALL 但只有 1 个 required=true 来源被检出
7. book 不在 5 本法定名内被检出
8. evidence.source_index 越界被检出
9. evidence.page 不在对应 source 范围内被检出
"""

import json
import os
import sys
import tempfile

import pytest

# 将 scripts 目录加入 sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from validate_retrieval_truth import (
    validate_business_rules,
    validate_schema,
    run_validation,
)

EVALS_DIR = os.path.join(os.path.dirname(__file__), "..", "evals")


def _load_pilot_data():
    path = os.path.join(EVALS_DIR, "golden_dataset_retrieval_pilot.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_schema():
    path = os.path.join(EVALS_DIR, "schema_retrieval.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_pilot_ids():
    path = os.path.join(EVALS_DIR, "pilot_sample_ids.txt")
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def _make_base_record(**overrides):
    """构造一条合法的记录，用于测试校验规则"""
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
            {"page": 5, "source_index": 0, "confidence": "high", "source": "ai_draft"}
        ],
        "must_include_facts": ["测试事实"],
        "not_in_textbook": False,
    }
    record.update(overrides)
    return record


# ---------- 场景 1: 校验脚本对 20 条试点数据全部通过 ----------

class TestPilotDataPasses:
    def test_all_20_records_pass(self):
        """20 条试点数据全部通过校验"""
        data = _load_pilot_data()
        schema = _load_schema()

        schema_errors = validate_schema(data, schema)
        business_errors = validate_business_rules(data, schema)

        assert len(schema_errors) == 0, f"Schema errors: {schema_errors}"
        assert len(business_errors) == 0, f"Business errors: {business_errors}"

    def test_run_validation_returns_passed(self):
        """run_validation 返回 passed=True"""
        data_path = os.path.join(EVALS_DIR, "golden_dataset_retrieval_pilot.json")
        schema_path = os.path.join(EVALS_DIR, "schema_retrieval.json")
        report = run_validation(data_path, schema_path)
        assert report["passed"] is True
        assert report["total_errors"] == 0
        assert report["total_records"] == 20


# ---------- 场景 2: pilot_sample_ids.txt 与 pilot.json 的 id 集合完全一致 ----------

class TestPilotIdsConsistency:
    def test_ids_match(self):
        """pilot_sample_ids.txt 与 pilot.json 的 id 集合完全一致"""
        txt_ids = set(_load_pilot_ids())
        data = _load_pilot_data()
        json_ids = set(item["id"] for item in data)
        assert txt_ids == json_ids, f"Mismatch: txt={txt_ids - json_ids}, json={json_ids - txt_ids}"

    def test_both_have_20_ids(self):
        """两者都恰好 20 个 id"""
        assert len(_load_pilot_ids()) == 20
        assert len(_load_pilot_data()) == 20


# ---------- 场景 3: 抽样算法正确性 ----------

class TestSamplingAlgorithm:
    def _run_sampling(self, data):
        """复现抽样算法"""
        priorities = ['跨册', '概念', '推理', 'chitchat']
        selected_ids = set()
        selected_items = []
        for cat in priorities:
            candidates = [item for item in data if item.get('category') == cat and item['id'] not in selected_ids]
            candidates.sort(key=lambda x: int(x['id'][1:]))
            take = candidates[:5]
            for item in take:
                selected_ids.add(item['id'])
                selected_items.append(item)
        if len(selected_items) < 20:
            remaining = [item for item in data if item['id'] not in selected_ids]
            remaining.sort(key=lambda x: int(x['id'][1:]))
            needed = 20 - len(selected_items)
            for item in remaining[:needed]:
                selected_ids.add(item['id'])
                selected_items.append(item)
        return selected_ids

    def test_deterministic(self):
        """相同输入数据产生相同结果"""
        golden_path = os.path.join(EVALS_DIR, "golden_dataset.json")
        with open(golden_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        result1 = self._run_sampling(data)
        result2 = self._run_sampling(data)
        assert result1 == result2

    def test_priority_order(self):
        """分桶优先级正确（跨册 > 概念 > 推理 > chitchat）"""
        pilot_ids = _load_pilot_ids()
        data = _load_pilot_data()
        data_map = {item['id']: item for item in data}

        # 跨册（5条）
        cross_book = [pid for pid in pilot_ids if data_map[pid]['category'] == '跨册']
        assert len(cross_book) == 5
        # 概念（5条）
        concept = [pid for pid in pilot_ids if data_map[pid]['category'] == '概念']
        assert len(concept) == 5
        # 推理（5条）
        reasoning = [pid for pid in pilot_ids if data_map[pid]['category'] == '推理']
        assert len(reasoning) == 5
        # chitchat（5条）
        chitchat = [pid for pid in pilot_ids if data_map[pid]['category'] == 'chitchat']
        assert len(chitchat) == 5

    def test_no_duplicates(self):
        """已选样本去重"""
        pilot_ids = _load_pilot_ids()
        assert len(pilot_ids) == len(set(pilot_ids))

    def test_backfill_when_insufficient(self):
        """不足 5 条时按剩余 id 升序回填"""
        # 构造特殊数据：跨册只有 2 条，概念只有 3 条
        special_data = []
        for i in range(1, 109):
            qid = f"q{i:03d}"
            if i <= 2:
                cat = "跨册"
            elif i <= 5:
                cat = "概念"
            elif i <= 10:
                cat = "推理"
            elif i <= 15:
                cat = "chitchat"
            else:
                cat = "边界"
            special_data.append({
                "id": qid, "category": cat,
                "expected_intent": "out_of_scope", "difficulty": "easy",
                "question": f"Q{i}", "expected_sources": [],
                "source_pages": [], "intent": "out_of_scope",
                "ground_truth_answer": ""
            })

        selected = self._run_sampling(special_data)
        assert len(selected) == 20
        # 跨册应有 2 条
        cross = [sid for sid in selected if any(d['id'] == sid and d['category'] == '跨册' for d in special_data)]
        assert len(cross) == 2
        # 概念应有 3 条
        concept = [sid for sid in selected if any(d['id'] == sid and d['category'] == '概念' for d in special_data)]
        assert len(concept) == 3
        # 推理应有 5 条
        reasoning = [sid for sid in selected if any(d['id'] == sid and d['category'] == '推理' for d in special_data)]
        assert len(reasoning) == 5
        # chitchat 应有 5 条
        chitchat = [sid for sid in selected if any(d['id'] == sid and d['category'] == 'chitchat' for d in special_data)]
        assert len(chitchat) == 5
        # 回填 5 条（边界类别，id 最小的 5 条）
        border = [sid for sid in selected if any(d['id'] == sid and d['category'] == '边界' for d in special_data)]
        assert len(border) == 5


# ---------- 场景 4: page_start > page_end 被检出 ----------

class TestPageRangeValidation:
    def test_page_start_greater_than_page_end(self):
        schema = _load_schema()
        record = _make_base_record()
        record["retrieval_truth"]["sources"][0]["page_start"] = 20
        record["retrieval_truth"]["sources"][0]["page_end"] = 10

        errors = validate_business_rules([record], schema)
        rule_names = [e["rule"] for e in errors]
        assert "page_range" in rule_names, f"Expected page_range error, got: {rule_names}"


# ---------- 场景 5: not_in_textbook=true 但 sources 非空被检出 ----------

class TestNotInTextbookValidation:
    def test_not_in_textbook_with_nonempty_sources(self):
        schema = _load_schema()
        record = _make_base_record()
        record["not_in_textbook"] = True
        # sources 非空（保留默认的 1 个 source）

        errors = validate_business_rules([record], schema)
        rule_names = [e["rule"] for e in errors]
        assert "not_in_textbook_empty_sources" in rule_names, f"Got: {rule_names}"


# ---------- 场景 6: mode=ALL 但只有 1 个 required=true 来源被检出 ----------

class TestAllModeMinSources:
    def test_all_mode_with_one_required_source(self):
        schema = _load_schema()
        record = _make_base_record()
        record["retrieval_truth"]["mode"] = "ALL"
        # 默认只有 1 个 source（required=true）

        errors = validate_business_rules([record], schema)
        rule_names = [e["rule"] for e in errors]
        assert "all_mode_min_sources" in rule_names, f"Got: {rule_names}"

    def test_all_mode_with_two_required_sources_passes(self):
        schema = _load_schema()
        record = _make_base_record()
        record["retrieval_truth"]["mode"] = "ALL"
        record["retrieval_truth"]["sources"] = [
            {"book": "必修第一册", "page_start": 1, "page_end": 10, "required": True},
            {"book": "必修第二册", "page_start": 20, "page_end": 30, "required": True},
        ]
        record["evidence"] = [
            {"page": 5, "source_index": 0, "confidence": "high", "source": "ai_draft"},
            {"page": 25, "source_index": 1, "confidence": "high", "source": "ai_draft"},
        ]

        errors = validate_business_rules([record], schema)
        rule_names = [e["rule"] for e in errors]
        assert "all_mode_min_sources" not in rule_names, f"Unexpected error: {errors}"


# ---------- 场景 7: book 不在 5 本法定名内被检出 ----------

class TestValidBook:
    def test_invalid_book_name(self):
        schema = _load_schema()
        record = _make_base_record()
        record["retrieval_truth"]["sources"][0]["book"] = "不存在的书"

        # JSON Schema 校验也应捕获（enum 限制）
        schema_errors = validate_schema([record], schema)
        # 业务规则校验
        business_errors = validate_business_rules([record], schema)

        all_rules = [e["rule"] for e in schema_errors + business_errors]
        assert any(r in all_rules for r in ["json_schema", "valid_book"]), f"Got: {all_rules}"


# ---------- 场景 8: evidence.source_index 越界被检出 ----------

class TestEvidenceSourceIndex:
    def test_source_index_out_of_bounds(self):
        schema = _load_schema()
        record = _make_base_record()
        record["evidence"] = [
            {"page": 5, "source_index": 5, "confidence": "high", "source": "ai_draft"}
        ]
        # sources 只有 1 个，source_index=5 越界

        errors = validate_business_rules([record], schema)
        rule_names = [e["rule"] for e in errors]
        assert "evidence_source_index_valid" in rule_names, f"Got: {rule_names}"

    def test_negative_source_index(self):
        schema = _load_schema()
        record = _make_base_record()
        record["evidence"] = [
            {"page": 5, "source_index": -1, "confidence": "high", "source": "ai_draft"}
        ]

        errors = validate_business_rules([record], schema)
        rule_names = [e["rule"] for e in errors]
        assert "evidence_source_index_valid" in rule_names, f"Got: {rule_names}"


# ---------- 场景 9: evidence.page 不在对应 source 范围内被检出 ----------

class TestEvidencePageInRange:
    def test_evidence_page_out_of_range(self):
        schema = _load_schema()
        record = _make_base_record()
        # source: page_start=1, page_end=10
        record["evidence"] = [
            {"page": 99, "source_index": 0, "confidence": "high", "source": "ai_draft"}
        ]

        errors = validate_business_rules([record], schema)
        rule_names = [e["rule"] for e in errors]
        assert "evidence_page_in_range" in rule_names, f"Got: {rule_names}"

    def test_evidence_page_at_boundary_passes(self):
        schema = _load_schema()
        record = _make_base_record()
        # source: page_start=1, page_end=10
        record["evidence"] = [
            {"page": 1, "source_index": 0, "confidence": "high", "source": "ai_draft"},
        ]
        # page=1 恰好等于 page_start，应通过

        errors = validate_business_rules([record], schema)
        rule_names = [e["rule"] for e in errors]
        assert "evidence_page_in_range" not in rule_names, f"Unexpected: {errors}"


# ---------- 额外测试：id 唯一性 ----------

class TestUniqueId:
    def test_duplicate_id_detected(self):
        schema = _load_schema()
        record1 = _make_base_record(id="q001")
        record2 = _make_base_record(id="q001")
        errors = validate_business_rules([record1, record2], schema)
        rule_names = [e["rule"] for e in errors]
        assert "unique_id" in rule_names, f"Got: {rule_names}"


# ---------- 额外测试：question 非空 ----------

class TestQuestionNonempty:
    def test_empty_question_detected(self):
        schema = _load_schema()
        record = _make_base_record(question="")
        errors = validate_business_rules([record], schema)
        rule_names = [e["rule"] for e in errors]
        assert "question_nonempty" in rule_names, f"Got: {rule_names}"

    def test_whitespace_question_detected(self):
        schema = _load_schema()
        record = _make_base_record(question="   ")
        errors = validate_business_rules([record], schema)
        rule_names = [e["rule"] for e in errors]
        assert "question_nonempty" in rule_names, f"Got: {rule_names}"
