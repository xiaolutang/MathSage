#!/usr/bin/env python3
"""
L1 数据集质量度量脚本 eval_l1_quality.py

自动计算 5 个 L1 数据集质量代理指标：
1. 结构合法率（完全自动）
2. 证据覆盖度 proxy（原文可证率代理）
3. 真值完整度 proxy（题目-真值一致率代理）
4. ANY/ALL 标注正确率
5. 教材外标注正确率

指标明确标注为 proxy_score，不等于 PDF 原文人工验证。

用法:
    python3 scripts/eval_l1_quality.py --dataset evals/golden_dataset_retrieval_v1.json
    python3 scripts/eval_l1_quality.py --dataset evals/golden_dataset_retrieval_v1.json --verbose
    python3 scripts/eval_l1_quality.py --dataset evals/golden_dataset_retrieval_v1.json --output report.json
"""

import argparse
import json
import os
import sys
from typing import Any

# 将 scripts 目录加入 sys.path 以便 import 兄弟模块
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

# 尝试导入 jsonschema
try:
    import jsonschema
    HAS_JSONSCHEMA = True
except ImportError:
    HAS_JSONSCHEMA = False


def load_json(path: str) -> Any:
    """加载 JSON 文件"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# 指标 1: 结构合法率
# ---------------------------------------------------------------------------

def compute_structure_validity(data: list, schema: dict, verbose: bool = False) -> dict:
    """
    结构合法率（完全自动）：调用校验逻辑统计 pass/total。
    """
    total = len(data)
    if total == 0:
        return {
            "score": 0.0,
            "is_proxy": False,
            "pass_count": 0,
            "total_count": 0,
            "details": {},
        }

    # Schema 校验
    schema_errors = []
    if HAS_JSONSCHEMA:
        for item in data:
            item_id = item.get("id", "unknown")
            try:
                jsonschema.validate(instance=item, schema=schema)
            except jsonschema.ValidationError as e:
                schema_errors.append({
                    "id": item_id,
                    "rule": "json_schema",
                    "message": str(e.message),
                })

    # 业务规则校验（核心规则子集）
    business_errors = _validate_business_rules_subset(data, schema)

    all_errors = schema_errors + business_errors
    error_ids = set()
    for err in all_errors:
        if "id" in err:
            error_ids.add(err["id"])

    pass_count = total - len(error_ids)
    score = pass_count / total if total > 0 else 0.0

    # 按规则分组
    rule_stats = {}
    for err in all_errors:
        rule = err.get("rule", "unknown")
        rule_stats[rule] = rule_stats.get(rule, 0) + 1

    result = {
        "score": round(score, 4),
        "is_proxy": False,
        "pass_count": pass_count,
        "total_count": total,
        "details": {
            "schema_errors": len(schema_errors),
            "business_errors": len(business_errors),
            "rule_breakdown": rule_stats,
        },
    }

    if verbose:
        result["fail_list"] = all_errors

    return result


def _validate_business_rules_subset(data: list, schema: dict) -> list:
    """
    业务规则校验子集，用于结构合法率计算。
    包含: id 唯一性、question 非空、book 合法、page 范围、mode 规则、
    not_in_textbook 空 sources、evidence source_index 有效。
    """
    errors = []

    # 从 schema 提取合法 book 名
    valid_books = set()
    try:
        book_enum = (
            schema["properties"]["retrieval_truth"]["properties"]["sources"]
            ["items"]["properties"]["book"]["enum"]
        )
        valid_books = set(book_enum)
    except (KeyError, TypeError):
        valid_books = {
            "必修第一册", "必修第二册", "选择性必修第一册",
            "选择性必修第二册", "选择性必修第三册"
        }

    # id 唯一性
    seen_ids = set()
    for item in data:
        item_id = item.get("id", "")
        if item_id in seen_ids:
            errors.append({
                "id": item_id,
                "rule": "unique_id",
                "message": f"id 重复: {item_id}"
            })
        seen_ids.add(item_id)

    for item in data:
        item_id = item.get("id", "unknown")
        question = item.get("question", "")
        retrieval_truth = item.get("retrieval_truth", {})
        sources = retrieval_truth.get("sources", [])
        mode = retrieval_truth.get("mode", "")
        evidence_list = item.get("evidence", [])
        not_in_textbook = item.get("not_in_textbook", False)

        # question 非空
        if not question or not question.strip():
            errors.append({
                "id": item_id,
                "rule": "question_nonempty",
                "message": "question 为空"
            })

        # book 合法
        for src in sources:
            book = src.get("book", "")
            if book and book not in valid_books:
                errors.append({
                    "id": item_id,
                    "rule": "valid_book",
                    "message": f"book '{book}' 不在法定名列表中"
                })

        # page_start <= page_end
        for i, src in enumerate(sources):
            ps = src.get("page_start")
            pe = src.get("page_end")
            if ps is not None and pe is not None and ps > pe:
                errors.append({
                    "id": item_id,
                    "rule": "page_range",
                    "message": f"source[{i}] page_start({ps}) > page_end({pe})"
                })

        # mode=ALL 时 >= 2 个 required=true
        if mode == "ALL":
            required_count = sum(1 for s in sources if s.get("required") is True)
            if required_count < 2:
                errors.append({
                    "id": item_id,
                    "rule": "all_mode_min_sources",
                    "message": f"mode=ALL 但只有 {required_count} 个 required=true 来源"
                })

        # not_in_textbook=true 时 sources 为空
        if not_in_textbook and sources:
            errors.append({
                "id": item_id,
                "rule": "not_in_textbook_empty_sources",
                "message": f"not_in_textbook=true 但 sources 非空（{len(sources)} 个）"
            })

        # evidence.source_index 有效
        for ev_idx, ev in enumerate(evidence_list):
            src_idx = ev.get("source_index")
            if src_idx is not None and sources:
                if src_idx < 0 or src_idx >= len(sources):
                    errors.append({
                        "id": item_id,
                        "rule": "evidence_source_index_valid",
                        "message": f"evidence[{ev_idx}].source_index={src_idx} 越界"
                    })

        # evidence.page 在 source 范围内
        for ev_idx, ev in enumerate(evidence_list):
            src_idx = ev.get("source_index")
            ev_page = ev.get("page")
            if (
                src_idx is not None
                and ev_page is not None
                and sources
                and 0 <= src_idx < len(sources)
            ):
                src = sources[src_idx]
                ps = src.get("page_start")
                pe = src.get("page_end")
                if ps is not None and pe is not None:
                    if not (ps <= ev_page <= pe):
                        errors.append({
                            "id": item_id,
                            "rule": "evidence_page_in_range",
                            "message": f"evidence[{ev_idx}].page={ev_page} 不在范围 [{ps}, {pe}]"
                        })

    return errors


# ---------------------------------------------------------------------------
# 指标 2: 证据覆盖度 proxy（原文可证率代理）
# ---------------------------------------------------------------------------

def compute_evidence_coverage(data: list, verbose: bool = False) -> dict:
    """
    证据覆盖度 proxy：统计每个 required source 是否有 evidence 覆盖，
    以及 evidence 数量/置信度/source_type 分布。
    只统计有效条目（not_in_textbook=false）。
    """
    valid_items = [d for d in data if not d.get("not_in_textbook")]

    if not valid_items:
        return {
            "score": 0.0,
            "is_proxy": True,
            "sources_with_evidence": 0,
            "total_sources": 0,
            "distribution": {},
            "fail_list": [],
        }

    total_sources = 0
    sources_with_evidence = 0
    confidence_dist = {}
    source_type_dist = {}
    evidence_count_dist = {"1": 0, "2": 0, "3+": 0, "0": 0}
    fail_list = []

    for item in valid_items:
        item_id = item.get("id", "unknown")
        sources = item.get("retrieval_truth", {}).get("sources", [])
        evidence_list = item.get("evidence", [])

        # 构建 source_index -> evidence 列表映射
        evidence_by_source = {}
        for ev in evidence_list:
            src_idx = ev.get("source_index")
            if src_idx is not None:
                evidence_by_source.setdefault(src_idx, []).append(ev)
            # 统计分布
            conf = ev.get("confidence", "unknown")
            confidence_dist[conf] = confidence_dist.get(conf, 0) + 1
            src_type = ev.get("source", "unknown")
            source_type_dist[src_type] = source_type_dist.get(src_type, 0) + 1

        for src_idx, src in enumerate(sources):
            total_sources += 1
            ev_list = evidence_by_source.get(src_idx, [])
            if ev_list:
                sources_with_evidence += 1
                ev_count = len(ev_list)
                if ev_count == 1:
                    evidence_count_dist["1"] += 1
                elif ev_count == 2:
                    evidence_count_dist["2"] += 1
                elif ev_count >= 3:
                    evidence_count_dist["3+"] += 1
            else:
                evidence_count_dist["0"] += 1
                if verbose:
                    fail_list.append({
                        "id": item_id,
                        "source_index": src_idx,
                        "book": src.get("book", ""),
                        "page_range": f"{src.get('page_start', '')}-{src.get('page_end', '')}",
                        "reason": "source 无 evidence 覆盖"
                    })

    score = sources_with_evidence / total_sources if total_sources > 0 else 0.0

    result = {
        "score": round(score, 4),
        "is_proxy": True,
        "sources_with_evidence": sources_with_evidence,
        "total_sources": total_sources,
        "distribution": {
            "confidence": confidence_dist,
            "source_type": source_type_dist,
            "evidence_count_per_source": evidence_count_dist,
        },
    }

    if verbose or fail_list:
        result["fail_list"] = fail_list

    return result


# ---------------------------------------------------------------------------
# 指标 3: 真值完整度 proxy（题目-真值一致率代理）
# ---------------------------------------------------------------------------

def compute_truth_completeness(data: list, verbose: bool = False) -> dict:
    """
    真值完整度 proxy：检查 must_include_facts 与 sources 的 evidence 覆盖比例、
    evidence 总数/sources 总数比。
    只统计有效条目（not_in_textbook=false）。
    """
    valid_items = [d for d in data if not d.get("not_in_textbook")]

    if not valid_items:
        return {
            "score": 0.0,
            "is_proxy": True,
            "must_include_facts_nonempty_rate": 0.0,
            "evidence_source_ratio": 0.0,
            "fail_list": [],
        }

    total = len(valid_items)
    facts_nonempty_count = 0
    total_evidence = 0
    total_sources = 0
    fail_list = []

    for item in valid_items:
        item_id = item.get("id", "unknown")
        sources = item.get("retrieval_truth", {}).get("sources", [])
        evidence_list = item.get("evidence", [])
        must_include_facts = item.get("must_include_facts", [])

        src_count = len(sources)
        ev_count = len(evidence_list)
        total_sources += src_count
        total_evidence += ev_count

        # must_include_facts 非空
        if must_include_facts and len(must_include_facts) > 0:
            facts_nonempty_count += 1
        else:
            if verbose:
                fail_list.append({
                    "id": item_id,
                    "reason": "must_include_facts 为空",
                    "must_include_facts": must_include_facts,
                })

    facts_nonempty_rate = facts_nonempty_count / total if total > 0 else 0.0
    # evidence/source 比值，clamp 到 [0, 1]
    ev_src_ratio = min(total_evidence / total_sources, 1.0) if total_sources > 0 else 0.0

    # 综合评分: 两个子指标加权平均
    score = 0.5 * facts_nonempty_rate + 0.5 * ev_src_ratio

    result = {
        "score": round(score, 4),
        "is_proxy": True,
        "must_include_facts_nonempty_rate": round(facts_nonempty_rate, 4),
        "evidence_source_ratio": round(ev_src_ratio, 4),
        "total_evidence": total_evidence,
        "total_sources": total_sources,
        "facts_nonempty_count": facts_nonempty_count,
        "valid_records": total,
    }

    if verbose or fail_list:
        result["fail_list"] = fail_list

    return result


# ---------------------------------------------------------------------------
# 指标 4: ANY/ALL 标注正确率
# ---------------------------------------------------------------------------

def compute_any_all_correctness(data: list, verbose: bool = False) -> dict:
    """
    ANY/ALL 标注正确率：按标注指南判定——
    1. 单来源（sources.length=1）必须 ANY
    2. ALL 模式必须 >=2 个 required=true
    3. 不按 category 强判 mode
    4. 多来源 + ANY + 全 required 是合法的

    只统计有效条目（not_in_textbook=false）。
    """
    valid_items = [d for d in data if not d.get("not_in_textbook")]

    if not valid_items:
        return {
            "score": 0.0,
            "is_proxy": False,
            "violation_count": 0,
            "violations": [],
            "pass_count": 0,
            "total_count": 0,
        }

    total = len(valid_items)
    violations = []

    for item in valid_items:
        item_id = item.get("id", "unknown")
        mode = item.get("retrieval_truth", {}).get("mode", "")
        sources = item.get("retrieval_truth", {}).get("sources", [])
        src_count = len(sources)
        required_count = sum(1 for s in sources if s.get("required") is True)

        # 规则1: 单来源必须 ANY
        if src_count == 1 and mode != "ANY":
            violations.append({
                "id": item_id,
                "rule": "single_source_must_be_any",
                "message": f"单来源（sources.length=1）但 mode={mode}，必须是 ANY",
                "sources_count": src_count,
                "mode": mode,
            })

        # 规则2: ALL 模式必须 >=2 个 required=true
        if mode == "ALL" and required_count < 2:
            violations.append({
                "id": item_id,
                "rule": "all_mode_min_required",
                "message": f"mode=ALL 但只有 {required_count} 个 required=true 来源（需要 >= 2）",
                "required_count": required_count,
            })

    violation_count = len(violations)
    pass_count = total - len(set(v.get("id") for v in violations))
    score = pass_count / total if total > 0 else 0.0

    result = {
        "score": round(score, 4),
        "is_proxy": False,
        "violation_count": violation_count,
        "pass_count": pass_count,
        "total_count": total,
    }

    if verbose or violations:
        result["violations"] = violations

    return result


# ---------------------------------------------------------------------------
# 指标 5: 教材外标注正确率
# ---------------------------------------------------------------------------

def compute_not_in_textbook_correctness(data: list, verbose: bool = False) -> dict:
    """
    教材外标注正确率：
    1. not_in_textbook=true 时 sources 必须为空（hard fail）
    2. expected_intent=out_of_scope/chitchat 但 not_in_textbook=false 且有 sources 时
       报 warning/manual_review（如 q089 复利题挂了等比数列来源）
    """
    total = len(data)
    if total == 0:
        return {
            "score": 0.0,
            "is_proxy": False,
            "hard_fail_count": 0,
            "warning_count": 0,
            "hard_fails": [],
            "warnings": [],
        }

    hard_fails = []
    warnings = []

    for item in data:
        item_id = item.get("id", "unknown")
        not_in_textbook = item.get("not_in_textbook", False)
        sources = item.get("retrieval_truth", {}).get("sources", [])
        expected_intent = item.get("expected_intent", "")

        # 规则1: hard fail
        if not_in_textbook and sources:
            hard_fails.append({
                "id": item_id,
                "reason": f"not_in_textbook=true 但 sources 非空（{len(sources)} 个来源）",
                "sources_count": len(sources),
            })

        # 规则2: warning/manual_review
        if (
            expected_intent in ("out_of_scope", "chitchat")
            and not not_in_textbook
            and sources
        ):
            warnings.append({
                "id": item_id,
                "reason": (
                    f"expected_intent={expected_intent}，not_in_textbook=false，"
                    f"但有 {len(sources)} 个 sources，需人工复核"
                ),
                "expected_intent": expected_intent,
                "sources_count": len(sources),
            })

    # hard fail 时 score=0，否则 score=1
    hard_fail_ids = set(f["id"] for f in hard_fails)
    not_in_textbook_items = [d for d in data if d.get("not_in_textbook")]
    nit_total = len(not_in_textbook_items)
    nit_pass = nit_total - len(hard_fail_ids)
    score = nit_pass / nit_total if nit_total > 0 else 1.0

    result = {
        "score": round(score, 4),
        "is_proxy": False,
        "hard_fail_count": len(hard_fails),
        "warning_count": len(warnings),
        "not_in_textbook_total": nit_total,
    }

    if verbose or hard_fails:
        result["hard_fails"] = hard_fails
    if verbose or warnings:
        result["warnings"] = warnings

    return result


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------

def run_quality_eval(dataset_path: str, verbose: bool = False) -> dict:
    """执行完整 L1 质量评估，返回报告"""
    data = load_json(dataset_path)

    # 尝试加载 schema
    dataset_dir = os.path.dirname(os.path.abspath(dataset_path))
    schema_path = os.path.join(dataset_dir, "schema_retrieval.json")
    schema = {}
    if os.path.exists(schema_path):
        schema = load_json(schema_path)

    total = len(data)
    valid_items = [d for d in data if not d.get("not_in_textbook")]
    nit_items = [d for d in data if d.get("not_in_textbook")]

    report = {
        "dataset": dataset_path,
        "total_records": total,
        "valid_records": len(valid_items),
        "not_in_textbook_records": len(nit_items),
        "metrics": {
            "structure_validity": compute_structure_validity(data, schema, verbose),
            "evidence_coverage": compute_evidence_coverage(data, verbose),
            "truth_completeness": compute_truth_completeness(data, verbose),
            "any_all_correctness": compute_any_all_correctness(data, verbose),
            "not_in_textbook_correctness": compute_not_in_textbook_correctness(data, verbose),
        },
    }

    return report


def main():
    parser = argparse.ArgumentParser(
        description="L1 数据集质量度量脚本"
    )
    parser.add_argument(
        "--dataset", required=True,
        help="数据集 JSON 文件路径（如 evals/golden_dataset_retrieval_v1.json）"
    )
    parser.add_argument(
        "--output",
        help="报告输出路径（可选，默认输出到 stdout）"
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="输出逐条详情"
    )
    args = parser.parse_args()

    report = run_quality_eval(args.dataset, verbose=args.verbose)

    report_json = json.dumps(report, ensure_ascii=False, indent=2)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(report_json)
        print(f"报告已写入: {args.output}")

    # 打印摘要
    print(f"\n{'='*60}")
    print(f"L1 数据集质量度量报告")
    print(f"{'='*60}")
    print(f"数据集: {args.dataset}")
    print(f"总记录数: {report['total_records']}")
    print(f"有效记录数: {report['valid_records']}")
    print(f"教材外记录数: {report['not_in_textbook_records']}")
    print()

    metrics = report["metrics"]
    for name, metric in metrics.items():
        proxy_tag = " [proxy]" if metric.get("is_proxy") else ""
        print(f"  {name}: {metric['score']:.4f}{proxy_tag}")

    # 检查 is_proxy 字段
    print()
    print("指标 is_proxy 标记:")
    for name, metric in metrics.items():
        print(f"  {name}: is_proxy={metric.get('is_proxy', 'N/A')}")


if __name__ == "__main__":
    main()
