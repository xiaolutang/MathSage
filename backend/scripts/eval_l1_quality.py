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

# 复用已有校验模块
from validate_retrieval_truth import load_json, validate_schema, validate_business_rules


# ---------------------------------------------------------------------------
# 指标 1: 结构合法率
# ---------------------------------------------------------------------------

def compute_structure_validity(data: list, schema: dict, verbose: bool = False) -> dict:
    """
    结构合法率（完全自动）：复用 validate_retrieval_truth 的校验逻辑。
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

    # 复用已有校验函数
    schema_errors = validate_schema(data, schema) if schema else []
    business_errors = validate_business_rules(data, schema) if schema else []

    all_errors = schema_errors + business_errors
    # 一条记录可能产生多个错误，只计为一个 failed record
    failed_ids = set(err["id"] for err in all_errors if "id" in err)
    pass_count = total - len(failed_ids)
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
            "evidence_binary_coverage": 0.0,
            "fail_list": [],
        }

    total = len(valid_items)
    facts_nonempty_count = 0
    fail_list = []

    for item in valid_items:
        item_id = item.get("id", "unknown")
        must_include_facts = item.get("must_include_facts", [])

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
    # binary 覆盖率：有 evidence 的 source 占比（每个 source 至少 1 条 evidence 即算覆盖）
    sources_with_evidence = sum(
        1 for item in valid_items
        for i, src in enumerate(item.get("retrieval_truth", {}).get("sources", []))
        if any(ev.get("source_index") == i for ev in item.get("evidence", []))
    )
    total_sources = sum(
        len(item.get("retrieval_truth", {}).get("sources", []))
        for item in valid_items
    )
    binary_coverage = sources_with_evidence / total_sources if total_sources > 0 else 0.0

    # 综合评分: 两个子指标加权平均
    score = 0.5 * facts_nonempty_rate + 0.5 * binary_coverage

    result = {
        "score": round(score, 4),
        "is_proxy": True,
        "must_include_facts_nonempty_rate": round(facts_nonempty_rate, 4),
        "evidence_binary_coverage": round(binary_coverage, 4),
        "sources_with_evidence": sources_with_evidence,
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
