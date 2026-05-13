#!/usr/bin/env python3
"""
检索真值校验脚本 validate_retrieval_truth.py

严格引用 S02 的 schema_retrieval.json 进行 JSON Schema 校验，
并叠加业务规则校验。

用法:
    python3 scripts/validate_retrieval_truth.py \
        --data evals/golden_dataset_retrieval_pilot.json \
        --schema evals/schema_retrieval.json

退出码:
    0 - 全部通过
    1 - 存在校验错误
"""

import argparse
import json
import sys
from typing import Any

# 尝试导入 jsonschema，若无则仅做业务规则校验
try:
    import jsonschema
    HAS_JSONSCHEMA = True
except ImportError:
    HAS_JSONSCHEMA = False


def load_json(path: str) -> Any:
    """加载 JSON 文件"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_schema(data: list, schema: dict) -> list:
    """使用 JSON Schema 校验每条记录，返回错误列表"""
    errors = []
    if not HAS_JSONSCHEMA:
        errors.append({
            "rule": "jsonschema_import",
            "message": "jsonschema 库未安装，跳过 JSON Schema 校验。请运行: pip install jsonschema"
        })
        return errors

    for item in data:
        item_id = item.get("id", "unknown")
        try:
            jsonschema.validate(instance=item, schema=schema)
        except jsonschema.ValidationError as e:
            errors.append({
                "id": item_id,
                "rule": "json_schema",
                "message": str(e.message),
                "path": ".".join(str(p) for p in e.absolute_path) if e.absolute_path else ""
            })
    return errors


def validate_business_rules(data: list, schema: dict) -> list:
    """
    业务规则校验，叠加在 JSON Schema 之上的额外约束。
    规则来源于 acceptanceCriteria 和 labeling_guide_retrieval.md。
    """
    errors = []

    # 从 schema 中提取 5 本教材法定名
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

    # 规则1：id 唯一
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

        # 规则2：question 非空
        if not question or not question.strip():
            errors.append({
                "id": item_id,
                "rule": "question_nonempty",
                "message": "question 为空"
            })

        # 规则3：book 合法（5 本法定名）
        for src in sources:
            book = src.get("book", "")
            if book and book not in valid_books:
                errors.append({
                    "id": item_id,
                    "rule": "valid_book",
                    "message": f"book '{book}' 不在法定名列表中: {valid_books}"
                })

        # 规则4：page_start <= page_end
        for i, src in enumerate(sources):
            ps = src.get("page_start")
            pe = src.get("page_end")
            if ps is not None and pe is not None and ps > pe:
                errors.append({
                    "id": item_id,
                    "rule": "page_range",
                    "message": f"source[{i}] page_start({ps}) > page_end({pe})"
                })

        # 规则5：mode=ALL 时 >= 2 个 required=true 的来源
        if mode == "ALL":
            required_count = sum(1 for s in sources if s.get("required") is True)
            if required_count < 2:
                errors.append({
                    "id": item_id,
                    "rule": "all_mode_min_sources",
                    "message": f"mode=ALL 但只有 {required_count} 个 required=true 来源（需要 >= 2）"
                })

        # 规则6：not_in_textbook=true 时 sources 为空
        if not_in_textbook and sources:
            errors.append({
                "id": item_id,
                "rule": "not_in_textbook_empty_sources",
                "message": f"not_in_textbook=true 但 sources 非空（{len(sources)} 个来源）"
            })

        # 规则7：evidence.source_index 有效（不超过 sources 数组范围）
        for ev_idx, ev in enumerate(evidence_list):
            src_idx = ev.get("source_index")
            if src_idx is not None and sources:
                if src_idx < 0 or src_idx >= len(sources):
                    errors.append({
                        "id": item_id,
                        "rule": "evidence_source_index_valid",
                        "message": f"evidence[{ev_idx}].source_index={src_idx} 越界（sources 长度={len(sources)}）"
                    })

        # 规则8：evidence.page 落在对应 source 的 page_start~page_end 范围内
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
                            "message": (
                                f"evidence[{ev_idx}].page={ev_page} "
                                f"不在 source[{src_idx}] 范围 [{ps}, {pe}] 内"
                            )
                        })

    return errors


def run_validation(data_path: str, schema_path: str) -> dict:
    """执行完整校验，返回校验报告"""
    data = load_json(data_path)
    schema = load_json(schema_path)

    # Phase 1: JSON Schema 校验
    schema_errors = validate_schema(data, schema)

    # Phase 2: 业务规则校验
    business_errors = validate_business_rules(data, schema)

    all_errors = schema_errors + business_errors
    passed = len(all_errors) == 0
    total = len(data)

    # 按规则分组统计
    rule_stats = {}
    for err in all_errors:
        rule = err.get("rule", "unknown")
        rule_stats[rule] = rule_stats.get(rule, 0) + 1

    report = {
        "data_file": str(data_path),
        "schema_file": str(schema_path),
        "total_records": total,
        "total_errors": len(all_errors),
        "passed": passed,
        "pass_rate": "100%" if passed else f"{((total - len(all_errors)) / total * 100):.1f}%",
        "rule_breakdown": rule_stats,
        "errors": all_errors
    }

    return report


def main():
    parser = argparse.ArgumentParser(
        description="检索真值校验脚本（引用 schema_retrieval.json）"
    )
    parser.add_argument(
        "--data", required=True,
        help="待校验的 JSON 数据文件路径（如 evals/golden_dataset_retrieval_pilot.json）"
    )
    parser.add_argument(
        "--schema", required=True,
        help="JSON Schema 文件路径（如 evals/schema_retrieval.json）"
    )
    parser.add_argument(
        "--output",
        help="校验报告输出路径（可选，默认输出到 stdout）"
    )
    args = parser.parse_args()

    report = run_validation(args.data, args.schema)

    # 输出报告
    report_json = json.dumps(report, ensure_ascii=False, indent=2)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(report_json)
        print(f"校验报告已写入: {args.output}")

    # 打印摘要
    print(f"\n{'='*60}")
    print(f"校验摘要")
    print(f"{'='*60}")
    print(f"数据文件: {args.data}")
    print(f"Schema:  {args.schema}")
    print(f"总记录数: {report['total_records']}")
    print(f"错误数:   {report['total_errors']}")
    print(f"通过率:   {report['pass_rate']}")
    print(f"Go/No-Go: {'GO' if report['passed'] else 'NO-GO'}")

    if report["rule_breakdown"]:
        print(f"\n错误分布:")
        for rule, count in report["rule_breakdown"].items():
            print(f"  {rule}: {count}")

    if report["errors"]:
        print(f"\n错误详情（前 20 条）:")
        for err in report["errors"][:20]:
            print(f"  [{err.get('rule','?')}] {err.get('id','?')}: {err.get('message','')}")

    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
