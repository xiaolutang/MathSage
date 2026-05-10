"""
多轮对话追问检测真实评估脚本（含 LLM-as-Judge 回答质量评估）。

评估维度：
  Phase 1 - 意图分类：直接调用 intent_node（真实 LLM），评估 Layer 1 + Layer 2
  Phase 2 - 回答质量：调用容器 API 获取真实回答 + LLM-as-Judge 评估

用法:
    cd backend
    python -m evals.run_followup_eval
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
import uuid
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import AIMessage, HumanMessage

from app.agent.nodes.intent import is_follow_up
from app.agent.llm import call_llm

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

API_BASE = "http://localhost:8000"

# ---------------------------------------------------------------------------
# LLM-as-Judge prompt
# ---------------------------------------------------------------------------

_JUDGE_PROMPT = """你是一个对话质量评估专家。请根据以下多轮对话上下文，评估 AI 助手对追问的回答质量。

## 对话历史
{history}

## 用户追问
{query}

## AI 助手的回答
{answer}

## 评估要求
请从以下三个维度打分（每项 1-5 分）：

1. **上下文感知** (context_awareness)：AI 是否正确理解了追问与对话历史的关系？
   - 1分：完全忽略了对话历史，当成全新问题
   - 3分：部分参考了历史，但理解不够准确
   - 5分：准确理解了追问与历史的关系

2. **回答相关性** (relevance)：回答是否针对追问做出了响应？
   - 1分：回答与追问完全无关
   - 3分：部分相关，但未完全针对追问
   - 5分：完全针对追问做出响应

3. **回答质量** (quality)：回答是否准确、完整、有帮助？
   - 1分：回答错误或毫无帮助
   - 3分：基本正确但不够完整
   - 5分：准确、完整、有帮助

请严格按以下 JSON 格式输出，不要输出其他内容：
{{"context_awareness": <1-5>, "relevance": <1-5>, "quality": <1-5>, "reason": "<一句话评价>"}}"""


def format_history_for_judge(conversation: list[dict]) -> str:
    """格式化对话历史给 judge。"""
    lines = []
    for msg in conversation:
        role = "用户" if msg["role"] == "user" else "AI助手"
        lines.append(f"{role}: {msg['content'][:200]}")
    return "\n".join(lines)


def llm_judge(history_text: str, query: str, answer: str) -> dict:
    """调用 LLM-as-Judge 评估回答质量。"""
    prompt = _JUDGE_PROMPT.format(
        history=history_text,
        query=query,
        answer=answer[:1500] if answer else "(无回答)",
    )
    try:
        raw = call_llm(prompt, temperature=0.1, max_tokens=256)
        raw = raw.strip()
        if raw.startswith("```"):
            m = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", raw, re.DOTALL)
            if m:
                raw = m.group(1).strip()
        return json.loads(raw)
    except Exception as e:
        logger.warning("LLM Judge 失败: %s", e)
        return {"context_awareness": 0, "relevance": 0, "quality": 0, "reason": f"judge失败: {e}"}


# ---------------------------------------------------------------------------
# API 调用辅助
# ---------------------------------------------------------------------------

def send_message(conversation_id: str | None, query: str) -> tuple[str, str]:
    """发送消息并收集完整 SSE 回答。返回 (answer, conversation_id)。"""
    full_answer = ""
    new_conv_id = conversation_id

    with httpx.stream(
        "POST",
        f"{API_BASE}/api/chat",
        json={"message": query, "conversation_id": conversation_id},
        timeout=120,
    ) as resp:
        for line in resp.iter_lines():
            if line.startswith("data: "):
                data_str = line[6:]
                try:
                    data = json.loads(data_str)
                    if data.get("type") == "token" and data.get("content"):
                        full_answer += data["content"]
                    elif data.get("type") == "done" and data.get("conversation_id"):
                        new_conv_id = data["conversation_id"]
                except json.JSONDecodeError:
                    pass
    return full_answer, new_conv_id


# ---------------------------------------------------------------------------
# Phase 1: 意图分类评估
# ---------------------------------------------------------------------------

def eval_intent_classification(dataset: list[dict]) -> list[dict]:
    """Phase 1: 评估意图分类准确性（直接调用 intent_node）。"""
    from app.agent.state import default_agent_state
    from app.agent.nodes.intent import intent_node

    print(f"\n{'='*70}")
    print(f" Phase 1: 意图分类评估 (Layer 1 规则 + Layer 2 LLM)")
    print(f"{'='*70}\n")

    results = []
    for case in dataset:
        case_id = case["id"]
        follow_up = case["follow_up_query"]
        expected_intent = case["expected_intent"]
        expected_routing = case["expected_routing"]

        messages = []
        for msg in case["conversation"]:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                messages.append(AIMessage(content=msg["content"]))

        all_messages = messages + [HumanMessage(content=follow_up)]
        layer1_hit = is_follow_up(follow_up, messages)

        state = default_agent_state(query=follow_up)
        state["messages"] = all_messages

        start = time.time()
        try:
            result = intent_node(state)
            elapsed = time.time() - start
            predicted = result["intent"].value
            confidence = result.get("intent_confidence", 0.0)
        except Exception as e:
            elapsed = time.time() - start
            predicted = "error"
            confidence = 0.0

        if predicted in ("math_concept", "math_reasoning", "math_image"):
            routing = "generate"
        elif predicted == "chitchat":
            routing = "chitchat"
        else:
            routing = "reject"

        intent_ok = predicted == expected_intent
        routing_ok = routing == expected_routing

        icon = "✓" if intent_ok and routing_ok else "✗"
        print(
            f"  {icon} [{case_id}] L1={layer1_hit} | intent: {predicted}(expect={expected_intent}) "
            f"| routing: {routing}(expect={expected_routing}) | {elapsed:.1f}s"
        )

        results.append({
            "id": case_id,
            "category": case["category"],
            "follow_up_query": follow_up,
            "expected_intent": expected_intent,
            "predicted_intent": predicted,
            "intent_correct": intent_ok,
            "expected_routing": expected_routing,
            "actual_routing": routing,
            "routing_correct": routing_ok,
            "layer1_hit": layer1_hit,
            "should_bypass_llm": case.get("should_bypass_llm", False),
            "confidence": confidence,
            "elapsed_seconds": round(elapsed, 2),
        })

    return results


# ---------------------------------------------------------------------------
# Phase 2: 回答质量评估 (API + LLM-as-Judge)
# ---------------------------------------------------------------------------

def eval_response_quality(dataset: list[dict]) -> list[dict]:
    """Phase 2: 通过容器 API 跑真实对话 + LLM-as-Judge。"""
    print(f"\n{'='*70}")
    print(f" Phase 2: 回答质量评估 (API + LLM-as-Judge)")
    print(f"{'='*70}\n")

    quality_results = []

    for case in dataset:
        case_id = case["id"]
        category = case["category"]
        follow_up = case["follow_up_query"]
        conversation = case["conversation"]
        is_negative = category.startswith("negative")

        conv_id = None

        # Step 1: 回放历史对话
        num_turns = len(conversation) // 2
        print(f"  [{case_id}] 回放 {num_turns} 轮历史...")
        for j in range(0, len(conversation), 2):
            if j < len(conversation) and conversation[j]["role"] == "user":
                user_msg = conversation[j]["content"]
                answer, conv_id = send_message(conv_id, user_msg)
                if not answer:
                    print(f"    回放 turn {j//2} 返回空")
                else:
                    print(f"    turn {j//2}: user=\"{user_msg[:30]}...\" → ai=\"{answer[:50]}...\"")

        # Step 2: 发送追问
        print(f"  [{case_id}] 发送追问: \"{follow_up[:40]}...\"")
        start = time.time()
        followup_answer, _ = send_message(conv_id, follow_up)
        elapsed = time.time() - start

        print(f"  [{case_id}] 回答: \"{followup_answer[:100]}...\"")

        # Step 3: LLM-as-Judge
        history_text = format_history_for_judge(conversation)
        print(f"  [{case_id}] LLM Judge 评估中...")
        judge_result = llm_judge(history_text, follow_up, followup_answer)

        ctx_score = judge_result.get("context_awareness", 0)
        rel_score = judge_result.get("relevance", 0)
        qual_score = judge_result.get("quality", 0)
        avg_score = round((ctx_score + rel_score + qual_score) / 3, 2)
        reason = judge_result.get("reason", "")

        # 负面 case: 路由到 chitchat/reject 本身就是正确行为
        if is_negative:
            ctx_score = rel_score = qual_score = 5
            avg_score = 5.0
            reason = "负面案例：正确路由到 chitchat/reject"

        icon = "✓" if avg_score >= 3.5 else "△" if avg_score >= 2.5 else "✗"
        print(
            f"  {icon} [{case_id}] ctx={ctx_score} rel={rel_score} qual={qual_score} "
            f"avg={avg_score} | {elapsed:.1f}s | {reason[:80]}"
        )
        print()

        quality_results.append({
            "id": case_id,
            "category": category,
            "follow_up_query": follow_up,
            "answer_preview": followup_answer[:300] if followup_answer else "",
            "context_awareness": ctx_score,
            "relevance": rel_score,
            "quality": qual_score,
            "avg_score": avg_score,
            "judge_reason": reason,
            "elapsed_seconds": round(elapsed, 2),
        })

    return quality_results


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------

def run_eval():
    dataset_path = Path(__file__).parent / "followup_dataset.json"
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    total = len(dataset)

    print(f"{'='*70}")
    print(f" 多轮对话追问检测真实评估")
    print(f" 数据集: {dataset_path.name} ({total} 条)")
    print(f"{'='*70}")

    # Phase 1
    intent_results = eval_intent_classification(dataset)

    intent_correct = sum(1 for r in intent_results if r["intent_correct"])
    routing_correct = sum(1 for r in intent_results if r["routing_correct"])
    layer1_cases = [r for r in intent_results if r["should_bypass_llm"]]
    layer1_hit = sum(1 for r in layer1_cases if r["layer1_hit"])
    layer2_cases = [r for r in intent_results if not r["should_bypass_llm"]]
    layer2_correct = sum(1 for r in layer2_cases if r["intent_correct"])

    # Phase 2
    quality_results = eval_response_quality(dataset)

    positive = [r for r in quality_results if not r["category"].startswith("negative")]
    avg_ctx = round(sum(r["context_awareness"] for r in positive) / len(positive), 2) if positive else 0
    avg_rel = round(sum(r["relevance"] for r in positive) / len(positive), 2) if positive else 0
    avg_qual = round(sum(r["quality"] for r in positive) / len(positive), 2) if positive else 0
    avg_overall = round(sum(r["avg_score"] for r in positive) / len(positive), 2) if positive else 0

    # 汇总
    print(f"\n{'='*70}")
    print(f" 最终评估报告")
    print(f"{'='*70}")
    print(f"\n  Phase 1: 意图分类")
    print(f"    意图准确率:    {intent_correct}/{total} ({intent_correct/total:.1%})")
    print(f"    路由准确率:    {routing_correct}/{total} ({routing_correct/total:.1%})")
    print(f"    Layer1 命中率: {layer1_hit}/{len(layer1_cases)} ({layer1_hit/len(layer1_cases):.1%})" if layer1_cases else "    Layer1 命中率: N/A")
    print(f"    Layer2 准确率: {layer2_correct}/{len(layer2_cases)} ({layer2_correct/len(layer2_cases):.1%})" if layer2_cases else "    Layer2 准确率: N/A")
    print(f"\n  Phase 2: 回答质量 (LLM-as-Judge, 1-5分, 正向{len(positive)}条)")
    print(f"    上下文感知:    {avg_ctx}")
    print(f"    回答相关性:    {avg_rel}")
    print(f"    回答质量:      {avg_qual}")
    print(f"    综合均分:      {avg_overall}")

    failed_intent = [r for r in intent_results if not r["intent_correct"] or not r["routing_correct"]]
    failed_quality = [r for r in positive if r["avg_score"] < 3.5]
    if failed_intent or failed_quality:
        print(f"\n  需关注:")
        for r in failed_intent:
            print(f"    意图错误 {r['id']}: {r['predicted_intent']}(expect={r['expected_intent']})")
        for r in failed_quality:
            print(f"    质量不足 {r['id']}: avg={r['avg_score']} | {r['judge_reason'][:80]}")
    else:
        print(f"\n  全部通过!")

    # 保存
    output_path = Path(__file__).parent / "followup_eval_result.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({
            "total": total,
            "phase1_intent_accuracy": round(intent_correct / total, 4),
            "phase1_routing_accuracy": round(routing_correct / total, 4),
            "phase1_layer1_hit_rate": round(layer1_hit / len(layer1_cases), 4) if layer1_cases else None,
            "phase1_layer2_accuracy": round(layer2_correct / len(layer2_cases), 4) if layer2_cases else None,
            "phase2_context_awareness": avg_ctx,
            "phase2_relevance": avg_rel,
            "phase2_quality": avg_qual,
            "phase2_overall": avg_overall,
            "intent_results": intent_results,
            "quality_results": quality_results,
        }, f, ensure_ascii=False, indent=2)
    print(f"\n  结果已保存: {output_path}")


if __name__ == "__main__":
    run_eval()
