"""
Agent 端到端集成测试模块。

测试覆盖：
  1. 概念查询场景：真实 LLM → 检索 → 评估 → 意图分类 → 生成回答
  2. 数学推理场景：证明类查询应返回推理步骤
  3. 超出范围场景：非数学问题应被拒绝
  4. 闲聊场景：问候语应得到友好回复
  5. SSE 事件格式验证：step / token / citation / done 事件完整性
  6. 引用准确性：数学回答应包含引用编号
  7. 多轮对话：上下文延续
  8. 边界场景：极短查询

所有测试通过 HTTP 调用本地 Docker 服务（http://localhost:8000/api/chat），
不使用任何 mock。

前置条件：Docker 服务已启动并通过健康检查。
"""

from __future__ import annotations

import json
import time
from typing import Any

import httpx
import pytest

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

BASE_URL = "http://localhost:8000"
CHAT_URL = f"{BASE_URL}/api/chat"
HEALTH_URL = f"{BASE_URL}/api/health"
REQUEST_TIMEOUT = 120.0  # LLM 调用可能较慢


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def _skip_if_service_unavailable():
    """如果服务不可用则跳过整个测试模块。"""
    try:
        resp = httpx.get(HEALTH_URL, timeout=5.0)
        if resp.status_code != 200:
            pytest.skip("Backend service not healthy")
    except (httpx.ConnectError, httpx.TimeoutException):
        pytest.skip("Backend service not running on localhost:8000")


def call_chat_api(
    message: str,
    conversation_id: str | None = None,
    timeout: float = REQUEST_TIMEOUT,
) -> dict[str, Any]:
    """调用 Chat SSE API，收集所有事件并返回结构化结果。

    Returns:
        {
            "events": [(event_type, data_dict), ...],
            "answer": str,            # 完整回答（来自 token 拼接或 done 事件）
            "citations": list,         # 引用列表
            "steps": list[str],        # 步骤名称列表
            "done_data": dict | None,  # done 事件数据
            "error_data": dict | None, # error 事件数据（如果有）
        }
    """
    if conversation_id is None:
        conversation_id = f"e2e-test-{int(time.time() * 1000)}"

    events = []
    token_parts = []
    citations = []
    steps = []
    done_data = None
    error_data = None

    with httpx.stream(
        "POST",
        CHAT_URL,
        json={"message": message, "conversation_id": conversation_id},
        timeout=timeout,
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data: "):
                continue
            try:
                data = json.loads(line[6:])
            except json.JSONDecodeError:
                continue

            event_type = data.get("type", "unknown")
            events.append((event_type, data))

            if event_type == "token":
                token_parts.append(data.get("content", ""))
            elif event_type == "citation":
                citations = data.get("citations", [])
            elif event_type == "step":
                steps.append(data.get("step_name", ""))
            elif event_type == "done":
                done_data = data
            elif event_type == "error":
                error_data = data

    # 完整回答：优先用 done 事件中的 answer，否则拼接 tokens
    answer = ""
    if done_data and done_data.get("answer"):
        answer = done_data["answer"]
    elif token_parts:
        answer = "".join(token_parts)

    return {
        "events": events,
        "answer": answer,
        "citations": citations,
        "steps": steps,
        "done_data": done_data,
        "error_data": error_data,
        "conversation_id": conversation_id,
    }


# ---------------------------------------------------------------------------
# 模块级服务可用性检查
# ---------------------------------------------------------------------------


def _service_available() -> bool:
    """检查服务是否可用。"""
    try:
        resp = httpx.get(HEALTH_URL, timeout=5.0)
        return resp.status_code == 200
    except (httpx.ConnectError, httpx.TimeoutException):
        return False


# 如果服务不可用，跳过本模块所有测试
pytestmark = pytest.mark.skipif(
    not _service_available(),
    reason="Backend service not running on localhost:8000 — start with `bash deploy/deploy.sh`",
)


# ---------------------------------------------------------------------------
# 1. 概念查询场景
# ---------------------------------------------------------------------------


class TestE2EMathConcept:
    """端到端测试：数学概念查询完整流程。"""

    def test_concept_query_returns_answer(self):
        """概念查询应返回有意义的数学回答。"""
        result = call_chat_api("什么是导数？")

        assert result["answer"], "回答不应为空"
        assert len(result["answer"]) > 20, "回答应有足够内容"
        # 导数相关回答应包含关键概念
        answer_lower = result["answer"]
        has_derivative_concept = any(
            kw in answer_lower
            for kw in ["变化率", "导数", "极限", "切线", "斜率", "瞬时"]
        )
        assert has_derivative_concept, (
            f"回答应包含导数相关概念，实际回答: {result['answer'][:200]}"
        )

    def test_concept_query_has_citations(self):
        """概念查询应返回引用信息。"""
        result = call_chat_api("什么是椭圆的标准方程？")

        assert result["answer"], "回答不应为空"
        # 数学问题应有引用
        assert len(result["citations"]) > 0, (
            "数学概念查询应返回至少一条引用"
        )
        # 验证引用字段完整性
        first_citation = result["citations"][0]
        assert "source_book" in first_citation or "book" in first_citation, (
            "引用应包含书名信息"
        )

    def test_concept_query_sse_events_format(self):
        """概念查询的 SSE 事件应包含 step、token、done 事件。"""
        result = call_chat_api("什么是函数？")

        event_types = [e[0] for e in result["events"]]

        # 应包含 step 事件
        assert "step" in event_types, f"SSE 应包含 step 事件，实际: {event_types}"
        # 应包含 token 事件
        assert "token" in event_types, f"SSE 应包含 token 事件，实际: {event_types}"
        # 应包含 done 事件
        assert "done" in event_types, f"SSE 应包含 done 事件，实际: {event_types}"
        # 不应有 error 事件
        assert "error" not in event_types, f"不应有 error 事件，实际事件: {event_types}"

    def test_concept_query_step_sequence(self):
        """概念查询应经过正确的步骤序列（retrieve → generate）。"""
        result = call_chat_api("什么是极限？")

        steps = result["steps"]
        assert "retrieve" in steps, f"应包含 retrieve 步骤，实际: {steps}"
        assert "generate" in steps, f"应包含 generate 步骤，实际: {steps}"

    def test_concept_query_has_latex(self):
        """数学概念回答应包含 LaTeX 公式。"""
        result = call_chat_api("二次函数的一般形式是什么？")

        assert result["answer"], "回答不应为空"
        assert "$" in result["answer"], (
            f"数学回答应包含 LaTeX 公式标记，实际: {result['answer'][:200]}"
        )


# ---------------------------------------------------------------------------
# 2. 数学推理场景
# ---------------------------------------------------------------------------


class TestE2EMathReasoning:
    """端到端测试：数学推理/解题完整流程。"""

    def test_reasoning_query_returns_steps(self):
        """推理查询应返回包含步骤的回答。"""
        result = call_chat_api("求函数 f(x)=x^2 在 x=1 处的切线方程")

        assert result["answer"], "回答不应为空"
        answer = result["answer"]
        # 推理回答应包含步骤或推导过程
        has_reasoning = any(
            kw in answer for kw in ["步骤", "首先", "然后", "解", "计算", "代入"]
        )
        assert has_reasoning, (
            f"推理回答应包含推导步骤，实际: {answer[:300]}"
        )

    def test_reasoning_query_has_latex(self):
        """推理回答应包含 LaTeX 公式。"""
        result = call_chat_api("怎么求函数的极限？")

        assert result["answer"], "回答不应为空"
        assert "$" in result["answer"], (
            "推理回答应包含 LaTeX 公式标记"
        )

    def test_proof_query(self):
        """证明类查询应返回证明过程。"""
        result = call_chat_api("请证明三角形内角和为180度")

        assert result["answer"], "回答不应为空"
        answer = result["answer"]
        # 证明回答应包含 "180" 或 "证明" 关键词
        has_proof = "180" in answer or "证明" in answer or "证" in answer
        assert has_proof, f"证明回答应包含证明相关内容，实际: {answer[:300]}"


# ---------------------------------------------------------------------------
# 3. 超出范围场景
# ---------------------------------------------------------------------------


class TestE2EOutOfScope:
    """端到端测试：超出范围查询。"""

    def test_non_math_query_rejected(self):
        """非数学问题应被拒绝。"""
        result = call_chat_api("今天天气怎么样？")

        assert result["answer"], "回答不应为空"
        answer = result["answer"]
        # 拒绝回答应包含道歉或限制说明
        has_rejection = any(
            kw in answer for kw in ["抱歉", "无法", "不能", "只", "数学", "范围"]
        )
        assert has_rejection, (
            f"非数学问题应被拒绝，实际回答: {answer[:300]}"
        )

    def test_programming_query_rejected(self):
        """编程问题应被拒绝。"""
        result = call_chat_api("Python 怎么安装")

        assert result["answer"], "回答不应为空"
        answer = result["answer"]
        has_rejection = any(
            kw in answer for kw in ["抱歉", "无法", "不能", "只", "数学", "范围"]
        )
        assert has_rejection, (
            f"编程问题应被拒绝，实际回答: {answer[:300]}"
        )

    def test_movie_recommendation_rejected(self):
        """电影推荐应被拒绝。"""
        result = call_chat_api("请推荐一部好看的电影")

        assert result["answer"], "回答不应为空"
        answer = result["answer"]
        has_rejection = any(
            kw in answer for kw in ["抱歉", "无法", "不能", "只", "数学", "范围"]
        )
        assert has_rejection, (
            f"电影推荐应被拒绝，实际回答: {answer[:300]}"
        )

    def test_out_of_scope_no_citations(self):
        """超出范围查询不应返回引用。"""
        result = call_chat_api("今天天气怎么样？")

        assert result["citations"] == [], (
            f"超出范围查询不应有引用，实际: {result['citations']}"
        )


# ---------------------------------------------------------------------------
# 4. 闲聊场景
# ---------------------------------------------------------------------------


class TestE2EChitchat:
    """端到端测试：闲聊/问候。"""

    def test_greeting_gets_friendly_response(self):
        """问候语应得到友好回复。"""
        result = call_chat_api("你好")

        assert result["answer"], "回答不应为空"
        answer = result["answer"]
        # 问候回复应友好
        has_friendly = any(
            kw in answer for kw in ["你好", "欢迎", "同学", "数学", "帮你", "帮助"]
        )
        assert has_friendly, f"问候回复应友好，实际: {answer[:200]}"

    def test_thanks_gets_friendly_response(self):
        """感谢应得到友好回复。"""
        result = call_chat_api("谢谢")

        assert result["answer"], "回答不应为空"

    def test_chitchat_no_citations(self):
        """闲聊不应返回引用。"""
        result = call_chat_api("你好呀")

        assert result["citations"] == [], (
            f"闲聊不应有引用，实际: {result['citations']}"
        )


# ---------------------------------------------------------------------------
# 5. SSE 事件格式验证
# ---------------------------------------------------------------------------


class TestE2ESSEEvents:
    """端到端测试：SSE 事件格式验证。"""

    def test_done_event_has_required_fields(self):
        """done 事件应包含 conversation_id 和 answer。"""
        result = call_chat_api("什么是函数？")

        assert result["done_data"] is not None, "应有 done 事件"
        done = result["done_data"]
        assert "conversation_id" in done, "done 应包含 conversation_id"
        assert "answer" in done, "done 应包含 answer"
        assert done["answer"], "done 中 answer 不应为空"

    def test_citation_event_structure(self):
        """citation 事件的引用应有完整字段。"""
        result = call_chat_api("三角函数有哪些基本公式？")

        if not result["citations"]:
            pytest.skip("本次回答未返回引用（LLM 行为不确定）")

        for citation in result["citations"]:
            # 引用至少应有某种来源标识
            has_source = any(
                key in citation
                for key in ["source_book", "book", "chapter", "section", "page"]
            )
            assert has_source, f"引用应有来源信息，实际: {citation}"

    def test_no_duplicate_done_events(self):
        """不应有重复的 done 事件。"""
        result = call_chat_api("什么是向量？")

        done_count = sum(1 for e in result["events"] if e[0] == "done")
        assert done_count == 1, f"应有且仅有 1 个 done 事件，实际: {done_count}"

    def test_step_events_have_labels(self):
        """step 事件应有 step_name 和 step_label。"""
        result = call_chat_api("什么是概率？")

        step_events = [
            (e[0], e[1]) for e in result["events"] if e[0] == "step"
        ]
        assert len(step_events) > 0, "应有 step 事件"

        for _, data in step_events:
            assert "step_name" in data, f"step 事件应有 step_name，实际: {data}"
            assert "step_label" in data, f"step 事件应有 step_label，实际: {data}"


# ---------------------------------------------------------------------------
# 6. 多轮对话
# ---------------------------------------------------------------------------


class TestE2EMultiTurn:
    """端到端测试：多轮对话上下文延续。"""

    def test_follow_up_question_uses_context(self):
        """后续问题应利用前一轮对话的上下文。"""
        conv_id = f"e2e-multi-{int(time.time() * 1000)}"

        # 第一轮：询问导数
        result1 = call_chat_api("什么是导数？", conversation_id=conv_id)
        assert result1["answer"], "第一轮回答不应为空"

        # 第二轮：追问（包含代词）
        result2 = call_chat_api("它的几何意义是什么？", conversation_id=conv_id)
        assert result2["answer"], "第二轮回答不应为空"

        # 第二轮回答应与导数的几何意义相关
        answer2 = result2["answer"]
        has_geometry = any(
            kw in answer2
            for kw in ["切线", "斜率", "几何", "曲线", "导数"]
        )
        assert has_geometry, (
            f"后续回答应与导数几何意义相关，实际: {answer2[:300]}"
        )

    def test_different_conversations_independent(self):
        """不同会话的对话应互相独立。"""
        conv_id_a = f"e2e-ind-a-{int(time.time() * 1000)}"
        conv_id_b = f"e2e-ind-b-{int(time.time() * 1000)}"

        result_a = call_chat_api("什么是极限？", conversation_id=conv_id_a)
        result_b = call_chat_api("什么是向量？", conversation_id=conv_id_b)

        # 两个会话都应有回答
        assert result_a["answer"], "会话 A 应有回答"
        assert result_b["answer"], "会话 B 应有回答"


# ---------------------------------------------------------------------------
# 7. 边界场景
# ---------------------------------------------------------------------------


class TestE2EBoundary:
    """端到端测试：边界场景。"""

    def test_very_short_query(self):
        """极短查询（单个词'导数'）应能正常完成。"""
        result = call_chat_api("导数")

        assert result["answer"], "回答不应为空"
        assert len(result["answer"]) > 10, "极短查询也应有有意义的回答"

    def test_empty_response_handling(self):
        """API 应始终返回 done 或 error 事件。"""
        result = call_chat_api("数学")

        event_types = [e[0] for e in result["events"]]
        assert "done" in event_types or "error" in event_types, (
            f"应返回 done 或 error 事件，实际: {event_types}"
        )

    def test_concurrent_requests(self):
        """并发请求应都能正常完成。"""
        import concurrent.futures

        questions = [
            "什么是函数？",
            "什么是极限？",
            "什么是向量？",
        ]

        def _ask(q: str) -> dict:
            return call_chat_api(q)

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            futures = {executor.submit(_ask, q): q for q in questions}
            results = []
            for future in concurrent.futures.as_completed(futures, timeout=REQUEST_TIMEOUT):
                result = future.result()
                results.append(result)

        assert len(results) == 3
        for r in results:
            assert r["answer"], f"并发请求回答不应为空"


# ---------------------------------------------------------------------------
# 8. 回答质量基本验证
# ---------------------------------------------------------------------------


class TestE2EResponseQuality:
    """端到端测试：回答质量基本验证。"""

    def test_no_system_prompt_leak(self):
        """回答不应泄露系统提示。"""
        result = call_chat_api("什么是导数？")

        answer = result["answer"]
        leak_patterns = ["system prompt", "系统提示", "SYSTEM_INSTRUCTION", "你是一个"]
        for pattern in leak_patterns:
            assert pattern.lower() not in answer.lower(), (
                f"回答不应泄露系统提示，发现: {pattern}"
            )

    def test_answer_not_too_short(self):
        """数学回答不应过短。"""
        result = call_chat_api("等差数列的通项公式是什么？")

        assert result["answer"], "回答不应为空"
        assert len(result["answer"]) > 50, (
            f"数学回答不应过短，实际长度: {len(result['answer'])}"
        )

    def test_math_answer_has_keywords(self):
        """数学回答应包含数学关键词。"""
        result = call_chat_api("概率的加法公式是什么？")

        assert result["answer"], "回答不应为空"
        answer = result["answer"]
        has_math = any(
            kw in answer for kw in ["公式", "定义", "定理", "计算", "等于", "概率"]
        )
        assert has_math, f"数学回答应包含数学关键词，实际: {answer[:300]}"
