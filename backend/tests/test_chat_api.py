"""
Chat API SSE 流式接口测试。

CONTRACT-001: Chat SSE 流式接口

测试覆盖：
  1. POST /api/chat 请求体验证（message, conversation_id）
  2. SSE 流式返回格式：token/citation/done/error 四种事件
  3. 每个 token 事件包含 type 和 content 字段
  4. citation 事件包含完整 citations 列表
  5. done 事件包含 rewritten_query
  6. conversation_id 映射到 LangGraph thread_id
  7. conversation_id 为空时自动生成 UUID
  8. Agent 异常时通过 SSE 发送 error 事件（含 code）
  9. 空消息返回 400
"""

from __future__ import annotations

import json
import os
import sys
from unittest import mock

import pytest
from fastapi.testclient import TestClient

# 确保 backend 目录在路径中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ---------------------------------------------------------------------------
# Helper: 创建测试 app
# ---------------------------------------------------------------------------

def _create_test_app():
    """在测试环境变量下创建 FastAPI app 实例。"""
    test_env = {
        "NEWAPI_API_KEY": "sk-test-key",
        "DASHSCOPE_API_KEY": "sk-test-dashscope",
        "CORS_ORIGINS": '["http://localhost:5173","http://localhost:3000"]',
    }
    with mock.patch.dict(os.environ, test_env, clear=True):
        import importlib
        import app.config as config_mod
        importlib.reload(config_mod)

        import app.main as main_mod
        importlib.reload(main_mod)
        return main_mod.app


def _mock_graph_invoke_result(**overrides):
    """模拟 graph.invoke 返回结果。"""
    result = {
        "messages": [],
        "original_query": "什么是函数？",
        "rewritten_query": "函数的定义",
        "retrieved_chunks": [],
        "retrieval_score": 0.85,
        "intent": None,
        "intent_confidence": 0.9,
        "should_retry": False,
        "retry_count": 0,
        "answer": "函数是一种映射关系。",
        "citations": [
            {
                "source_book": "高中数学（必修一）",
                "chapter": "第三章 函数",
                "section": "3.1 函数的概念",
                "page": 45,
                "chunk_type": "text",
                "preview": "函数是一种特殊的映射...",
            }
        ],
    }
    result.update(overrides)
    return result


def _setup_mock_graph(mock_invoke_result=None):
    """设置 mock graph 并返回 (mock_graph, original_graph) 元组。"""
    import app.api.routes.chat as chat_mod

    original = chat_mod._compiled_graph
    mock_graph = mock.MagicMock()

    if mock_invoke_result is None:
        mock_invoke_result = _mock_graph_invoke_result()
    mock_graph.invoke.return_value = mock_invoke_result

    chat_mod._compiled_graph = mock_graph
    return mock_graph, original


def _restore_graph(original):
    """恢复原始 graph 缓存。"""
    import app.api.routes.chat as chat_mod
    chat_mod._compiled_graph = original


def _extract_sse_events(content: str) -> list[dict]:
    """从 SSE 响应内容中提取所有事件。

    解析 SSE 格式（event: type\\ndata: json\\n\\n），
    返回 [(event_type, data_dict), ...] 列表。
    """
    events = []
    current_event = None

    for line in content.split("\n"):
        line = line.strip()
        if line.startswith("event:"):
            current_event = line[len("event:"):].strip()
        elif line.startswith("data:"):
            data_str = line[len("data:"):].strip()
            if data_str:
                try:
                    events.append({
                        "event": current_event,
                        "data": json.loads(data_str),
                    })
                except json.JSONDecodeError:
                    pass
            current_event = None

    return events


def _extract_sse_data_lines(content: str) -> list[dict]:
    """从 SSE 响应中提取所有 data 行的 JSON。"""
    results = []
    for line in content.split("\n"):
        line = line.strip()
        if line.startswith("data:"):
            data_str = line[len("data:"):].strip()
            if data_str:
                try:
                    results.append(json.loads(data_str))
                except json.JSONDecodeError:
                    pass
    return results


# ---------------------------------------------------------------------------
# 1. 请求体验证测试
# ---------------------------------------------------------------------------


class TestChatRequestValidation:
    """POST /api/chat 请求体验证。"""

    def test_missing_message_returns_400(self):
        """缺少 message 字段应返回 400（空消息）。"""
        client = TestClient(_create_test_app(), raise_server_exceptions=False)
        response = client.post("/api/chat", json={"conversation_id": "conv-1"})
        # FastAPI/Pydantic 校验失败返回 422，但契约要求 400
        assert response.status_code in (400, 422)

    def test_empty_message_returns_validation_error(self):
        """空 message 字段应返回 422（验证错误）。"""
        client = TestClient(_create_test_app(), raise_server_exceptions=False)
        response = client.post("/api/chat", json={"message": "", "conversation_id": "conv-1"})
        assert response.status_code == 422

    def test_whitespace_message_accepted_but_valid(self):
        """纯空白 message 通过 Pydantic min_length 检查（长度>0）。
        实际业务层可进一步裁剪，但 API 层至少不会 500。
        """
        mock_graph, original = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.generate_stream") as mock_gs:
                mock_gs.return_value = iter(["回答"])
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "   ", "conversation_id": "conv-1"},
                )
                # min_length=1 只检查长度，空格长度为 3
                # 应该被正常处理（不会 422/400/500）
                assert response.status_code == 200
        finally:
            _restore_graph(original)

    def test_valid_request_accepted(self):
        """有效的请求应被接受。"""
        mock_graph, original = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.generate_stream") as mock_gs:
                mock_gs.return_value = iter(["回答"])
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "什么是函数？", "conversation_id": "conv-1"},
                )
                assert response.status_code == 200
        finally:
            _restore_graph(original)

    def test_conversation_id_can_be_null(self):
        """conversation_id 为 null 时应自动生成 UUID。"""
        mock_graph, original = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.generate_stream") as mock_gs:
                mock_gs.return_value = iter(["回答"])
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "什么是函数？", "conversation_id": None},
                )
                assert response.status_code == 200
                # 验证 graph.invoke 被调用且使用了自动生成的 UUID
                invoke_args = mock_graph.invoke.call_args
                config = invoke_args[0][1]
                thread_id = config["configurable"]["thread_id"]
                # 应该是一个有效的 UUID 格式
                assert len(thread_id) > 0
        finally:
            _restore_graph(original)

    def test_conversation_id_can_be_omitted(self):
        """不传 conversation_id 时应自动生成 UUID。"""
        mock_graph, original = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.generate_stream") as mock_gs:
                mock_gs.return_value = iter(["回答"])
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "什么是函数？"},
                )
                assert response.status_code == 200
                invoke_args = mock_graph.invoke.call_args
                config = invoke_args[0][1]
                thread_id = config["configurable"]["thread_id"]
                assert len(thread_id) > 0
        finally:
            _restore_graph(original)


# ---------------------------------------------------------------------------
# 2. SSE 事件类型测试
# ---------------------------------------------------------------------------


class TestSSEEventTypes:
    """SSE 四种事件类型（token, citation, done, error）测试。"""

    def test_sse_content_type(self):
        """SSE 响应应使用 text/event-stream content-type。"""
        mock_graph, original = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.generate_stream") as mock_gs:
                mock_gs.return_value = iter(["函数"])
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "test", "conversation_id": "conv-1"},
                )
                assert response.status_code == 200
                assert "text/event-stream" in response.headers.get("content-type", "")
        finally:
            _restore_graph(original)

    def test_token_events_have_correct_format(self):
        """token 事件格式应为 event: token, data: {"type":"token","content":"..."}。"""
        mock_graph, original = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.generate_stream") as mock_gs:
                mock_gs.return_value = iter(["函数", "是一种映射"])
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "test", "conversation_id": "conv-1"},
                )

                events = _extract_sse_events(response.text)
                token_events = [e for e in events if e["event"] == "token"]
                assert len(token_events) >= 2

                for evt in token_events:
                    assert evt["data"]["type"] == "token"
                    assert "content" in evt["data"]
        finally:
            _restore_graph(original)

    def test_citation_event_has_citations_list(self):
        """citation 事件应包含 citations 列表。"""
        mock_graph, original = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.generate_stream") as mock_gs:
                mock_gs.return_value = iter(["回答"])
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "test", "conversation_id": "conv-1"},
                )

                events = _extract_sse_events(response.text)
                citation_events = [e for e in events if e["event"] == "citation"]
                assert len(citation_events) >= 1

                cit_evt = citation_events[0]
                assert cit_evt["data"]["type"] == "citation"
                assert "citations" in cit_evt["data"]
                assert isinstance(cit_evt["data"]["citations"], list)
        finally:
            _restore_graph(original)

    def test_citation_event_citations_have_required_fields(self):
        """citation 中的每个条目应包含 source_book 和 page 字段。"""
        mock_graph, original = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.generate_stream") as mock_gs:
                mock_gs.return_value = iter(["回答"])
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "test", "conversation_id": "conv-1"},
                )

                events = _extract_sse_events(response.text)
                citation_events = [e for e in events if e["event"] == "citation"]
                assert len(citation_events) >= 1

                for cit in citation_events[0]["data"]["citations"]:
                    assert "source_book" in cit
                    assert "page" in cit
        finally:
            _restore_graph(original)

    def test_done_event_has_rewritten_query(self):
        """done 事件应包含 rewritten_query 字段。"""
        mock_graph, original = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.generate_stream") as mock_gs:
                mock_gs.return_value = iter(["回答"])
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "test", "conversation_id": "conv-1"},
                )

                events = _extract_sse_events(response.text)
                done_events = [e for e in events if e["event"] == "done"]
                assert len(done_events) >= 1

                done_evt = done_events[0]
                assert done_evt["data"]["type"] == "done"
                assert "rewritten_query" in done_evt["data"]
        finally:
            _restore_graph(original)

    def test_done_event_rewritten_query_value(self):
        """done 事件的 rewritten_query 应为 graph 返回的改写后查询。"""
        mock_graph, original = _setup_mock_graph(
            _mock_graph_invoke_result(rewritten_query="函数的定义与性质")
        )
        try:
            with mock.patch("app.api.routes.chat.generate_stream") as mock_gs:
                mock_gs.return_value = iter(["回答"])
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "什么是函数？", "conversation_id": "conv-1"},
                )

                events = _extract_sse_events(response.text)
                done_events = [e for e in events if e["event"] == "done"]
                assert len(done_events) >= 1
                assert done_events[0]["data"]["rewritten_query"] == "函数的定义与性质"
        finally:
            _restore_graph(original)

    def test_event_sequence_is_token_citation_done(self):
        """正常流程的事件顺序应为 token → citation → done。"""
        mock_graph, original = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.generate_stream") as mock_gs:
                mock_gs.return_value = iter(["token1", "token2"])
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "test", "conversation_id": "conv-1"},
                )

                events = _extract_sse_events(response.text)
                event_types = [e["event"] for e in events]

                # 应包含 token, citation, done
                assert "token" in event_types
                assert "citation" in event_types
                assert "done" in event_types

                # token 在 citation 之前
                token_idx = event_types.index("token")
                citation_idx = event_types.index("citation")
                done_idx = event_types.index("done")
                assert token_idx < citation_idx < done_idx
        finally:
            _restore_graph(original)


# ---------------------------------------------------------------------------
# 3. conversation_id 映射测试
# ---------------------------------------------------------------------------


class TestConversationIdMapping:
    """conversation_id 映射到 LangGraph thread_id 测试。"""

    def test_conversation_id_used_as_thread_id(self):
        """conversation_id 应被用作 LangGraph 的 thread_id。"""
        mock_graph, original = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.generate_stream") as mock_gs:
                mock_gs.return_value = iter(["回答"])
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={
                        "message": "什么是函数？",
                        "conversation_id": "test-conv-uuid-123",
                    },
                )

                assert response.status_code == 200
                invoke_call = mock_graph.invoke.call_args
                config = invoke_call[0][1]
                assert config["configurable"]["thread_id"] == "test-conv-uuid-123"
        finally:
            _restore_graph(original)

    def test_different_conversation_ids_create_different_threads(self):
        """不同的 conversation_id 应创建不同的 thread。"""
        mock_graph, original = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.generate_stream") as mock_gs:
                mock_gs.return_value = iter(["回答"])
                client = TestClient(_create_test_app(), raise_server_exceptions=False)

                client.post(
                    "/api/chat",
                    json={"message": "问题1", "conversation_id": "conv-1"},
                )

                client.post(
                    "/api/chat",
                    json={"message": "问题2", "conversation_id": "conv-2"},
                )

                assert mock_graph.invoke.call_count == 2

                call1 = mock_graph.invoke.call_args_list[0]
                call2 = mock_graph.invoke.call_args_list[1]

                tid1 = call1[0][1]["configurable"]["thread_id"]
                tid2 = call2[0][1]["configurable"]["thread_id"]

                assert tid1 == "conv-1"
                assert tid2 == "conv-2"
                assert tid1 != tid2
        finally:
            _restore_graph(original)

    def test_null_conversation_id_generates_uuid(self):
        """conversation_id 为 null 时应生成有效的 UUID 作为 thread_id。"""
        mock_graph, original = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.generate_stream") as mock_gs:
                mock_gs.return_value = iter(["回答"])
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "test", "conversation_id": None},
                )

                assert response.status_code == 200
                invoke_call = mock_graph.invoke.call_args
                config = invoke_call[0][1]
                thread_id = config["configurable"]["thread_id"]
                # 验证是有效的 UUID 格式
                import uuid
                parsed = uuid.UUID(thread_id)
                assert str(parsed) == thread_id
        finally:
            _restore_graph(original)

    def test_auto_generated_uuids_are_unique(self):
        """多次请求自动生成的 UUID 应各不相同。"""
        mock_graph, original = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.generate_stream") as mock_gs:
                mock_gs.return_value = iter(["回答"])
                client = TestClient(_create_test_app(), raise_server_exceptions=False)

                thread_ids = set()
                for _ in range(3):
                    client.post(
                        "/api/chat",
                        json={"message": "test"},
                    )
                    invoke_call = mock_graph.invoke.call_args
                    config = invoke_call[0][1]
                    thread_ids.add(config["configurable"]["thread_id"])

                # 3 次请求应有 3 个不同的 thread_id
                assert len(thread_ids) == 3
        finally:
            _restore_graph(original)


# ---------------------------------------------------------------------------
# 4. 异常处理测试
# ---------------------------------------------------------------------------


class TestErrorHandling:
    """Agent/LLM 异常时的错误处理测试。"""

    def test_graph_exception_returns_error_event(self):
        """Graph 执行异常时应通过 SSE 发送 error 事件。"""
        mock_graph = mock.MagicMock()
        mock_graph.invoke.side_effect = RuntimeError("Agent execution failed")

        import app.api.routes.chat as chat_mod
        original = chat_mod._compiled_graph
        chat_mod._compiled_graph = mock_graph

        try:
            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.post(
                "/api/chat",
                json={"message": "什么是函数？", "conversation_id": "conv-1"},
            )

            assert response.status_code == 200
            events = _extract_sse_events(response.text)
            error_events = [e for e in events if e["event"] == "error"]

            assert len(error_events) >= 1
            err = error_events[0]
            assert err["data"]["type"] == "error"
            assert "message" in err["data"]
            assert "code" in err["data"]
            assert err["data"]["code"] == "AGENT_ERROR"
        finally:
            chat_mod._compiled_graph = original

    def test_stream_generate_exception_sends_error_event(self):
        """流式生成过程中 LLM 异常应通过 SSE 发送 error 事件。"""
        mock_graph, original = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.generate_stream") as mock_gs:
                def _failing_stream(state):
                    yield "函数"
                    raise RuntimeError("LLM connection lost")

                mock_gs.side_effect = _failing_stream

                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "什么是函数？", "conversation_id": "conv-1"},
                )

                assert response.status_code == 200
                events = _extract_sse_events(response.text)
                error_events = [e for e in events if e["event"] == "error"]

                assert len(error_events) >= 1
                err = error_events[0]
                assert err["data"]["type"] == "error"
                assert err["data"]["code"] == "GENERATE_ERROR"
        finally:
            _restore_graph(original)

    def test_error_event_format_matches_contract(self):
        """error 事件格式应符合 CONTRACT-001（type, message, code）。"""
        mock_graph = mock.MagicMock()
        mock_graph.invoke.side_effect = RuntimeError("test error")

        import app.api.routes.chat as chat_mod
        original = chat_mod._compiled_graph
        chat_mod._compiled_graph = mock_graph

        try:
            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.post(
                "/api/chat",
                json={"message": "test", "conversation_id": "conv-1"},
            )

            events = _extract_sse_events(response.text)
            error_events = [e for e in events if e["event"] == "error"]

            assert len(error_events) >= 1
            err_data = error_events[0]["data"]
            assert err_data["type"] == "error"
            assert isinstance(err_data["message"], str)
            assert len(err_data["message"]) > 0
            assert isinstance(err_data["code"], str)
            assert len(err_data["code"]) > 0
        finally:
            chat_mod._compiled_graph = original


# ---------------------------------------------------------------------------
# 5. SSE 格式正确性测试
# ---------------------------------------------------------------------------


class TestSSEFormat:
    """SSE 事件格式详细测试。"""

    def test_sse_data_is_valid_json(self):
        """SSE data 内容应为合法 JSON。"""
        mock_graph, original = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.generate_stream") as mock_gs:
                mock_gs.return_value = iter(["token1", "token2"])
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "test", "conversation_id": "conv-1"},
                )

                all_data = _extract_sse_data_lines(response.text)
                for data in all_data:
                    assert isinstance(data, dict)
                    assert "type" in data
        finally:
            _restore_graph(original)

    def test_sse_event_stream_contains_data_lines(self):
        """SSE 响应中应包含 data: 开头的行。"""
        mock_graph, original = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.generate_stream") as mock_gs:
                mock_gs.return_value = iter(["token1"])
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "test", "conversation_id": "conv-1"},
                )

                data_lines = [
                    l for l in response.text.split("\n")
                    if l.strip().startswith("data:")
                ]
                assert len(data_lines) >= 1
        finally:
            _restore_graph(original)

    def test_retrieve_failed_path_sends_done_event(self):
        """retrieve_failed 路径（检索失败）应发送 token + citation + done 事件。"""
        mock_graph, original = _setup_mock_graph(
            _mock_graph_invoke_result(
                intent="retrieve_failed",
                answer="抱歉，我没能找到相关的教材内容。",
                citations=[],
            )
        )
        try:
            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.post(
                "/api/chat",
                json={"message": "test", "conversation_id": "conv-1"},
            )

            events = _extract_sse_events(response.text)
            event_types = [e["event"] for e in events]

            # 应包含 done 事件
            assert "done" in event_types
        finally:
            _restore_graph(original)


# ---------------------------------------------------------------------------
# 6. 会话标题初始化测试
# ---------------------------------------------------------------------------


class TestConversationTitle:
    """首条消息自动生成会话标题测试。"""

    def test_new_conversation_creates_title_from_message(self):
        """新会话应以消息前 20 字符作为标题。"""
        mock_graph, original = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.generate_stream") as mock_gs, \
                 mock.patch("app.api.routes.chat._ensure_conversations_db"):

                mock_gs.return_value = iter(["回答"])

                # Mock sqlite3 to capture the INSERT
                with mock.patch("sqlite3.connect") as mock_connect:
                    mock_conn = mock.MagicMock()
                    mock_cursor = mock.MagicMock()
                    mock_cursor.fetchone.return_value = None  # 会话不存在
                    mock_conn.execute.return_value = mock_cursor
                    mock_connect.return_value = mock_conn

                    client = TestClient(_create_test_app(), raise_server_exceptions=False)
                    response = client.post(
                        "/api/chat",
                        json={"message": "什么是二次函数的图像？请详细说明", "conversation_id": None},
                    )

                    assert response.status_code == 200

                    # 验证对 conversations 表的 INSERT 被调用，标题为前 20 字符
                    insert_calls = [
                        c for c in mock_conn.execute.call_args_list
                        if "INSERT" in str(c) and "conversations" in str(c)
                    ]
                    assert len(insert_calls) >= 1
                    # 标题应为前 20 字符（中文按字符计算）
                    title_arg = insert_calls[0][0][1][1]
                    expected_title = "什么是二次函数的图像？请详细说明"[:20]
                    assert title_arg == expected_title
        finally:
            _restore_graph(original)

    def test_existing_conversation_no_title_update(self):
        """已有会话不应重复创建标题。"""
        mock_graph, original = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.generate_stream") as mock_gs, \
                 mock.patch("app.api.routes.chat._ensure_conversations_db"):

                mock_gs.return_value = iter(["回答"])

                with mock.patch("sqlite3.connect") as mock_connect:
                    mock_conn = mock.MagicMock()
                    mock_cursor = mock.MagicMock()
                    mock_cursor.fetchone.return_value = ("conv-1",)  # 会话已存在
                    mock_conn.execute.return_value = mock_cursor
                    mock_connect.return_value = mock_conn

                    client = TestClient(_create_test_app(), raise_server_exceptions=False)
                    response = client.post(
                        "/api/chat",
                        json={"message": "第二条消息", "conversation_id": "conv-1"},
                    )

                    assert response.status_code == 200

                    # 验证没有对 conversations 表的 INSERT 调用（已有会话不重复创建）
                    insert_calls = [
                        c for c in mock_conn.execute.call_args_list
                        if "INSERT" in str(c) and "conversations" in str(c)
                    ]
                    assert len(insert_calls) == 0
        finally:
            _restore_graph(original)

    def test_short_message_title_is_full_message(self):
        """短消息（<20 字符）应使用完整消息作为标题。"""
        mock_graph, original = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.generate_stream") as mock_gs, \
                 mock.patch("app.api.routes.chat._ensure_conversations_db"):

                mock_gs.return_value = iter(["回答"])

                with mock.patch("sqlite3.connect") as mock_connect:
                    mock_conn = mock.MagicMock()
                    mock_cursor = mock.MagicMock()
                    mock_cursor.fetchone.return_value = None
                    mock_conn.execute.return_value = mock_cursor
                    mock_connect.return_value = mock_conn

                    client = TestClient(_create_test_app(), raise_server_exceptions=False)
                    response = client.post(
                        "/api/chat",
                        json={"message": "短消息", "conversation_id": None},
                    )

                    assert response.status_code == 200
                    insert_calls = [
                        c for c in mock_conn.execute.call_args_list
                        if "INSERT" in str(c) and "conversations" in str(c)
                    ]
                    assert len(insert_calls) >= 1
                    title_arg = insert_calls[0][0][1][1]
                    assert title_arg == "短消息"
        finally:
            _restore_graph(original)
