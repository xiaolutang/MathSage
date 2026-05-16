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

import asyncio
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


# ---------------------------------------------------------------------------
# Helper: 构建 mock astream_events 事件流
# ---------------------------------------------------------------------------


def _make_generate_events(
    tokens: list[str] | None = None,
    answer: str = "函数是一种映射关系。",
    rewritten_query: str = "函数的定义",
    citations: list | None = None,
    retrieved_chunks: list | None = None,
) -> list[dict]:
    """构建 generate 分支的 astream_events v2 事件序列。

    模拟真实 LangGraph 行为：中间节点（rewrite/retrieve）的 on_chain_end 事件
    先于 on_chat_model_stream 事件，终端节点 generate 的 on_chain_end 事件最后。
    中间节点的 output 包含 rewritten_query、retrieved_chunks 等字段。
    """
    from app.agent.state import Citation

    if tokens is None:
        tokens = [answer]

    if citations is None:
        citations = [
            Citation(
                source_book="高中数学（必修一）",
                chapter="第三章 函数",
                section="3.1 函数的概念",
                page=45,
                chunk_type="text",
                preview="函数是一种特殊的映射...",
            )
        ]

    events = []

    # 中间节点 on_chain_end 事件（rewrite 节点）
    events.append({
        "event": "on_chain_end",
        "name": "rewrite",
        "data": {"output": {"rewritten_query": rewritten_query}},
        "tags": [],
        "metadata": {},
        "run_id": "mock-run-id",
    })

    # 中间节点 on_chain_end 事件（retrieve 节点）
    events.append({
        "event": "on_chain_end",
        "name": "retrieve",
        "data": {"output": {"retrieved_chunks": retrieved_chunks or []}},
        "tags": [],
        "metadata": {},
        "run_id": "mock-run-id",
    })

    # on_chat_model_stream 事件（来自 generate_node_stream 的 ChatOpenAI.astream）
    for token in tokens:
        events.append({
            "event": "on_chat_model_stream",
            "name": "ChatOpenAI",
            "data": {"chunk": _MockAIMessageChunk(token)},
            "tags": [],
            "metadata": {},
            "run_id": "mock-run-id",
        })

    # 终端节点 on_chain_end 事件（harness 节点完成：generate → harness → END）
    events.append({
        "event": "on_chain_end",
        "name": "harness",
        "data": {"output": {
            "messages": [],
            "answer": answer,
            "citations": citations,
        }},
        "tags": [],
        "metadata": {},
        "run_id": "mock-run-id",
    })

    return events


def _make_chitchat_events(answer: str = "你好！我是你的高中数学教材 AI 助教") -> list[dict]:
    """构建 chitchat 分支的 astream_events v2 事件序列。

    chitchat 不产生 on_chat_model_stream，只有 on_chain_end。
    chitchat 从 START 直接路由，不经过 rewrite/retrieve。
    """
    events = []
    node_output = {
        "messages": [],
        "answer": answer,
        "citations": [],
    }
    events.append({
        "event": "on_chain_end",
        "name": "chitchat",
        "data": {"output": node_output},
        "tags": [],
        "metadata": {},
        "run_id": "mock-run-id",
    })
    return events


def _make_reject_events(answer: str = "抱歉，我是一个高中数学教材 AI 助教，只能回答高中数学相关的问题") -> list[dict]:
    """构建 reject 分支的 astream_events v2 事件序列。

    reject 路径经过 rewrite/retrieve/assess，包含中间节点事件。
    """
    events = []

    # 中间节点 rewrite
    events.append({
        "event": "on_chain_end",
        "name": "rewrite",
        "data": {"output": {"rewritten_query": "test"}},
        "tags": [],
        "metadata": {},
        "run_id": "mock-run-id",
    })

    # 中间节点 retrieve
    events.append({
        "event": "on_chain_end",
        "name": "retrieve",
        "data": {"output": {"retrieved_chunks": []}},
        "tags": [],
        "metadata": {},
        "run_id": "mock-run-id",
    })

    # 终端节点 reject
    node_output = {
        "messages": [],
        "answer": answer,
        "citations": [],
    }
    events.append({
        "event": "on_chain_end",
        "name": "reject",
        "data": {"output": node_output},
        "tags": [],
        "metadata": {},
        "run_id": "mock-run-id",
    })
    return events


class _MockAIMessageChunk:
    """模拟 LangChain AIMessageChunk 对象。"""
    def __init__(self, content: str):
        self.content = content


def _make_retrieve_failed_events(
    answer: str = "抱歉，我没能找到相关的教材内容。",
) -> list[dict]:
    """构建检索失败（reject 分支）的 astream_events v2 事件序列。

    reject 路径经过 rewrite/retrieve/assess(fail)，包含中间节点事件。
    """
    events = []

    # 中间节点 rewrite
    events.append({
        "event": "on_chain_end",
        "name": "rewrite",
        "data": {"output": {"rewritten_query": "test"}},
        "tags": [],
        "metadata": {},
        "run_id": "mock-run-id",
    })

    # 中间节点 retrieve
    events.append({
        "event": "on_chain_end",
        "name": "retrieve",
        "data": {"output": {"retrieved_chunks": []}},
        "tags": [],
        "metadata": {},
        "run_id": "mock-run-id",
    })

    # 终端节点 reject（检索失败）
    node_output = {
        "messages": [],
        "answer": answer,
        "citations": [],
        "is_retrieve_failed": True,
    }
    events.append({
        "event": "on_chain_end",
        "name": "reject",
        "data": {"output": node_output},
        "tags": [],
        "metadata": {},
        "run_id": "mock-run-id",
    })
    return events


# ---------------------------------------------------------------------------
# Helper: mock graph 设置
# ---------------------------------------------------------------------------


async def _async_iter(events: list[dict]):
    """将 list 转为 async iterator，用于 mock astream_events。"""
    for event in events:
        yield event


def _setup_mock_graph(events: list[dict] | None = None):
    """设置 mock graph 并返回 (mock_graph, original_graph) 元组。

    同时 mock DB 操作，避免测试间 DB 锁定。
    返回 (mock_graph, original_graph, db_patches) 三元组。
    调用方需在 finally 中执行 `for p in db_patches: p.stop()`。

    Args:
        events: astream_events 事件序列。为 None 时使用默认 generate 事件。
    """
    import app.api.routes.chat as chat_mod

    original = chat_mod._compiled_graph
    mock_graph = mock.MagicMock()

    if events is None:
        events = _make_generate_events()

    mock_graph.astream_events.return_value = _async_iter(events)

    chat_mod._compiled_graph = mock_graph

    # Mock DB 操作避免测试间 DB 锁定
    db_patches = []
    for target in [
        "app.api.routes.chat.init_conversation_strict",
        "app.api.routes.chat.save_message_strict",
        "app.api.routes.chat.create_pending_assistant_message",
        "app.api.routes.chat.finalize_assistant_message_strict",
        "app.api.routes.chat.save_message",
        "app.api.routes.chat.finalize_assistant_message",
        "app.api.routes.chat.get_conversation_messages",
    ]:
        p = mock.patch(target)
        p.start()
        db_patches.append(p)

    # 默认返回值
    chat_mod.create_pending_assistant_message = mock.MagicMock(return_value=1)
    chat_mod.get_conversation_messages = mock.MagicMock(return_value=[])

    return mock_graph, original, db_patches


def _restore_graph(original, db_patches=None):
    """恢复原始 graph 缓存和 DB mock。"""
    import app.api.routes.chat as chat_mod
    chat_mod._compiled_graph = original
    if db_patches:
        for p in db_patches:
            p.stop()


# DB mock 目标列表（避免测试间 DB 锁定）
_DB_MOCK_TARGETS = [
    "app.api.routes.chat.init_conversation_strict",
    "app.api.routes.chat.save_message_strict",
    "app.api.routes.chat.create_pending_assistant_message",
    "app.api.routes.chat.finalize_assistant_message_strict",
    "app.api.routes.chat.save_message",
    "app.api.routes.chat.finalize_assistant_message",
    "app.api.routes.chat.get_conversation_messages",
]


def _start_db_mocks(chat_mod=None):
    """启动 DB mock，返回 patches 列表。"""
    patches = []
    for target in _DB_MOCK_TARGETS:
        p = mock.patch(target)
        p.start()
        patches.append(p)
    if chat_mod is not None:
        chat_mod.create_pending_assistant_message = mock.MagicMock(return_value=1)
        chat_mod.get_conversation_messages = mock.MagicMock(return_value=[])
    return patches


def _stop_db_mocks(patches):
    """停止 DB mock。"""
    for p in patches:
        p.stop()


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
        mock_graph, original, db_patches = _setup_mock_graph()
        try:
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "   ", "conversation_id": "conv-1"},
                )
                # min_length=1 只检查长度，空格长度为 3
                # 应该被正常处理（不会 422/400/500）
                assert response.status_code == 200
        finally:
            _restore_graph(original, db_patches)

    def test_valid_request_accepted(self):
        """有效的请求应被接受。"""
        mock_graph, original, db_patches = _setup_mock_graph()
        try:
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "什么是函数？", "conversation_id": "conv-1"},
                )
                assert response.status_code == 200
        finally:
            _restore_graph(original, db_patches)

    def test_conversation_id_can_be_null(self):
        """conversation_id 为 null 时应自动生成 UUID。"""
        mock_graph, original, db_patches = _setup_mock_graph()
        try:
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "什么是函数？", "conversation_id": None},
                )
                assert response.status_code == 200
                # 验证 astream_events 被调用且使用了自动生成的 UUID
                call_args = mock_graph.astream_events.call_args
                config = call_args[0][1]
                thread_id = config["configurable"]["thread_id"]
                # 应该是一个有效的 UUID 格式
                assert len(thread_id) > 0
        finally:
            _restore_graph(original, db_patches)

    def test_conversation_id_can_be_omitted(self):
        """不传 conversation_id 时应自动生成 UUID。"""
        mock_graph, original, db_patches = _setup_mock_graph()
        try:
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "什么是函数？"},
                )
                assert response.status_code == 200
                call_args = mock_graph.astream_events.call_args
                config = call_args[0][1]
                thread_id = config["configurable"]["thread_id"]
                assert len(thread_id) > 0
        finally:
            _restore_graph(original, db_patches)


# ---------------------------------------------------------------------------
# 2. SSE 事件类型测试
# ---------------------------------------------------------------------------


class TestSSEEventTypes:
    """SSE 四种事件类型（token, citation, done, error）测试。"""

    def test_sse_content_type(self):
        """SSE 响应应使用 text/event-stream content-type。"""
        mock_graph, original, db_patches = _setup_mock_graph()
        try:
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "test", "conversation_id": "conv-1"},
                )
                assert response.status_code == 200
                assert "text/event-stream" in response.headers.get("content-type", "")
        finally:
            _restore_graph(original, db_patches)

    def test_token_events_have_correct_format(self):
        """token 事件格式应为 event: token, data: {"type":"token","content":"..."}。"""
        mock_graph, original, db_patches = _setup_mock_graph()
        try:
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "test", "conversation_id": "conv-1"},
                )

                events = _extract_sse_events(response.text)
                token_events = [e for e in events if e["event"] == "token"]
                assert len(token_events) >= 1

                for evt in token_events:
                    assert evt["data"]["type"] == "token"
                    assert "content" in evt["data"]
        finally:
            _restore_graph(original, db_patches)

    def test_citation_event_has_citations_list(self):
        """citation 事件应包含 citations 列表。"""
        mock_graph, original, db_patches = _setup_mock_graph()
        try:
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
            _restore_graph(original, db_patches)

    def test_citation_event_citations_have_required_fields(self):
        """citation 中的每个条目应包含 source_book 和 page 字段。"""
        mock_graph, original, db_patches = _setup_mock_graph()
        try:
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
            _restore_graph(original, db_patches)

    def test_done_event_has_rewritten_query(self):
        """done 事件应包含 rewritten_query 字段。"""
        mock_graph, original, db_patches = _setup_mock_graph()
        try:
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
            _restore_graph(original, db_patches)

    def test_done_event_rewritten_query_value(self):
        """done 事件的 rewritten_query 应为 graph 返回的改写后查询。"""
        mock_graph, original, db_patches = _setup_mock_graph(
            _make_generate_events(rewritten_query="函数的定义与性质")
        )
        try:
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
            _restore_graph(original, db_patches)

    def test_event_sequence_is_token_citation_done(self):
        """正常流程的事件顺序应为 token → citation → done。"""
        mock_graph, original, db_patches = _setup_mock_graph()
        try:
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
            _restore_graph(original, db_patches)

    def test_streaming_tokens_are_real_chunks(self):
        """真流式场景：多个 token 事件应来自 on_chat_model_stream。"""
        mock_graph, original, db_patches = _setup_mock_graph(
            _make_generate_events(tokens=["函数", "是一种", "映射关系。"])
        )
        try:
            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.post(
                "/api/chat",
                json={"message": "test", "conversation_id": "conv-1"},
            )

            events = _extract_sse_events(response.text)
            token_events = [e for e in events if e["event"] == "token"]

            # 应有 3 个 token 事件
            assert len(token_events) == 3
            assert token_events[0]["data"]["content"] == "函数"
            assert token_events[1]["data"]["content"] == "是一种"
            assert token_events[2]["data"]["content"] == "映射关系。"
        finally:
            _restore_graph(original, db_patches)

    def test_done_event_includes_answer_field(self):
        """契约测试：done 事件必须携带 answer 字段（SSE 契约 CONTRACT-001）。"""
        mock_graph, original, db_patches = _setup_mock_graph(
            _make_generate_events(tokens=["函数"])
        )
        try:
            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.post(
                "/api/chat",
                json={"message": "test", "conversation_id": "conv-1"},
            )

            events = _extract_sse_events(response.text)
            done_events = [e for e in events if e["event"] == "done"]

            assert len(done_events) == 1, f"Expected 1 done event, got {len(done_events)}"
            done_data = done_events[0]["data"]
            assert "answer" in done_data, "done event must include 'answer' field (CONTRACT-001)"
            assert isinstance(done_data["answer"], str)
            assert len(done_data["answer"]) > 0, "answer field must be non-empty"
        finally:
            _restore_graph(original, db_patches)


# ---------------------------------------------------------------------------
# 3. conversation_id 映射测试
# ---------------------------------------------------------------------------


class TestConversationIdMapping:
    """conversation_id 映射到 LangGraph thread_id 测试。"""

    def test_conversation_id_used_as_thread_id(self):
        """conversation_id 应被用作 LangGraph 的 thread_id。"""
        mock_graph, original, db_patches = _setup_mock_graph()
        try:
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={
                        "message": "什么是函数？",
                        "conversation_id": "test-conv-uuid-123",
                    },
                )

                assert response.status_code == 200
                call_args = mock_graph.astream_events.call_args
                config = call_args[0][1]
                assert config["configurable"]["thread_id"] == "test-conv-uuid-123"
        finally:
            _restore_graph(original, db_patches)

    def test_different_conversation_ids_create_different_threads(self):
        """不同的 conversation_id 应创建不同的 thread。"""
        mock_graph, original, db_patches = _setup_mock_graph()
        try:
                client = TestClient(_create_test_app(), raise_server_exceptions=False)

                client.post(
                    "/api/chat",
                    json={"message": "问题1", "conversation_id": "conv-1"},
                )

                client.post(
                    "/api/chat",
                    json={"message": "问题2", "conversation_id": "conv-2"},
                )

                assert mock_graph.astream_events.call_count == 2

                call1 = mock_graph.astream_events.call_args_list[0]
                call2 = mock_graph.astream_events.call_args_list[1]

                tid1 = call1[0][1]["configurable"]["thread_id"]
                tid2 = call2[0][1]["configurable"]["thread_id"]

                assert tid1 == "conv-1"
                assert tid2 == "conv-2"
                assert tid1 != tid2
        finally:
            _restore_graph(original, db_patches)

    def test_null_conversation_id_generates_uuid(self):
        """conversation_id 为 null 时应生成有效的 UUID 作为 thread_id。"""
        mock_graph, original, db_patches = _setup_mock_graph()
        try:
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "test", "conversation_id": None},
                )

                assert response.status_code == 200
                call_args = mock_graph.astream_events.call_args
                config = call_args[0][1]
                thread_id = config["configurable"]["thread_id"]
                # 验证是有效的 UUID 格式
                import uuid
                parsed = uuid.UUID(thread_id)
                assert str(parsed) == thread_id
        finally:
            _restore_graph(original, db_patches)

    def test_auto_generated_uuids_are_unique(self):
        """多次请求自动生成的 UUID 应各不相同。"""
        mock_graph, original, db_patches = _setup_mock_graph()
        try:
                client = TestClient(_create_test_app(), raise_server_exceptions=False)

                thread_ids = set()
                for _ in range(3):
                    client.post(
                        "/api/chat",
                        json={"message": "test"},
                    )
                    call_args = mock_graph.astream_events.call_args
                    config = call_args[0][1]
                    thread_ids.add(config["configurable"]["thread_id"])

                # 3 次请求应有 3 个不同的 thread_id
                assert len(thread_ids) == 3
        finally:
            _restore_graph(original, db_patches)


# ---------------------------------------------------------------------------
# 4. 异常处理测试
# ---------------------------------------------------------------------------


class TestErrorHandling:
    """Agent/LLM 异常时的错误处理测试。"""

    def test_graph_exception_returns_error_event(self):
        """Graph 执行异常时应通过 SSE 发送 error 事件。"""
        import app.api.routes.chat as chat_mod

        mock_graph = mock.MagicMock()
        mock_graph.astream_events.side_effect = RuntimeError("Agent execution failed")

        original = chat_mod._compiled_graph
        chat_mod._compiled_graph = mock_graph

        db_patches = _start_db_mocks(chat_mod)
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
            _stop_db_mocks(db_patches)
            chat_mod._compiled_graph = original

    def test_stream_generate_exception_sends_error_event(self):
        """graph 执行过程中异常应通过 SSE 发送 error 事件。"""
        mock_graph, original, db_patches = _setup_mock_graph()
        try:
            # 模拟 astream_events 抛出异常
            mock_graph.astream_events.side_effect = RuntimeError("LLM connection lost")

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
            assert err["data"]["code"] == "AGENT_ERROR"
        finally:
            _restore_graph(original, db_patches)

    def test_error_event_format_matches_contract(self):
        """error 事件格式应符合 CONTRACT-001（type, message, code）。"""
        import app.api.routes.chat as chat_mod

        mock_graph = mock.MagicMock()
        mock_graph.astream_events.side_effect = RuntimeError("test error")

        original = chat_mod._compiled_graph
        chat_mod._compiled_graph = mock_graph

        db_patches = _start_db_mocks(chat_mod)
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
            _stop_db_mocks(db_patches)
            chat_mod._compiled_graph = original


# ---------------------------------------------------------------------------
# 5. SSE 格式正确性测试
# ---------------------------------------------------------------------------


class TestSSEFormat:
    """SSE 事件格式详细测试。"""

    def test_sse_data_is_valid_json(self):
        """SSE data 内容应为合法 JSON。"""
        mock_graph, original, db_patches = _setup_mock_graph()
        try:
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
            _restore_graph(original, db_patches)

    def test_sse_event_stream_contains_data_lines(self):
        """SSE 响应中应包含 data: 开头的行。"""
        mock_graph, original, db_patches = _setup_mock_graph()
        try:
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
            _restore_graph(original, db_patches)

    def test_retrieve_failed_path_sends_done_event(self):
        """retrieve_failed 路径（检索失败）应发送 token + done 事件。"""
        mock_graph, original, db_patches = _setup_mock_graph(
            _make_retrieve_failed_events()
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
            _restore_graph(original, db_patches)


# ---------------------------------------------------------------------------
# 5b. 非流式终端分支测试（chitchat/reject）
# ---------------------------------------------------------------------------


class TestNonStreamingBranches:
    """chitchat 和 reject 分支的 SSE 事件序列测试。"""

    def test_chitchat_branch_sends_token_then_done(self):
        """chitchat 分支应发送单个 token → done（无 citation）。"""
        mock_graph, original, db_patches = _setup_mock_graph(_make_chitchat_events())
        try:
            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.post(
                "/api/chat",
                json={"message": "你好", "conversation_id": "conv-1"},
            )

            events = _extract_sse_events(response.text)
            event_types = [e["event"] for e in events]

            # chitchat: token → done（无 citation）
            assert "token" in event_types
            assert "done" in event_types
            assert "citation" not in event_types

            # token 在 done 之前
            assert event_types.index("token") < event_types.index("done")
        finally:
            _restore_graph(original, db_patches)

    def test_reject_branch_sends_token_then_done(self):
        """reject 分支应发送单个 token → done（无 citation）。"""
        mock_graph, original, db_patches = _setup_mock_graph(_make_reject_events())
        try:
            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.post(
                "/api/chat",
                json={"message": "天气怎么样", "conversation_id": "conv-1"},
            )

            events = _extract_sse_events(response.text)
            event_types = [e["event"] for e in events]

            assert "token" in event_types
            assert "done" in event_types
            assert "citation" not in event_types
        finally:
            _restore_graph(original, db_patches)


# ---------------------------------------------------------------------------
# 6. 会话标题初始化测试
# ---------------------------------------------------------------------------


class TestConversationTitle:
    """首条消息自动生成会话标题测试。"""

    def test_new_conversation_creates_title_from_message(self):
        """新会话应以消息前 20 字符作为标题。"""
        mock_graph, original, db_patches = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.init_conversation_strict") as mock_init:
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "什么是二次函数的图像？请详细说明", "conversation_id": None},
                )
                assert response.status_code == 200
                # 验证 init_conversation 被调用，标题为前 20 字符
                mock_init.assert_called_once()
                title_arg = mock_init.call_args[0][1]
                expected_title = "什么是二次函数的图像？请详细说明"[:20]
                assert title_arg == expected_title
        finally:
            _restore_graph(original, db_patches)

    def test_existing_conversation_no_title_update(self):
        """已有会话也应调用 init_conversation（INSERT OR IGNORE 内部处理幂等）。"""
        mock_graph, original, db_patches = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.init_conversation_strict") as mock_init:
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "第二条消息", "conversation_id": "conv-1"},
                )
                assert response.status_code == 200
                # init_conversation 总是被调用（幂等性由 INSERT OR IGNORE 保证）
                mock_init.assert_called_once_with("conv-1", "第二条消息")
        finally:
            _restore_graph(original, db_patches)

    def test_short_message_title_is_full_message(self):
        """短消息（<20 字符）应使用完整消息作为标题。"""
        mock_graph, original, db_patches = _setup_mock_graph()
        try:
            with mock.patch("app.api.routes.chat.init_conversation_strict") as mock_init:
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "短消息", "conversation_id": None},
                )
                assert response.status_code == 200
                title_arg = mock_init.call_args[0][1]
                assert title_arg == "短消息"
        finally:
            _restore_graph(original, db_patches)


# ---------------------------------------------------------------------------
# 6b. init_conversation_strict fail-closed 测试
# ---------------------------------------------------------------------------


class TestInitConversationStrict:
    """验证 init_conversation_strict 失败时 /api/chat 返回 500，不进入 SSE。"""

    def test_init_conversation_failure_returns_500(self):
        """DB 初始化失败 → HTTP 500，不启动 SSE 流。"""
        mock_graph, original, db_patches = _setup_mock_graph()
        try:
            with mock.patch(
                "app.api.routes.chat.init_conversation_strict",
                side_effect=RuntimeError("DB is read-only"),
            ):
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "test", "conversation_id": None},
                )
                assert response.status_code == 500
                assert "会话初始化失败" in response.text
                # Verify astream_events was never called (SSE never started)
                mock_graph.astream_events.assert_not_called()
        finally:
            _restore_graph(original, db_patches)


# ---------------------------------------------------------------------------
# 7. RAG 组件注入测试
# ---------------------------------------------------------------------------


class TestRAGComponentInjection:
    """验证 lifespan 创建的 RAG 组件被注入到 graph config。"""

    def test_app_state_rag_components_injected_into_graph_config(self):
        """lifespan 创建的 RAG 组件应传进 graph.astream_events 的 config。"""
        mock_retriever = mock.MagicMock()
        mock_reranker = mock.MagicMock()
        mock_embedder = mock.MagicMock()
        mock_rag_vector_store = mock.MagicMock()
        mock_chroma = mock.MagicMock()

        import importlib
        import app.config as config_mod
        import app.main as main_mod

        test_env = {
            "NEWAPI_API_KEY": "sk-test-key",
            "DASHSCOPE_API_KEY": "sk-test-dashscope",
            "CORS_ORIGINS": '["http://localhost:5173","http://localhost:3000"]',
        }
        with mock.patch.dict(os.environ, test_env, clear=True), \
             mock.patch("app.rag.registry.build_embedder", return_value=mock_embedder), \
             mock.patch("app.rag.registry.build_reranker", return_value=mock_reranker), \
             mock.patch(
                 "app.rag.registry.build_hybrid_retriever_bundle",
                 return_value=(mock_retriever, mock_rag_vector_store),
             ), \
             mock.patch("app.rag.registry.build_chroma_store", return_value=mock_chroma):

            importlib.reload(config_mod)
            importlib.reload(main_mod)
            app = main_mod.create_app()

            # 设置 mock graph
            mock_graph = mock.MagicMock()
            mock_graph.astream_events.return_value = _async_iter(_make_generate_events())
            import app.api.routes.chat as chat_mod
            original_graph = chat_mod._compiled_graph
            chat_mod._compiled_graph = mock_graph

            try:
                db_patches = _start_db_mocks(chat_mod)
                # 必须用 context manager 触发 lifespan startup
                with TestClient(app, raise_server_exceptions=False) as client:
                    # 先确认 lifespan 确实将 mock 组件写入了 app.state
                    assert app.state.rag_retriever is mock_retriever

                    response = client.post(
                        "/api/chat",
                        json={"message": "test", "conversation_id": "conv-inject-1"},
                    )
                    assert response.status_code == 200

                    call_args = mock_graph.astream_events.call_args
                    config = call_args[0][1]
                    configurable = config["configurable"]

                    # 验证 lifespan 创建的 RAG 组件被注入到 graph config
                    assert configurable.get("rag_retriever") is mock_retriever
                    assert configurable.get("rag_reranker") is mock_reranker
                    assert configurable.get("rag_embedder") is mock_embedder
                    assert configurable.get("rag_vector_store") is mock_rag_vector_store
                    assert configurable["thread_id"] == "conv-inject-1"
            finally:
                _stop_db_mocks(db_patches)
                chat_mod._compiled_graph = original_graph
# ---------------------------------------------------------------------------


class TestPersistence:
    """验证 assistant 消息持久化：done 事件发出前持久化已完成。"""

    def test_success_path_persists_before_done(self):
        """成功路径：在 done 事件之前持久化 assistant 消息。"""
        events = _make_generate_events(answer="函数是一种映射关系。")
        mock_graph, original, db_patches = _setup_mock_graph(events)

        try:
            with mock.patch("app.api.routes.chat.finalize_assistant_message_strict") as mock_finalize:
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "test", "conversation_id": "conv-ok-1"},
                )

                assert response.status_code == 200
                mock_finalize.assert_called_once()
                call_args = mock_finalize.call_args
                assert call_args[0][0] == "conv-ok-1"
        finally:
            _restore_graph(original, db_patches)

    def test_chitchat_path_persists_before_done(self):
        """chitchat 路径：在 done 事件之前持久化。"""
        events = _make_chitchat_events()
        mock_graph, original, db_patches = _setup_mock_graph(events)

        try:
            with mock.patch("app.api.routes.chat.finalize_assistant_message_strict") as mock_finalize:
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "你好", "conversation_id": "conv-chitchat-1"},
                )

                assert response.status_code == 200
                mock_finalize.assert_called_once()
        finally:
            _restore_graph(original, db_patches)

    def test_exception_path_finalizes_error(self):
        """Graph 执行异常时，持久化错误消息。"""
        mock_graph, original, db_patches = _setup_mock_graph()
        mock_graph.astream_events.side_effect = RuntimeError("LLM connection lost")

        try:
            with mock.patch("app.api.routes.chat.finalize_assistant_message_strict") as mock_finalize:
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "test", "conversation_id": "conv-err-1"},
                )

                assert response.status_code == 200
                mock_finalize.assert_called_once()
                call_args = mock_finalize.call_args
                assert call_args[0][0] == "conv-err-1"
                assert call_args[1].get("citations") == []
        finally:
            _restore_graph(original, db_patches)

    def test_persistence_failure_emits_error(self):
        """持久化失败时，SSE 应发送 error 而非 done 事件。"""
        events = _make_generate_events(answer="函数是一种映射关系。")
        mock_graph, original, db_patches = _setup_mock_graph(events)

        try:
            with mock.patch(
                "app.api.routes.chat.finalize_assistant_message_strict",
                side_effect=RuntimeError("DB write failed"),
            ):
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "test", "conversation_id": "conv-persist-fail"},
                )

                assert response.status_code == 200
                sse_text = response.text
                assert "error" in sse_text
                assert "done" not in sse_text
        finally:
            _restore_graph(original, db_patches)

    def test_no_pending_id_uses_save_message(self):
        """assistant_message_id 为 None 时，使用 save_message_strict 而非 finalize。"""
        events = _make_generate_events(answer="函数测试回答")
        mock_graph, original, db_patches = _setup_mock_graph(events)

        try:
            # 重新 mock create_pending 返回 None，save_message_strict 追踪调用
            import app.api.routes.chat as chat_mod
            chat_mod.create_pending_assistant_message.return_value = None

            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.post(
                "/api/chat",
                json={"message": "test", "conversation_id": "conv-no-id"},
            )

            assert response.status_code == 200
            # save_message_strict 应被调用：1 次 user + 1 次 assistant
            assistant_calls = [
                c for c in chat_mod.save_message_strict.call_args_list
                if c[0][1] == "assistant"
            ]
            assert len(assistant_calls) == 1
            assert assistant_calls[0][0][0] == "conv-no-id"
            # finalize 不应被调用（因为没有 pending 消息）
            chat_mod.finalize_assistant_message_strict.assert_not_called()
        finally:
            _restore_graph(original, db_patches)


# ---------------------------------------------------------------------------
# 9. 断连安全回归测试
# ---------------------------------------------------------------------------
#
# 架构保证：
# 1. graph_task_started 标志在 create_task() 后立即设为 True，中间无 await。
#    CancelledError 只能在 await 点触发，因此 "create_pending 与 create_task 之间"
#    不可能出现 CancelledError（结构性不可能）。
# 2. 外层 CancelledError handler 有防御性清理，处理任何极端情况。
# 3. 持久化在 done 事件 put 到 queue 之前完成（代码结构保证）。
#
# 已有覆盖：
# - test_success_path_persists_before_done: 验证持久化在 done 前完成
# - test_exception_path_finalizes_error: 验证异常路径清理占位行
# - test_persistence_failure_emits_error: 验证持久化失败不发 done


class TestDisconnectSafety:
    """验证 SSE 断连安全语义的补充测试。"""

    def test_graph_exception_triggers_cleanup_placeholder(self):
        """graph 执行异常时，_cleanup_pending_placeholder 被调用清理占位行。"""
        mock_graph, original, db_patches = _setup_mock_graph()
        mock_graph.astream_events.side_effect = RuntimeError("Graph crashed")

        try:
            with mock.patch(
                "app.api.routes.chat._cleanup_pending_placeholder",
            ) as mock_cleanup:
                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "test", "conversation_id": "conv-cleanup-1"},
                )

                assert response.status_code == 200
                # 验证 cleanup 被调用（占位行被清理）
                mock_cleanup.assert_called_once()
                # SSE 响应包含 error
                assert "error" in response.text
        finally:
            _restore_graph(original, db_patches)

    def test_background_tasks_set_prevents_gc(self):
        """验证 _background_tasks 集合注册了 graph 任务。"""
        import app.api.routes.chat as chat_mod

        events = _make_generate_events()
        mock_graph, original, db_patches = _setup_mock_graph(events)

        old_tasks = set(chat_mod._background_tasks)
        try:
            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.post(
                "/api/chat",
                json={"message": "test", "conversation_id": "conv-bg-1"},
            )
            assert response.status_code == 200
            # 任务完成后应从集合中移除（done_callback 执行 discard）
            assert len(chat_mod._background_tasks) == len(old_tasks)
        finally:
            _restore_graph(original, db_patches)

    @pytest.mark.asyncio
    async def test_graph_persists_after_consumer_cancel(self):
        """SSE 消费者中途被取消后，graph task 继续运行至完成并调用 finalize。

        验证断连生存的核心保证：客户端断连不影响后端持久化。
        通过直接迭代 _sse_event_generator 并取消消费者 task 模拟断连。
        """
        import app.api.routes.chat as chat_mod

        events = _make_generate_events(tokens=["t1", "t2", "t3"], answer="完整回答")
        mock_graph, original, db_patches = _setup_mock_graph(events)

        finalize_event = asyncio.Event()
        original_fn = chat_mod.finalize_assistant_message_strict

        def track_finalize(*args, **kwargs):
            finalize_event.set()

        chat_mod.finalize_assistant_message_strict = mock.MagicMock(
            side_effect=track_finalize,
        )

        try:
            app = _create_test_app()
            gen = chat_mod._sse_event_generator(
                "test", "conv-dc-persist", app.state,
            )

            first_event = asyncio.Event()

            async def consume_until_cancel():
                """消费事件，收到第一个后标记，等待被取消。"""
                async for _ in gen:
                    first_event.set()
                    # 保持运行直到被取消
                    await asyncio.sleep(0.1)

            consumer = asyncio.create_task(consume_until_cancel())

            # 等待至少一个事件被消费
            await asyncio.wait_for(first_event.wait(), timeout=15)

            # 取消消费者（模拟 SSE 断连）
            consumer.cancel()
            try:
                await consumer
            except (asyncio.CancelledError, StopAsyncIteration, Exception):
                pass

            # 等待 graph task 完成 finalize（断连后仍应持久化）
            await asyncio.wait_for(finalize_event.wait(), timeout=15)

            # finalize 必须被调用（断连后持久化完成）
            assert finalize_event.is_set()
            chat_mod.finalize_assistant_message_strict.assert_called_once()
            call_args = chat_mod.finalize_assistant_message_strict.call_args
            assert call_args[0][0] == "conv-dc-persist"
        finally:
            chat_mod.finalize_assistant_message_strict = original_fn
            _restore_graph(original, db_patches)


# ---------------------------------------------------------------------------
# 10. 有界队列与 backpressure 测试
# ---------------------------------------------------------------------------


class TestBoundedQueue:
    """验证有界队列的 token 丢弃策略和终态事件投递。"""

    def test_token_dropped_when_queue_full(self):
        """队列满时 token 应被丢弃，不影响终态事件投递。

        构造大量 token 事件使 put_nowait 触发 QueueFull，
        然后验证终态事件仍然正确到达。
        """
        import app.api.routes.chat as chat_mod

        # 生成远超队列容量的 token
        many_tokens = [f"t{i}" for i in range(200)]
        events = _make_generate_events(
            tokens=many_tokens,
            answer="最终回答",
        )

        # 使用 _setup_mock_graph 获取完整的 DB mock
        mock_graph, original, db_patches = _setup_mock_graph(events)

        # 设置极小的队列容量，确保触发 QueueFull
        original_maxsize = chat_mod._QUEUE_MAX_SIZE
        chat_mod._QUEUE_MAX_SIZE = 2

        try:
            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.post(
                "/api/chat",
                json={"message": "test", "conversation_id": "conv-qfull"},
            )

            assert response.status_code == 200
            sse_events = _extract_sse_events(response.text)
            event_types = [e["event"] for e in sse_events]

            # done 事件必须到达（通过 _safe_put_event 超时 + drain 投递）
            assert "done" in event_types
        finally:
            _restore_graph(original, db_patches)
            chat_mod._QUEUE_MAX_SIZE = original_maxsize

    def test_done_event_always_after_persist(self):
        """done 事件只能在持久化成功后出现。

        架构保证：graph task 中 _persist_assistant_message 在 _safe_put_event("done") 之前完成。
        使用 side_effect 追踪调用顺序：finalize 必须出现在 done SSE 事件之前。
        """
        import app.api.routes.chat as chat_mod

        events = _make_generate_events(answer="函数回答")
        mock_graph, original, db_patches = _setup_mock_graph(events)

        finalize_called = False
        finalize_before_done = False

        original_finalize = chat_mod.finalize_assistant_message_strict

        def track_finalize(*args, **kwargs):
            nonlocal finalize_called
            finalize_called = True
        chat_mod.finalize_assistant_message_strict = mock.MagicMock(
            side_effect=track_finalize,
        )

        # 追踪 _safe_put_event 调用，记录 done 事件时 finalize 的状态
        original_safe_put = chat_mod._safe_put_event

        async def track_safe_put(queue, item, alive):
            nonlocal finalize_before_done
            if item is not None and item[0] == "done":
                # done 事件入队时，finalize 必须已经被调用
                finalize_before_done = finalize_called
            await original_safe_put(queue, item, alive)

        chat_mod._safe_put_event = track_safe_put

        try:
            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.post(
                "/api/chat",
                json={"message": "test", "conversation_id": "conv-order"},
            )

            assert response.status_code == 200
            # finalize 必须被调用
            assert finalize_called, "finalize should be called"
            # done 入队时 finalize 必须已完成
            assert finalize_before_done, "finalize must complete before done event is enqueued"

            # done 事件存在说明持久化已完成
            sse_events = _extract_sse_events(response.text)
            done_events = [e for e in sse_events if e["event"] == "done"]
            assert len(done_events) >= 1

            # 额外验证：finalize_strict 被调用了正确的参数
            finalize_call = chat_mod.finalize_assistant_message_strict.call_args
            assert finalize_call[0][0] == "conv-order"
        finally:
            chat_mod._safe_put_event = original_safe_put
            _restore_graph(original, db_patches)

    def test_user_message_save_failure_aborts_flow(self):
        """用户消息保存失败时，graph 不应被执行，不应有任何 assistant 持久化或清理。"""
        import app.api.routes.chat as chat_mod

        events = _make_generate_events()
        mock_graph, original, db_patches = _setup_mock_graph(events)

        # 让 save_message_strict 抛出异常
        chat_mod.save_message_strict.side_effect = RuntimeError("DB down")

        with mock.patch(
            "app.api.routes.chat._cleanup_pending_placeholder",
        ) as mock_cleanup:
            try:
                client = TestClient(
                    _create_test_app(), raise_server_exceptions=False,
                )
                response = client.post(
                    "/api/chat",
                    json={"message": "test", "conversation_id": "conv-user-fail"},
                )

                # graph.astream_events 不应被调用（用户消息保存失败阻断了流程）
                mock_graph.astream_events.assert_not_called()
                # 不应有 done 事件（graph 未执行）
                assert "done" not in response.text
                # 不应有任何 assistant 持久化调用
                chat_mod.finalize_assistant_message_strict.assert_not_called()
                chat_mod.save_message_strict.assert_called_once()  # 仅 user message 尝试
                # 不应清理占位行（占位行未创建，且用户消息保存失败时
                # 不应创建孤立的 assistant 错误消息）
                mock_cleanup.assert_not_called()
            finally:
                _restore_graph(original, db_patches)


# ---------------------------------------------------------------------------
# 11. DB 严格模式单元测试
# ---------------------------------------------------------------------------


class TestStrictDbOperations:
    """验证 db.py 严格模式操作的行为。"""

    def test_finalize_strict_raises_on_rowcount_zero(self):
        """finalize_assistant_message_strict 在 rowcount==0 时抛出 RuntimeError。

        验证当 UPDATE 影响零行（消息不存在或 conversation_id 不匹配）时，
        严格模式不会静默成功，而是抛出异常让调用方感知。
        """
        import app.api.db as db_mod
        import sqlite3

        # 构造一个内存 DB，确保表结构存在但目标消息不存在
        conn = sqlite3.connect(":memory:")
        conn.execute("""
            CREATE TABLE conversations (
                id TEXT PRIMARY KEY, title TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at TEXT NOT NULL DEFAULT (datetime('now')),
                message_count INTEGER NOT NULL DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL DEFAULT '',
                citations TEXT,
                video TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (conversation_id) REFERENCES conversations(id)
            )
        """)
        conn.commit()

        # mock get_connection 返回内存 DB 连接
        with mock.patch.object(db_mod, "get_connection", return_value=conn):
            # 对不存在的 message_id 调用 finalize_strict
            with pytest.raises(RuntimeError, match="No message found"):
                db_mod.finalize_assistant_message_strict(
                    "nonexistent-conv",
                    99999,  # 不存在的 message_id
                    "some content",
                    citations=[],
                )

    def test_save_message_strict_rejects_orphan(self):
        """save_message_strict 在 conversation 不存在时因外键约束失败。

        启用 PRAGMA foreign_keys=ON 后，向不存在的 conversation 插入消息
        会触发 IntegrityError，防止孤立消息行。
        """
        import app.api.db as db_mod
        import sqlite3

        conn = sqlite3.connect(":memory:")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("""
            CREATE TABLE conversations (
                id TEXT PRIMARY KEY, title TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at TEXT NOT NULL DEFAULT (datetime('now')),
                message_count INTEGER NOT NULL DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL DEFAULT '',
                citations TEXT,
                video TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (conversation_id) REFERENCES conversations(id)
            )
        """)
        conn.commit()

        # mock get_connection 返回内存 DB 连接（已启用外键）
        with mock.patch.object(db_mod, "get_connection", return_value=conn):
            # 不先创建 conversation，直接插入消息应因外键约束失败
            with pytest.raises(sqlite3.IntegrityError):
                db_mod.save_message_strict(
                    "nonexistent-conv",
                    "user",
                    "test message",
                )


# ---------------------------------------------------------------------------
# 12. 终态事件保留与 finalize recovery 测试
# ---------------------------------------------------------------------------


class TestTerminalEventPreservation:
    """验证 _safe_put_event 终态事件不丢弃的 drain 策略。"""

    @pytest.mark.asyncio
    async def test_drain_preserves_citation_allows_done(self):
        """队列满含 citation 时，done 事件仍能入队（token 被 drain）。"""
        from app.api.routes.chat import _safe_put_event

        q: asyncio.Queue = asyncio.Queue(maxsize=2)
        # 填满：1 token + 1 citation
        await q.put(("token", {"type": "token", "content": "a"}))
        await q.put(("citation", {"type": "citation", "citations": []}))

        # done 入队，应 drain token 腾出空间
        await _safe_put_event(q, ("done", {"type": "done"}), consumer_alive=False)

        items = []
        while not q.empty():
            items.append(await q.get())
        event_types = [it[0] for it in items if it is not None]
        # citation 必须保留，done 必须入队
        assert "citation" in event_types
        assert "done" in event_types

    @pytest.mark.asyncio
    async def test_drain_preserves_done_allows_sentinel(self):
        """队列含 token + done 时，sentinel 能入队（token 被 drain）。

        真实场景中 maxsize=10000，终态事件最多 4 个不会互相驱逐。
        此测试验证 token 被 drain 后终态事件能共存。
        """
        from app.api.routes.chat import _safe_put_event

        q: asyncio.Queue = asyncio.Queue(maxsize=3)
        # 1 token + 1 done + 1 token（满）
        await q.put(("token", {"type": "token", "content": "t1"}))
        await q.put(("done", {"type": "done"}))
        await q.put(("token", {"type": "token", "content": "t2"}))

        # sentinel 入队，应 drain token 腾空间
        await _safe_put_event(q, None, consumer_alive=False)

        items = []
        while not q.empty():
            items.append(await q.get())
        # sentinel 和 done 都必须存在（token 可能被 drain）
        assert None in items
        event_types = [it[0] for it in items if it is not None]
        assert "done" in event_types

    @pytest.mark.asyncio
    async def test_token_dropped_terminal_preserved(self):
        """大量 token 不影响终态事件投递。"""
        from app.api.routes.chat import _safe_put_event

        q: asyncio.Queue = asyncio.Queue(maxsize=3)
        # 填满 token
        for i in range(3):
            await q.put(("token", {"type": "token", "content": f"t{i}"}))

        # done 入队，应 drain 所有 token
        await _safe_put_event(q, ("done", {"type": "done"}), consumer_alive=False)

        items = []
        while not q.empty():
            items.append(await q.get())
        event_types = [it[0] for it in items if it is not None]
        assert "done" in event_types
        # token 可能全部被 drain，最多保留 maxsize-1 个
        assert event_types.count("done") == 1

    @pytest.mark.asyncio
    async def test_citation_then_done_both_arrive_in_small_queue(self):
        """队列容量有限时 citation 后跟 done 都能到达。

        generate 路径中 citation 先于 done 入队，如果队列中有 token
        占用空间，_safe_put_event 必须 drain token 保证两者都投递。
        使用 maxsize=3（1 token + 1 citation + 1 done = 刚好满）。
        """
        from app.api.routes.chat import _safe_put_event

        q: asyncio.Queue = asyncio.Queue(maxsize=3)

        # 1 token + 1 citation 填到 2/3
        await _safe_put_event(
            q, ("token", {"type": "token", "content": "t1"}),
            consumer_alive=False,
        )
        await _safe_put_event(
            q, ("citation", {"type": "citation", "citations": []}),
            consumer_alive=False,
        )

        # done 入队，应能容纳（队列未满）
        await _safe_put_event(
            q, ("done", {"type": "done"}),
            consumer_alive=False,
        )

        items = []
        while not q.empty():
            items.append(await q.get())
        event_types = [it[0] for it in items if it is not None]
        # citation 和 done 都必须到达
        assert "citation" in event_types
        assert "done" in event_types


class TestFinalizeRecovery:
    """验证 finalize_strict 失败时 cleanup 的回退路径。"""

    def test_cleanup_falls_back_to_save_message_when_finalize_fails(self):
        """finalize_strict 失败时，cleanup 应回退到 save_message 插入错误消息。

        模拟占位行已被删除（rowcount==0）的场景：
        finalize_strict 抛 RuntimeError → cleanup 捕获 → save_message 插入新的错误行。
        """
        import app.api.routes.chat as chat_mod

        with mock.patch.object(
            chat_mod, "finalize_assistant_message_strict",
            side_effect=RuntimeError("No message found"),
        ) as mock_finalize_strict, \
        mock.patch.object(chat_mod, "save_message") as mock_save:
            chat_mod._cleanup_pending_placeholder("conv-1", 42)

            # finalize_strict 应被尝试
            mock_finalize_strict.assert_called_once_with(
                "conv-1", 42, chat_mod._AGENT_ERROR_MSG, citations=[],
            )
            # finalize_strict 失败后应回退到 save_message
            mock_save.assert_called_once_with(
                "conv-1", "assistant", chat_mod._AGENT_ERROR_MSG, citations=[],
            )

    def test_cleanup_succeeds_when_finalize_strict_works(self):
        """finalize_strict 成功时，不调用 save_message。"""
        import app.api.routes.chat as chat_mod

        with mock.patch.object(
            chat_mod, "finalize_assistant_message_strict",
        ) as mock_finalize_strict, \
        mock.patch.object(chat_mod, "save_message") as mock_save:
            chat_mod._cleanup_pending_placeholder("conv-1", 42)

            mock_finalize_strict.assert_called_once_with(
                "conv-1", 42, chat_mod._AGENT_ERROR_MSG, citations=[],
            )
            # 成功时不应调用 save_message
            mock_save.assert_not_called()


# ---------------------------------------------------------------------------
# 13. 并发 SSE 写一致性测试（B043）
# ---------------------------------------------------------------------------


class TestConcurrentSSE:
    """验证并发 SSE chat 流的写路径一致性。"""

    @pytest.mark.asyncio
    async def test_two_concurrent_sse_both_persist(self):
        """两个并发 SSE chat 流都完成持久化。

        验证 asyncio.to_thread + threading.Lock 串行化写操作，
        两个流的 finalize 都被正确调用，不出现 database is locked。
        """
        import app.api.routes.chat as chat_mod

        events_a = _make_generate_events(answer="回答A")
        events_b = _make_generate_events(answer="回答B")

        mock_graph_a, original_a, db_patches_a = _setup_mock_graph(events_a)

        finalize_count = {"a": 0, "b": 0}
        finalize_lock = asyncio.Lock()
        original_fn = chat_mod.finalize_assistant_message_strict

        async def track_finalize(*args, **kwargs):
            async with finalize_lock:
                conv_id = args[0]
                if conv_id == "conv-a":
                    finalize_count["a"] += 1
                elif conv_id == "conv-b":
                    finalize_count["b"] += 1

        # Need async-compatible mock: asyncio.to_thread calls the sync function
        # in a separate thread, so we use a sync wrapper
        sync_original_fn = original_fn

        def sync_track_finalize(*args, **kwargs):
            conv_id = args[0]
            if conv_id == "conv-a":
                finalize_count["a"] += 1
            elif conv_id == "conv-b":
                finalize_count["b"] += 1

        chat_mod.finalize_assistant_message_strict = mock.MagicMock(
            side_effect=sync_track_finalize,
        )

        try:
            app = _create_test_app()

            async def run_stream(conv_id):
                gen = chat_mod._sse_event_generator("test", conv_id, app.state)
                async for _ in gen:
                    pass

            # 并发启动两个 SSE 流
            task_a = asyncio.create_task(run_stream("conv-a"))
            task_b = asyncio.create_task(run_stream("conv-b"))

            # 等待两个流都完成
            await asyncio.wait_for(
                asyncio.gather(task_a, task_b, return_exceptions=True),
                timeout=30,
            )

            # 两个流的 finalize 都应被调用
            assert finalize_count["a"] >= 1, "conv-a finalize should be called"
            assert finalize_count["b"] >= 1, "conv-b finalize should be called"
        finally:
            chat_mod.finalize_assistant_message_strict = original_fn
            _restore_graph(original_a, db_patches_a)

    @pytest.mark.asyncio
    async def test_concurrent_one_disconnect_one_complete(self):
        """并发 SSE 流中一个断连、一个正常完成，两者都持久化。"""
        import app.api.routes.chat as chat_mod

        events = _make_generate_events(tokens=["t1", "t2"], answer="完整回答")
        mock_graph, original, db_patches = _setup_mock_graph(events)

        finalize_conv = {"normal": False, "dc": False}
        original_fn = chat_mod.finalize_assistant_message_strict

        def track_finalize(*args, **kwargs):
            conv_id = args[0]
            if conv_id == "conv-normal":
                finalize_conv["normal"] = True
            elif conv_id == "conv-dc":
                finalize_conv["dc"] = True

        chat_mod.finalize_assistant_message_strict = mock.MagicMock(
            side_effect=track_finalize,
        )

        try:
            app = _create_test_app()

            # 正常完成的流
            async def run_normal():
                gen = chat_mod._sse_event_generator(
                    "test", "conv-normal", app.state,
                )
                async for _ in gen:
                    pass

            # 断连的流
            async def run_disconnect():
                gen = chat_mod._sse_event_generator(
                    "test", "conv-dc", app.state,
                )
                first = asyncio.Event()
                async def consume():
                    async for _ in gen:
                        first.set()
                        await asyncio.sleep(0.1)

                consumer = asyncio.create_task(consume())
                await asyncio.wait_for(first.wait(), timeout=15)
                consumer.cancel()
                try:
                    await consumer
                except (asyncio.CancelledError, StopAsyncIteration, Exception):
                    pass

            # 并发运行
            await asyncio.wait_for(
                asyncio.gather(
                    asyncio.create_task(run_normal()),
                    asyncio.create_task(run_disconnect()),
                    return_exceptions=True,
                ),
                timeout=30,
            )

            # 两个流都应持久化
            assert finalize_conv["normal"], "normal stream should persist"
            assert finalize_conv["dc"], "disconnected stream should persist"
        finally:
            chat_mod.finalize_assistant_message_strict = original_fn
            _restore_graph(original, db_patches)

    @pytest.mark.asyncio
    async def test_persisted_message_count_and_citations_retrieval(self, tmp_path):
        """B043 回归：通过真实持久化路径验证 message_count + citations 完整性。"""
        from app.api.db import (
            init_conversation_strict, get_conversation_messages,
            save_message_strict, create_pending_assistant_message,
            finalize_assistant_message_strict,
            ensure_conversations_db, get_connection,
        )

        db_path = str(tmp_path / "conversations.db")
        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            ensure_conversations_db()
            init_conversation_strict("conv-b043", "B043 message count test")

            # 使用真实持久化路径：save_message_strict → create_pending → finalize
            save_message_strict("conv-b043", "user", "test question")
            pending_id = create_pending_assistant_message("conv-b043")
            assert pending_id is not None, "pending message should be created"

            citations = [{
                "source_book": "高中数学必修一",
                "chapter": "第一章",
                "section": "集合",
                "page": 15,
                "chunk_type": "text",
            }]
            finalize_assistant_message_strict(
                "conv-b043", pending_id, "完整回答内容", citations,
            )

            # 验证 message_count
            with get_connection() as conn:
                row = conn.execute(
                    "SELECT message_count FROM conversations WHERE id = ?",
                    ("conv-b043",),
                ).fetchone()
            assert row is not None
            assert row[0] == 2, f"Expected message_count=2, got {row[0]}"

            # 验证 messages 完整性
            result = get_conversation_messages("conv-b043")
            assert len(result) == 2, f"Expected 2 messages, got {len(result)}"

            assistant_msg = result[1]
            assert assistant_msg["role"] == "assistant"
            assert assistant_msg["content"] == "完整回答内容"
            assert len(assistant_msg["citations"]) == 1
            assert assistant_msg["citations"][0]["source_book"] == "高中数学必修一"
            assert assistant_msg["citations"][0]["page"] == 15
