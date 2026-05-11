"""
Conversations API 测试。

CONTRACT-002: 会话管理接口

测试覆盖：
  1. GET /api/conversations 返回 {"conversations": [...]} 格式，按 updated_at 降序
  2. GET /api/conversations/{id}/messages 返回 {"messages": [...]} 包含完整消息历史
  3. DELETE /api/conversations/{id} 删除会话
  4. 空会话列表
  5. 不存在的会话返回 404
  6. 消息包含 role: user/assistant、content、created_at
  7. assistant 消息包含 citations
  8. 会话列表包含 message_count
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
from unittest import mock

import pytest
from fastapi.testclient import TestClient

# 确保 backend 目录在路径中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class _MockAIMessageChunk:
    """模拟 LangChain AIMessageChunk 对象（供 astream_events mock 使用）。"""
    def __init__(self, content: str):
        self.content = content


# ---------------------------------------------------------------------------
# Helper: 创建测试 app 和 mock 环境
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


def _create_test_db(tmp_path):
    """创建测试用的 conversations.db 和 messages 表，返回数据库路径。"""
    db_path = str(tmp_path / "conversations.db")
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now')),
            message_count INTEGER NOT NULL DEFAULT 0
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL DEFAULT '',
            citations TEXT,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (conversation_id) REFERENCES conversations(id)
        )
    """)
    conn.commit()
    conn.close()
    return db_path


def _insert_conversation(db_path, conv_id, title, created_at, updated_at, message_count=1):
    """向 conversations.db 插入一条会话记录。"""
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO conversations (id, title, created_at, updated_at, message_count) VALUES (?, ?, ?, ?, ?)",
        (conv_id, title, created_at, updated_at, message_count),
    )
    conn.commit()
    conn.close()


def _insert_message(db_path, conversation_id, role, content, created_at, citations=None):
    """向 messages 表插入一条消息记录。"""
    conn = sqlite3.connect(db_path)
    citations_json = json.dumps(citations) if citations else None
    conn.execute(
        "INSERT INTO messages (conversation_id, role, content, citations, created_at) VALUES (?, ?, ?, ?, ?)",
        (conversation_id, role, content, citations_json, created_at),
    )
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# 1. 会话列表查询测试
# ---------------------------------------------------------------------------


class TestListConversations:
    """GET /api/conversations 会话列表查询测试。"""

    def test_returns_empty_list_when_no_conversations(self, tmp_path):
        """没有会话时应返回 {"conversations": []} 格式。"""
        db_path = _create_test_db(tmp_path)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):

            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.get("/api/conversations")

            assert response.status_code == 200
            data = response.json()
            assert "conversations" in data
            assert isinstance(data["conversations"], list)
            assert len(data["conversations"]) == 0

    def test_returns_conversations_ordered_by_updated_at_desc(self, tmp_path):
        """会话列表应按 updated_at 降序排列。"""
        db_path = _create_test_db(tmp_path)
        _insert_conversation(db_path, "conv-1", "会话一", "2024-01-01T00:00:00", "2024-01-01T10:00:00")
        _insert_conversation(db_path, "conv-2", "会话二", "2024-01-01T00:00:00", "2024-01-02T10:00:00")
        _insert_conversation(db_path, "conv-3", "会话三", "2024-01-01T00:00:00", "2024-01-01T15:00:00")

        with mock.patch("app.api.db.get_db_path", return_value=db_path):

            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.get("/api/conversations")

            assert response.status_code == 200
            data = response.json()
            convs = data["conversations"]
            assert len(convs) == 3
            # conv-2 (Jan 2) > conv-3 (Jan 1 15:00) > conv-1 (Jan 1 10:00)
            assert convs[0]["id"] == "conv-2"
            assert convs[1]["id"] == "conv-3"
            assert convs[2]["id"] == "conv-1"

    def test_conversation_list_has_required_fields(self, tmp_path):
        """每个会话应包含 id, title, created_at, updated_at, message_count 字段。"""
        db_path = _create_test_db(tmp_path)
        _insert_conversation(db_path, "conv-1", "测试标题", "2024-01-01T00:00:00", "2024-01-01T10:00:00", 5)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):

            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.get("/api/conversations")

            assert response.status_code == 200
            data = response.json()
            convs = data["conversations"]
            assert len(convs) == 1
            conv = convs[0]
            assert conv["id"] == "conv-1"
            assert conv["title"] == "测试标题"
            assert "created_at" in conv
            assert "updated_at" in conv
            assert conv["message_count"] == 5

    def test_response_wrapped_in_conversations_key(self, tmp_path):
        """响应应该被 {"conversations": [...]} 包裹。"""
        db_path = _create_test_db(tmp_path)
        _insert_conversation(db_path, "conv-1", "测试", "2024-01-01T00:00:00", "2024-01-01T10:00:00")

        with mock.patch("app.api.db.get_db_path", return_value=db_path):

            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.get("/api/conversations")

            data = response.json()
            assert "conversations" in data
            assert isinstance(data["conversations"], list)


# ---------------------------------------------------------------------------
# 2. 会话消息查询测试
# ---------------------------------------------------------------------------


class TestGetConversationMessages:
    """GET /api/conversations/{id}/messages 会话消息查询测试。"""

    def test_returns_messages_from_messages_table(self, tmp_path):
        """消息历史应从独立的 messages 表读取。"""
        db_path = _create_test_db(tmp_path)
        _insert_conversation(db_path, "conv-1", "测试标题", "2024-01-01T00:00:00", "2024-01-01T10:00:00", 2)
        _insert_message(db_path, "conv-1", "user", "什么是函数？", "2024-01-01T10:01:00")
        _insert_message(db_path, "conv-1", "assistant", "函数是一种映射关系。", "2024-01-01T10:01:05")

        with mock.patch("app.api.db.get_db_path", return_value=db_path):

            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.get("/api/conversations/conv-1/messages")

            assert response.status_code == 200
            data = response.json()
            assert "messages" in data
            assert isinstance(data["messages"], list)
            assert len(data["messages"]) == 2

    def test_returns_404_for_nonexistent_conversation(self, tmp_path):
        """查询不存在的会话消息应返回 404。"""
        db_path = _create_test_db(tmp_path)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):

            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.get("/api/conversations/nonexistent-id/messages")

            assert response.status_code == 404

    def test_messages_have_user_and_assistant_roles(self, tmp_path):
        """消息列表中应包含 user 和 assistant 角色。"""
        db_path = _create_test_db(tmp_path)
        _insert_conversation(db_path, "conv-1", "测试", "2024-01-01T00:00:00", "2024-01-01T10:00:00", 2)
        _insert_message(db_path, "conv-1", "user", "什么是函数？", "2024-01-01T10:01:00")
        _insert_message(db_path, "conv-1", "assistant", "函数是一种映射关系。", "2024-01-01T10:01:05")

        with mock.patch("app.api.db.get_db_path", return_value=db_path):

            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.get("/api/conversations/conv-1/messages")

            assert response.status_code == 200
            data = response.json()
            messages = data["messages"]
            assert messages[0]["role"] == "user"
            assert messages[0]["content"] == "什么是函数？"
            assert messages[1]["role"] == "assistant"
            assert messages[1]["content"] == "函数是一种映射关系。"

    def test_messages_have_created_at(self, tmp_path):
        """每条消息应包含 created_at 字段。"""
        db_path = _create_test_db(tmp_path)
        _insert_conversation(db_path, "conv-1", "测试", "2024-01-01T00:00:00", "2024-01-01T10:00:00", 1)
        _insert_message(db_path, "conv-1", "user", "问题", "2024-01-01T10:01:00")

        with mock.patch("app.api.db.get_db_path", return_value=db_path):

            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.get("/api/conversations/conv-1/messages")

            assert response.status_code == 200
            data = response.json()
            assert "created_at" in data["messages"][0]
            assert data["messages"][0]["created_at"] == "2024-01-01T10:01:00"

    def test_assistant_messages_include_citations(self, tmp_path):
        """assistant 消息应包含 citations 字段。"""
        db_path = _create_test_db(tmp_path)
        _insert_conversation(db_path, "conv-1", "测试", "2024-01-01T00:00:00", "2024-01-01T10:00:00", 2)
        _insert_message(db_path, "conv-1", "user", "什么是函数？", "2024-01-01T10:01:00")
        citations = [
            {
                "source_book": "高中数学（必修一）",
                "chapter": "第三章 函数",
                "section": "3.1 函数的概念",
                "page": 45,
                "chunk_type": "text",
                "preview": "函数是一种特殊的映射...",
            }
        ]
        _insert_message(
            db_path, "conv-1", "assistant",
            "函数是一种映射关系。", "2024-01-01T10:01:05",
            citations=citations,
        )

        with mock.patch("app.api.db.get_db_path", return_value=db_path):

            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.get("/api/conversations/conv-1/messages")

            assert response.status_code == 200
            data = response.json()
            messages = data["messages"]
            # assistant 消息应包含 citations
            assistant_msgs = [m for m in messages if m["role"] == "assistant"]
            assert len(assistant_msgs) == 1
            assert "citations" in assistant_msgs[0]
            assert isinstance(assistant_msgs[0]["citations"], list)
            assert len(assistant_msgs[0]["citations"]) == 1
            assert assistant_msgs[0]["citations"][0]["source_book"] == "高中数学（必修一）"

    def test_conversation_with_no_messages_returns_empty_list(self, tmp_path):
        """会话存在但没有消息时返回空消息列表。"""
        db_path = _create_test_db(tmp_path)
        _insert_conversation(db_path, "conv-1", "测试", "2024-01-01T00:00:00", "2024-01-01T10:00:00", 0)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):

            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.get("/api/conversations/conv-1/messages")

            assert response.status_code == 200
            data = response.json()
            assert data["messages"] == []

    def test_response_wrapped_in_messages_key(self, tmp_path):
        """响应应该被 {"messages": [...]} 包裹。"""
        db_path = _create_test_db(tmp_path)
        _insert_conversation(db_path, "conv-1", "测试", "2024-01-01T00:00:00", "2024-01-01T10:00:00", 1)
        _insert_message(db_path, "conv-1", "user", "问题", "2024-01-01T10:01:00")

        with mock.patch("app.api.db.get_db_path", return_value=db_path):

            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.get("/api/conversations/conv-1/messages")

            data = response.json()
            assert "messages" in data
            assert isinstance(data["messages"], list)


# ---------------------------------------------------------------------------
# 3. 删除会话测试
# ---------------------------------------------------------------------------


class TestDeleteConversation:
    """DELETE /api/conversations/{id} 删除会话测试。"""

    def test_delete_existing_conversation(self, tmp_path):
        """删除存在的会话应返回成功。"""
        db_path = _create_test_db(tmp_path)
        _insert_conversation(db_path, "conv-1", "测试", "2024-01-01T00:00:00", "2024-01-01T10:00:00")
        _insert_message(db_path, "conv-1", "user", "问题", "2024-01-01T10:01:00")

        with mock.patch("app.api.db.get_db_path", return_value=db_path):

            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.delete("/api/conversations/conv-1")

            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "deleted"

            # 验证数据库中会话已删除
            conn = sqlite3.connect(db_path)
            cursor = conn.execute("SELECT id FROM conversations WHERE id = ?", ("conv-1",))
            assert cursor.fetchone() is None
            # 验证消息也已删除
            cursor = conn.execute("SELECT id FROM messages WHERE conversation_id = ?", ("conv-1",))
            assert cursor.fetchone() is None
            conn.close()

    def test_delete_nonexistent_conversation_returns_404(self, tmp_path):
        """删除不存在的会话应返回 404。"""
        db_path = _create_test_db(tmp_path)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):

            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.delete("/api/conversations/nonexistent-id")

            assert response.status_code == 404

    def test_delete_cascades_to_messages(self, tmp_path):
        """删除会话时关联的消息也应被删除。"""
        db_path = _create_test_db(tmp_path)
        _insert_conversation(db_path, "conv-1", "测试", "2024-01-01T00:00:00", "2024-01-01T10:00:00")
        _insert_message(db_path, "conv-1", "user", "问题1", "2024-01-01T10:01:00")
        _insert_message(db_path, "conv-1", "assistant", "回答1", "2024-01-01T10:01:05")

        with mock.patch("app.api.db.get_db_path", return_value=db_path):

            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.delete("/api/conversations/conv-1")

            assert response.status_code == 200

            # 验证消息也被删除
            conn = sqlite3.connect(db_path)
            cursor = conn.execute("SELECT id FROM messages WHERE conversation_id = ?", ("conv-1",))
            assert cursor.fetchone() is None
            conn.close()


# ---------------------------------------------------------------------------
# 4. 数据库异常测试
# ---------------------------------------------------------------------------


class TestDatabaseFailure:
    """数据库异常时的错误处理测试。"""

    def test_list_conversations_returns_500_on_db_error(self, tmp_path):
        """数据库不可用时列表查询应返回 500。"""
        with mock.patch(
            "app.api.db.get_db_path",
            side_effect=RuntimeError("DB connection failed"),
        ):

            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.get("/api/conversations")

            assert response.status_code == 500

    def test_get_messages_returns_500_on_db_error(self, tmp_path):
        """数据库不可用时消息查询应返回 500。"""
        with mock.patch(
            "app.api.db.get_db_path",
            side_effect=RuntimeError("DB connection failed"),
        ):

            client = TestClient(_create_test_app(), raise_server_exceptions=False)
            response = client.get("/api/conversations/conv-1/messages")

            assert response.status_code == 500


# ---------------------------------------------------------------------------
# 5. 写读同步测试
# ---------------------------------------------------------------------------


class TestWriteReadSync:
    """验证 chat 写路径与会话列表/消息读取的同步性。"""

    def test_chat_updates_conversation_metadata(self, tmp_path):
        """chat 写路径应更新会话的 updated_at 和 message_count。"""
        db_path = _create_test_db(tmp_path)
        _insert_conversation(db_path, "conv-1", "测试", "2024-01-01T00:00:00", "2024-01-01T10:00:00", 0)

        # Mock graph with astream_events（generate 分支）
        async def _mock_events():
            yield {
                "event": "on_chat_model_stream",
                "name": "ChatOpenAI",
                "data": {"chunk": _MockAIMessageChunk("函数是一种映射关系。")},
                "tags": [], "metadata": {}, "run_id": "mock-run-id",
            }
            yield {
                "event": "on_chain_end",
                "name": "generate",
                "data": {"output": {
                    "messages": [],
                    "answer": "函数是一种映射关系。",
                    "citations": [],
                    "rewritten_query": "函数的定义",
                }},
                "tags": [], "metadata": {}, "run_id": "mock-run-id",
            }

        mock_graph = mock.MagicMock()
        mock_graph.astream_events.return_value = _mock_events()

        import app.api.routes.chat as chat_mod
        original = chat_mod._compiled_graph
        chat_mod._compiled_graph = mock_graph

        try:
            with mock.patch("app.api.db.settings") as mock_settings:
                mock_settings.CONVERSATIONS_DB = db_path

                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "什么是函数？", "conversation_id": "conv-1"},
                )
                assert response.status_code == 200

            # 验证 conversations 表的 updated_at 和 message_count 已更新
            conn = sqlite3.connect(db_path)
            cursor = conn.execute(
                "SELECT message_count FROM conversations WHERE id = ?",
                ("conv-1",),
            )
            row = cursor.fetchone()
            conn.close()
            assert row is not None
            # 应有 2 条消息写入（user + assistant）
            assert row[0] == 2
        finally:
            chat_mod._compiled_graph = original

    def test_chat_writes_messages_to_messages_table(self, tmp_path):
        """chat 写路径应将消息写入 messages 表。"""
        db_path = _create_test_db(tmp_path)
        _insert_conversation(db_path, "conv-1", "测试", "2024-01-01T00:00:00", "2024-01-01T10:00:00", 0)

        # 构建 generate 分支的 astream_events 事件序列
        async def _mock_events():
            # token 事件
            yield {
                "event": "on_chat_model_stream",
                "name": "ChatOpenAI",
                "data": {"chunk": _MockAIMessageChunk("函数是一种映射关系。")},
                "tags": [],
                "metadata": {},
                "run_id": "mock-run-id",
            }
            # on_chain_end: generate 节点完成
            yield {
                "event": "on_chain_end",
                "name": "generate",
                "data": {"output": {
                    "messages": [],
                    "answer": "函数是一种映射关系。",
                    "citations": [{"source_book": "test", "page": 1}],
                    "rewritten_query": "函数的定义",
                }},
                "tags": [],
                "metadata": {},
                "run_id": "mock-run-id",
            }

        mock_graph = mock.MagicMock()
        mock_graph.astream_events.return_value = _mock_events()

        import app.api.routes.chat as chat_mod
        original = chat_mod._compiled_graph
        chat_mod._compiled_graph = mock_graph

        try:
            with mock.patch("app.api.db.settings") as mock_settings:
                mock_settings.CONVERSATIONS_DB = db_path

                client = TestClient(_create_test_app(), raise_server_exceptions=False)
                response = client.post(
                    "/api/chat",
                    json={"message": "什么是函数？", "conversation_id": "conv-1"},
                )
                assert response.status_code == 200

            # 验证 messages 表有记录
            conn = sqlite3.connect(db_path)
            cursor = conn.execute(
                "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id",
                ("conv-1",),
            )
            rows = cursor.fetchall()
            conn.close()

            assert len(rows) == 2
            assert rows[0][0] == "user"
            assert rows[0][1] == "什么是函数？"
            assert rows[1][0] == "assistant"
            assert rows[1][1] == "函数是一种映射关系。"
        finally:
            chat_mod._compiled_graph = original
