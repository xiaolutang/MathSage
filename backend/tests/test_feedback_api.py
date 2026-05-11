"""
Feedback API 测试。

CONTRACT-005: 用户反馈接口

测试覆盖：
  1. 正常：POST positive 反馈存储成功，GET 返回正确
  2. 边界：同一消息第二次 POST 不同 rating，更新为最新值（upsert）
  3. 边界：GET 尚未反馈的消息返回 200 + 完整 null payload
  4. 异常：POST 无效 rating（如 'neutral'）返回 422
  5. 异常：POST 到不存在的 conversation_id 返回 404
  6. 异常：GET 不存在的 conversation_id 返回 404
  7. 异常：GET 不存在的 message_id 返回 404
  8. 验证：GET /api/conversations/{id}/messages 返回每条消息的 id 字段
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from unittest import mock

import pytest
from fastapi.testclient import TestClient

# 确保 backend 目录在路径中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ---------------------------------------------------------------------------
# Helper: 创建测试 app 和数据库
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
    """创建测试用的 conversations.db（含 conversations, messages, feedback 表），返回数据库路径。"""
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
    conn.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL,
            message_id INTEGER NOT NULL,
            rating TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (conversation_id) REFERENCES conversations(id),
            FOREIGN KEY (message_id) REFERENCES messages(id),
            UNIQUE(conversation_id, message_id)
        )
    """)
    conn.commit()
    conn.close()
    return db_path


def _insert_conversation(db_path, conv_id, title="测试", message_count=2):
    """向 conversations 表插入一条会话记录。"""
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO conversations (id, title, message_count) VALUES (?, ?, ?)",
        (conv_id, title, message_count),
    )
    conn.commit()
    conn.close()


def _insert_message(db_path, conversation_id, role, content):
    """向 messages 表插入一条消息记录，返回 message_id。"""
    conn = sqlite3.connect(db_path)
    cursor = conn.execute(
        "INSERT INTO messages (conversation_id, role, content) VALUES (?, ?, ?)",
        (conversation_id, role, content),
    )
    msg_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return msg_id


# ---------------------------------------------------------------------------
# 1. 正常流程测试
# ---------------------------------------------------------------------------


class TestSubmitFeedback:
    """POST /api/conversations/{conv_id}/messages/{msg_id}/feedback 正常流程。"""

    def test_post_positive_feedback_stored(self, tmp_path):
        """POST positive 反馈存储成功，GET 返回正确。"""
        db_path = _create_test_db(tmp_path)
        _insert_conversation(db_path, "conv-1")
        msg_id = _insert_message(db_path, "conv-1", "assistant", "回答内容")

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            client = TestClient(_create_test_app(), raise_server_exceptions=False)

            # POST positive feedback
            response = client.post(
                f"/api/conversations/conv-1/messages/{msg_id}/feedback",
                json={"rating": "positive"},
            )
            assert response.status_code == 200
            data = response.json()
            assert data["rating"] == "positive"
            assert data["conversation_id"] == "conv-1"
            assert data["message_id"] == msg_id
            assert data["id"] is not None
            assert data["created_at"] is not None

            # GET 验证
            get_response = client.get(
                f"/api/conversations/conv-1/messages/{msg_id}/feedback"
            )
            assert get_response.status_code == 200
            get_data = get_response.json()
            assert get_data["rating"] == "positive"
            assert get_data["conversation_id"] == "conv-1"
            assert get_data["message_id"] == msg_id

    def test_post_negative_feedback_stored(self, tmp_path):
        """POST negative 反馈存储成功。"""
        db_path = _create_test_db(tmp_path)
        _insert_conversation(db_path, "conv-1")
        msg_id = _insert_message(db_path, "conv-1", "assistant", "回答内容")

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            client = TestClient(_create_test_app(), raise_server_exceptions=False)

            response = client.post(
                f"/api/conversations/conv-1/messages/{msg_id}/feedback",
                json={"rating": "negative"},
            )
            assert response.status_code == 200
            assert response.json()["rating"] == "negative"


# ---------------------------------------------------------------------------
# 2. 边界测试
# ---------------------------------------------------------------------------


class TestFeedbackUpsert:
    """同一消息重复提交反馈应为更新（upsert）。"""

    def test_upsert_updates_rating(self, tmp_path):
        """同一消息第二次 POST 不同 rating，更新为最新值。"""
        db_path = _create_test_db(tmp_path)
        _insert_conversation(db_path, "conv-1")
        msg_id = _insert_message(db_path, "conv-1", "assistant", "回答内容")

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            client = TestClient(_create_test_app(), raise_server_exceptions=False)

            # 第一次：positive
            r1 = client.post(
                f"/api/conversations/conv-1/messages/{msg_id}/feedback",
                json={"rating": "positive"},
            )
            assert r1.status_code == 200
            assert r1.json()["rating"] == "positive"
            first_id = r1.json()["id"]

            # 第二次：negative（upsert）
            r2 = client.post(
                f"/api/conversations/conv-1/messages/{msg_id}/feedback",
                json={"rating": "negative"},
            )
            assert r2.status_code == 200
            data = r2.json()
            assert data["rating"] == "negative"
            # 同一条记录更新，id 不变
            assert data["id"] == first_id

            # GET 验证最终值为 negative
            get_r = client.get(
                f"/api/conversations/conv-1/messages/{msg_id}/feedback"
            )
            assert get_r.json()["rating"] == "negative"

    def test_get_no_feedback_returns_null_payload(self, tmp_path):
        """GET 尚未反馈的消息返回 200 + 完整 null payload。"""
        db_path = _create_test_db(tmp_path)
        _insert_conversation(db_path, "conv-1")
        msg_id = _insert_message(db_path, "conv-1", "assistant", "回答内容")

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            client = TestClient(_create_test_app(), raise_server_exceptions=False)

            response = client.get(
                f"/api/conversations/conv-1/messages/{msg_id}/feedback"
            )
            assert response.status_code == 200
            data = response.json()
            # 完整 null payload
            assert data["id"] is None
            assert data["rating"] is None
            assert data["created_at"] is None
            # conversation_id 和 message_id 为实际值
            assert data["conversation_id"] == "conv-1"
            assert data["message_id"] == msg_id


# ---------------------------------------------------------------------------
# 3. 异常测试
# ---------------------------------------------------------------------------


class TestFeedbackValidationErrors:
    """Feedback 接口参数验证。"""

    def test_post_invalid_rating_returns_422(self, tmp_path):
        """POST 无效 rating（如 'neutral'）返回 422。"""
        db_path = _create_test_db(tmp_path)
        _insert_conversation(db_path, "conv-1")
        msg_id = _insert_message(db_path, "conv-1", "assistant", "回答内容")

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            client = TestClient(_create_test_app(), raise_server_exceptions=False)

            response = client.post(
                f"/api/conversations/conv-1/messages/{msg_id}/feedback",
                json={"rating": "neutral"},
            )
            assert response.status_code == 422

    def test_post_nonexistent_conversation_returns_404(self, tmp_path):
        """POST 到不存在的 conversation_id 返回 404。"""
        db_path = _create_test_db(tmp_path)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            client = TestClient(_create_test_app(), raise_server_exceptions=False)

            response = client.post(
                "/api/conversations/nonexistent-conv/messages/1/feedback",
                json={"rating": "positive"},
            )
            assert response.status_code == 404

    def test_post_nonexistent_message_returns_404(self, tmp_path):
        """POST 到不存在的 message_id 返回 404。"""
        db_path = _create_test_db(tmp_path)
        _insert_conversation(db_path, "conv-1")

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            client = TestClient(_create_test_app(), raise_server_exceptions=False)

            response = client.post(
                "/api/conversations/conv-1/messages/999/feedback",
                json={"rating": "positive"},
            )
            assert response.status_code == 404

    def test_get_nonexistent_conversation_returns_404(self, tmp_path):
        """GET 不存在的 conversation_id 返回 404。"""
        db_path = _create_test_db(tmp_path)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            client = TestClient(_create_test_app(), raise_server_exceptions=False)

            response = client.get(
                "/api/conversations/nonexistent-conv/messages/1/feedback"
            )
            assert response.status_code == 404

    def test_get_nonexistent_message_returns_404(self, tmp_path):
        """GET 不存在的 message_id 返回 404。"""
        db_path = _create_test_db(tmp_path)
        _insert_conversation(db_path, "conv-1")

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            client = TestClient(_create_test_app(), raise_server_exceptions=False)

            response = client.get(
                "/api/conversations/conv-1/messages/999/feedback"
            )
            assert response.status_code == 404


# ---------------------------------------------------------------------------
# 4. 消息 id 字段测试
# ---------------------------------------------------------------------------


class TestMessageIdInMessages:
    """GET /api/conversations/{id}/messages 返回每条消息的 id 字段。"""

    def test_messages_include_id_field(self, tmp_path):
        """每条消息应包含自增 id 字段。"""
        db_path = _create_test_db(tmp_path)
        _insert_conversation(db_path, "conv-1", message_count=2)
        msg1_id = _insert_message(db_path, "conv-1", "user", "问题")
        msg2_id = _insert_message(db_path, "conv-1", "assistant", "回答")

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            client = TestClient(_create_test_app(), raise_server_exceptions=False)

            response = client.get("/api/conversations/conv-1/messages")
            assert response.status_code == 200
            data = response.json()
            messages = data["messages"]
            assert len(messages) == 2
            assert messages[0]["id"] == msg1_id
            assert messages[1]["id"] == msg2_id
