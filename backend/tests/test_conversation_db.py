from __future__ import annotations

import os
import sqlite3
import sys
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.api.db import (  # noqa: E402
    create_pending_assistant_message,
    ensure_conversations_db,
    finalize_assistant_message,
    init_conversation,
    save_message,
)


def test_pending_assistant_message_is_created_and_finalized(tmp_path):
    db_path = str(tmp_path / "conversations.db")

    with mock.patch("app.api.db.settings") as mock_settings:
        mock_settings.CONVERSATIONS_DB = db_path

        ensure_conversations_db()
        init_conversation("conv-1", "什么是函数？")
        save_message("conv-1", "user", "什么是函数？")
        assistant_message_id = create_pending_assistant_message("conv-1")

        assert assistant_message_id is not None

        finalize_assistant_message(
            "conv-1",
            assistant_message_id,
            "函数是一种映射关系。",
            citations=[{"source_book": "高中数学", "page": 42}],
        )

    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.execute(
            "SELECT role, content, citations FROM messages WHERE conversation_id = ? ORDER BY id ASC",
            ("conv-1",),
        )
        rows = cursor.fetchall()

        assert len(rows) == 2
        assert rows[0][0] == "user"
        assert rows[0][1] == "什么是函数？"
        assert rows[1][0] == "assistant"
        assert rows[1][1] == "函数是一种映射关系。"
        assert '"page": 42' in (rows[1][2] or "")

        metadata = conn.execute(
            "SELECT message_count FROM conversations WHERE id = ?",
            ("conv-1",),
        ).fetchone()
        assert metadata is not None
        assert metadata[0] == 2
    finally:
        conn.close()
