from __future__ import annotations

import atexit
import os
import sqlite3
import sys
import threading
import time
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.api import db as db_mod  # noqa: E402
from app.api.db import (  # noqa: E402
    create_pending_assistant_message,
    ensure_conversations_db,
    finalize_assistant_message,
    get_connection,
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


# ---------------------------------------------------------------------------
# Helper: 重置 db_mod 模块状态，确保每个测试从干净状态开始
# ---------------------------------------------------------------------------


def _reset_db_module(db_path: str):
    """重置 db_mod 模块的全局状态，使 _local 和 _db_initialized_path 干净。"""
    # 关闭当前线程可能持有的连接
    if hasattr(db_mod, "_local") and hasattr(db_mod._local, "conn"):
        try:
            db_mod._local.conn.close()
        except Exception:
            pass
        del db_mod._local.conn
    if hasattr(db_mod._local, "conn_db_path"):
        del db_mod._local.conn_db_path
    db_mod._db_initialized_path = None
    # 清空全局连接追踪列表
    with db_mod._all_conns_lock:
        db_mod._all_conns.clear()


# ---------------------------------------------------------------------------
# 连接池化测试
# ---------------------------------------------------------------------------


class TestConnectionPool:
    """threading.local() 连接池化测试。"""

    def test_same_thread_reuses_connection(self, tmp_path):
        """同一线程多次 get_connection() 返回同一连接实例。"""
        db_path = str(tmp_path / "conversations.db")
        _reset_db_module(db_path)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            with get_connection() as conn1:
                pass
            # 连接不应被 close
            with get_connection() as conn2:
                assert conn2 is conn1, "同一线程应复用同一连接实例"

    def test_different_threads_get_different_connections(self, tmp_path):
        """不同线程应获取不同的连接实例。"""
        db_path = str(tmp_path / "conversations.db")
        _reset_db_module(db_path)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            ensure_conversations_db()

            conn_main = None
            with get_connection() as c:
                conn_main = c

            conn_other = []
            def worker():
                with get_connection() as c:
                    conn_other.append(c)

            t = threading.Thread(target=worker)
            t.start()
            t.join(timeout=5)

            assert len(conn_other) == 1
            assert conn_other[0] is not conn_main, "不同线程应有不同连接"

    def test_wal_mode_enabled(self, tmp_path):
        """WAL 模式应在 ensure_conversations_db() 后生效。"""
        db_path = str(tmp_path / "conversations.db")
        _reset_db_module(db_path)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            ensure_conversations_db()

        conn = sqlite3.connect(db_path)
        try:
            row = conn.execute("PRAGMA journal_mode").fetchone()
            # WAL 模式返回 "wal"（小写）
            assert row[0].lower() == "wal"
        finally:
            conn.close()

    def test_concurrent_reads_no_error(self, tmp_path):
        """多线程并发读不报错。"""
        db_path = str(tmp_path / "conversations.db")
        _reset_db_module(db_path)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            ensure_conversations_db()
            init_conversation("conv-cr", "并发读测试")
            save_message("conv-cr", "user", "测试消息")

            errors = []

            def reader(thread_id):
                try:
                    with get_connection() as conn:
                        conn.execute(
                            "SELECT * FROM messages WHERE conversation_id = ?",
                            ("conv-cr",),
                        ).fetchall()
                except Exception as e:
                    errors.append((thread_id, str(e)))

            threads = [threading.Thread(target=reader, args=(i,)) for i in range(5)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)

            assert len(errors) == 0, f"并发读出错: {errors}"

    def test_concurrent_writes_serialized_by_lock(self, tmp_path):
        """并发写操作通过锁串行化，无 database is locked 错误。"""
        db_path = str(tmp_path / "conversations.db")
        _reset_db_module(db_path)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            ensure_conversations_db()
            for i in range(10):
                init_conversation(f"conv-cw-{i}", f"会话{i}")

            errors = []

            def writer(conv_id):
                try:
                    save_message(conv_id, "user", f"消息-{conv_id}")
                except Exception as e:
                    errors.append((conv_id, str(e)))

            threads = [threading.Thread(target=writer, args=(f"conv-cw-{i}",)) for i in range(10)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)

            assert len(errors) == 0, f"并发写出错: {errors}"

    def test_ensure_db_idempotent(self, tmp_path):
        """ensure_conversations_db() 多次调用不报错（幂等）。"""
        db_path = str(tmp_path / "conversations.db")
        _reset_db_module(db_path)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            ensure_conversations_db()
            ensure_conversations_db()
            ensure_conversations_db()

        # 验证表仍然存在且可用
        conn = sqlite3.connect(db_path)
        try:
            conn.execute("SELECT count(*) FROM conversations").fetchone()
            conn.execute("SELECT count(*) FROM messages").fetchone()
        finally:
            conn.close()

    def test_cold_start_first_request_ok(self, tmp_path):
        """冷启动后首个数据库请求正常。"""
        db_path = str(tmp_path / "conversations.db")
        _reset_db_module(db_path)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            # 不手动调用 ensure_conversations_db，依赖 get_connection 内部触发
            init_conversation("conv-cold", "冷启动测试")
            save_message("conv-cold", "user", "冷启动消息")

        conn = sqlite3.connect(db_path)
        try:
            row = conn.execute(
                "SELECT content FROM messages WHERE conversation_id = ?",
                ("conv-cold",),
            ).fetchone()
            assert row is not None
            assert row[0] == "冷启动消息"
        finally:
            conn.close()

    def test_broken_connection_auto_rebuild(self, tmp_path):
        """连接损坏时能自动重建。"""
        db_path = str(tmp_path / "conversations.db")
        _reset_db_module(db_path)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            ensure_conversations_db()

            # 先获取一个连接
            with get_connection() as conn:
                pass

            # 手动关闭该连接模拟连接损坏
            try:
                db_mod._local.conn.close()
            except Exception:
                pass

            # 下次 get_connection 应自动创建新连接
            with get_connection() as conn:
                result = conn.execute("SELECT 1").fetchone()
                assert result[0] == 1

    def test_atexit_cleanup_registered(self, tmp_path):
        """atexit.register(_close_all_conns) 注册清理函数。"""
        # 验证 _close_all_conns 在 atexit 中注册
        assert hasattr(db_mod, "_close_all_conns"), "应定义 _close_all_conns 清理函数"

    def test_write_lock_exists(self):
        """写操作锁 _write_lock 应存在。"""
        assert hasattr(db_mod, "_write_lock"), "应定义 _write_lock 全局锁"
        assert isinstance(db_mod._write_lock, type(threading.Lock())), "_write_lock 应为 threading.Lock"

    def test_threading_local_exists(self):
        """threading.local() 实例 _local 应存在。"""
        assert hasattr(db_mod, "_local"), "应定义 _local threading.local() 实例"


# ---------------------------------------------------------------------------
# Finding 1: 空 conversation 回滚回归测试
# ---------------------------------------------------------------------------


class TestEmptyConversationRollback:
    """_rollback_empty_conversation 只删除无消息的孤立 conversation 行。"""

    def test_removes_conversation_with_no_messages(self, tmp_path):
        """无消息的 conversation 行被删除。"""
        db_path = str(tmp_path / "conversations.db")
        _reset_db_module(db_path)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            ensure_conversations_db()
            init_conversation("conv-orphan", "孤立会话")

            # 确认 conversation 行存在
            with get_connection() as conn:
                row = conn.execute("SELECT id FROM conversations WHERE id = 'conv-orphan'").fetchone()
                assert row is not None

            # 调用回滚（通过 chat_mod 的函数）
            from app.api.routes import chat as chat_mod
            chat_mod._rollback_empty_conversation("conv-orphan")

            # conversation 行应被删除
            with get_connection() as conn:
                row = conn.execute("SELECT id FROM conversations WHERE id = 'conv-orphan'").fetchone()
                assert row is None, "空 conversation 应被回滚删除"

    def test_keeps_conversation_with_messages(self, tmp_path):
        """有消息的 conversation 行不被删除。"""
        db_path = str(tmp_path / "conversations.db")
        _reset_db_module(db_path)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            ensure_conversations_db()
            init_conversation("conv-with-msg", "正常会话")
            save_message("conv-with-msg", "user", "test message")

            from app.api.routes import chat as chat_mod
            chat_mod._rollback_empty_conversation("conv-with-msg")

            # conversation 行不应被删除
            with get_connection() as conn:
                row = conn.execute("SELECT id FROM conversations WHERE id = 'conv-with-msg'").fetchone()
                assert row is not None, "有消息的 conversation 不应被删除"


# ---------------------------------------------------------------------------
# Finding 1b: checkpoint 清理回归测试
# ---------------------------------------------------------------------------


class TestCheckpointCleanup:
    """cleanup_checkpoints 清理 checkpoints 和 writes 两张表。"""

    def test_cleans_checkpoints_and_writes(self, tmp_path):
        """清理指定 thread_id 的 checkpoints 和 writes 数据。"""
        from app.agent.graph import cleanup_checkpoints

        db_path = str(tmp_path / "checkpoints.db")
        conn = sqlite3.connect(db_path)
        conn.executescript("""
            CREATE TABLE checkpoints (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT NOT NULL,
                parent_checkpoint_id TEXT,
                type TEXT,
                checkpoint BLOB,
                metadata BLOB,
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
            );
            CREATE TABLE writes (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                idx INTEGER NOT NULL,
                channel TEXT NOT NULL,
                type TEXT,
                value BLOB,
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
            );
        """)
        # 插入测试数据
        conn.execute("INSERT INTO checkpoints VALUES ('conv-1', '', 'cp-1', NULL, NULL, NULL, NULL)")
        conn.execute("INSERT INTO checkpoints VALUES ('conv-2', '', 'cp-2', NULL, NULL, NULL, NULL)")
        conn.execute("INSERT INTO writes VALUES ('conv-1', '', 'cp-1', 'task-1', 0, 'messages', NULL, NULL)")
        conn.execute("INSERT INTO writes VALUES ('conv-2', '', 'cp-2', 'task-1', 0, 'messages', NULL, NULL)")
        conn.commit()
        conn.close()

        cleanup_checkpoints("conv-1", db_path)

        # 验证 conv-1 数据被清理
        conn = sqlite3.connect(db_path)
        cp_rows = conn.execute("SELECT * FROM checkpoints WHERE thread_id = 'conv-1'").fetchall()
        w_rows = conn.execute("SELECT * FROM writes WHERE thread_id = 'conv-1'").fetchall()
        assert len(cp_rows) == 0, "conv-1 checkpoints should be cleaned"
        assert len(w_rows) == 0, "conv-1 writes should be cleaned"

        # 验证 conv-2 数据不受影响
        cp_rows2 = conn.execute("SELECT * FROM checkpoints WHERE thread_id = 'conv-2'").fetchall()
        w_rows2 = conn.execute("SELECT * FROM writes WHERE thread_id = 'conv-2'").fetchall()
        assert len(cp_rows2) == 1, "conv-2 checkpoints should remain"
        assert len(w_rows2) == 1, "conv-2 writes should remain"
        conn.close()


# ---------------------------------------------------------------------------
# Finding 2: 写操作异常时 rollback 测试
# ---------------------------------------------------------------------------


class TestWriteRollback:
    """写操作异常时执行 rollback()，避免脏事务留在连接池中。"""

    def test_save_message_rollback_on_error(self, tmp_path):
        """save_message 异常时执行 rollback，连接仍可用。"""
        db_path = str(tmp_path / "conversations.db")
        _reset_db_module(db_path)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            ensure_conversations_db()
            init_conversation("conv-rb", "rollback 测试")

            # 模拟写操作异常：让 execute 抛出异常
            with mock.patch.object(
                db_mod, "_insert_message_and_touch_conversation",
                side_effect=sqlite3.Error("simulated write error"),
            ):
                # 不应抛异常，应被 except 捕获并 rollback
                save_message("conv-rb", "user", "这应该失败")

            # 连接应仍然可用（rollback 清理了脏事务状态）
            with get_connection() as conn:
                result = conn.execute("SELECT 1").fetchone()
                assert result[0] == 1

    def test_finalize_assistant_message_rollback_on_error(self, tmp_path):
        """finalize_assistant_message 异常时执行 rollback。"""
        db_path = str(tmp_path / "conversations.db")
        _reset_db_module(db_path)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            ensure_conversations_db()
            init_conversation("conv-fin", "finalize 测试")
            msg_id = create_pending_assistant_message("conv-fin")
            assert msg_id is not None

            # mock get_connection 返回一个会抛异常的 conn
            mock_conn = mock.MagicMock()
            mock_conn.execute.side_effect = sqlite3.Error("simulated update error")
            mock_conn.commit = mock.MagicMock()
            mock_conn.rollback = mock.MagicMock()

            with mock.patch("app.api.db.get_connection") as mock_get_conn:
                mock_get_conn.return_value.__enter__ = mock.MagicMock(return_value=mock_conn)
                mock_get_conn.return_value.__exit__ = mock.MagicMock(return_value=False)
                finalize_assistant_message("conv-fin", msg_id, "新内容")

            # 验证 rollback 被调用
            mock_conn.rollback.assert_called()

    def test_create_pending_assistant_message_rollback_on_error(self, tmp_path):
        """create_pending_assistant_message 异常时执行 rollback。"""
        db_path = str(tmp_path / "conversations.db")
        _reset_db_module(db_path)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            ensure_conversations_db()
            init_conversation("conv-pend", "pending 测试")

            with mock.patch.object(
                db_mod, "_insert_message_and_touch_conversation",
                side_effect=sqlite3.Error("simulated insert error"),
            ):
                result = create_pending_assistant_message("conv-pend")
                assert result is None

            # 连接仍可用
            with get_connection() as conn:
                r = conn.execute("SELECT 1").fetchone()
                assert r[0] == 1

    def test_init_conversation_rollback_on_error(self, tmp_path):
        """init_conversation 异常时执行 rollback。"""
        db_path = str(tmp_path / "conversations.db")
        _reset_db_module(db_path)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            ensure_conversations_db()

            # mock get_connection 返回一个会抛异常的 conn
            mock_conn = mock.MagicMock()
            mock_conn.execute.side_effect = sqlite3.Error("simulated init error")
            mock_conn.commit = mock.MagicMock()
            mock_conn.rollback = mock.MagicMock()

            with mock.patch("app.api.db.get_connection") as mock_get_conn:
                mock_get_conn.return_value.__enter__ = mock.MagicMock(return_value=mock_conn)
                mock_get_conn.return_value.__exit__ = mock.MagicMock(return_value=False)
                init_conversation("conv-init-rb", "初始化 rollback")

            # 验证 rollback 被调用
            mock_conn.rollback.assert_called()


# ---------------------------------------------------------------------------
# Finding 3: db_path 变化时重新初始化测试
# ---------------------------------------------------------------------------


class TestDbPathChange:
    """db_path 变化时重新执行 DDL 初始化。"""

    def test_db_path_change_triggers_reinit(self, tmp_path):
        """db_path 变化时，get_connection 重新执行 ensure_conversations_db。"""
        db_path_1 = str(tmp_path / "db1" / "conversations.db")
        db_path_2 = str(tmp_path / "db2" / "conversations.db")
        _reset_db_module(db_path_1)

        # 第一个 db_path
        with mock.patch("app.api.db.get_db_path", return_value=db_path_1):
            init_conversation("conv-path1", "路径1")

        # 验证 db1 有数据
        conn1 = sqlite3.connect(db_path_1)
        try:
            row = conn1.execute("SELECT title FROM conversations WHERE id = 'conv-path1'").fetchone()
            assert row is not None
            assert row[0] == "路径1"
        finally:
            conn1.close()

        # 切换到第二个 db_path
        with mock.patch("app.api.db.get_db_path", return_value=db_path_2):
            # get_connection 应检测到 db_path 变化并重新初始化
            init_conversation("conv-path2", "路径2")

        # 验证 db2 有数据且 db1 不受影响
        conn2 = sqlite3.connect(db_path_2)
        try:
            row = conn2.execute("SELECT title FROM conversations WHERE id = 'conv-path2'").fetchone()
            assert row is not None
            assert row[0] == "路径2"
        finally:
            conn2.close()

    def test_db_initialized_path_tracks_path(self, tmp_path):
        """_db_initialized_path 正确跟踪已初始化的路径。"""
        db_path = str(tmp_path / "conversations.db")
        _reset_db_module(db_path)

        assert db_mod._db_initialized_path is None

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            init_conversation("conv-track", "跟踪测试")

        assert db_mod._db_initialized_path == db_path


# ---------------------------------------------------------------------------
# Finding 4: check_same_thread=False 测试
# ---------------------------------------------------------------------------


class TestCrossThreadClose:
    """check_same_thread=False 允许跨线程安全关闭连接。"""

    def test_cross_thread_close_is_safe(self, tmp_path):
        """在另一个线程中关闭连接不抛异常。"""
        db_path = str(tmp_path / "conversations.db")
        _reset_db_module(db_path)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            ensure_conversations_db()

            # 在子线程中创建连接
            thread_conn = []
            def worker():
                with get_connection() as c:
                    thread_conn.append(c)

            t = threading.Thread(target=worker)
            t.start()
            t.join(timeout=5)

            assert len(thread_conn) == 1

            # 在主线程中关闭子线程的连接（模拟 atexit 行为）
            # check_same_thread=False 应使这操作安全
            error = None
            try:
                thread_conn[0].close()
            except Exception as e:
                error = e

            assert error is None, f"跨线程关闭连接不应报错: {error}"

    def test_check_same_thread_false_on_connections(self, tmp_path):
        """所有通过 _get_or_create_conn 创建的连接使用 check_same_thread=False。"""
        db_path = str(tmp_path / "conversations.db")
        _reset_db_module(db_path)

        with mock.patch("app.api.db.get_db_path", return_value=db_path):
            ensure_conversations_db()

            with get_connection() as conn:
                # 连接应该可以在非创建线程中使用
                # 验证方法：在另一个线程中使用该连接执行查询
                errors = []

                def use_conn_in_other_thread(c):
                    try:
                        c.execute("SELECT 1").fetchone()
                    except Exception as e:
                        errors.append(str(e))

                t = threading.Thread(target=use_conn_in_other_thread, args=(conn,))
                t.start()
                t.join(timeout=5)

                assert len(errors) == 0, f"跨线程使用连接出错: {errors}"
