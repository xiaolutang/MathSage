"""
Health Check API 测试。

覆盖：
  - 正常 health 响应格式（匹配 CONTRACT-003）
  - Chroma 向量库连接状态检测
  - LLM API 可达性检测
  - 组件异常降级响应
  - 响应格式验证
  - check_chroma / check_llm 单元测试

CONTRACT-003: GET /api/health
Response: {"status": "healthy"|"degraded", "chroma_connected": bool, "llm_available": bool, "chunk_count": int}
"""

from __future__ import annotations

import os
import sys
from unittest import mock

import pytest
from fastapi.testclient import TestClient

# 确保 backend 目录在路径中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _create_test_client():
    """在测试环境变量下创建 FastAPI TestClient。"""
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
        return TestClient(main_mod.app)


# ===========================================================================
# 1. 正常 health 响应
# ===========================================================================

class TestHealthNormalResponse:
    """测试正常状态下的 health 响应。"""

    @mock.patch("app.api.routes.health.check_llm", return_value=True)
    @mock.patch("app.api.routes.health.check_chroma", return_value=(True, 5234))
    def test_health_returns_200(self, mock_chroma, mock_llm):
        """正常状态应返回 200。"""
        client = _create_test_client()
        response = client.get("/api/health")
        assert response.status_code == 200

    @mock.patch("app.api.routes.health.check_llm", return_value=True)
    @mock.patch("app.api.routes.health.check_chroma", return_value=(True, 5234))
    def test_health_returns_healthy_status(self, mock_chroma, mock_llm):
        """正常状态应返回 status='healthy'。"""
        client = _create_test_client()
        response = client.get("/api/health")
        data = response.json()
        assert data["status"] == "healthy"

    @mock.patch("app.api.routes.health.check_llm", return_value=True)
    @mock.patch("app.api.routes.health.check_chroma", return_value=(True, 5234))
    def test_health_all_components_healthy(self, mock_chroma, mock_llm):
        """所有组件正常时 chroma_connected 和 llm_available 应为 True。"""
        client = _create_test_client()
        response = client.get("/api/health")
        data = response.json()
        assert data["chroma_connected"] is True
        assert data["llm_available"] is True

    @mock.patch("app.api.routes.health.check_llm", return_value=True)
    @mock.patch("app.api.routes.health.check_chroma", return_value=(True, 5234))
    def test_health_returns_chunk_count(self, mock_chroma, mock_llm):
        """正常状态应返回 chunk_count。"""
        client = _create_test_client()
        response = client.get("/api/health")
        data = response.json()
        assert data["chunk_count"] == 5234


# ===========================================================================
# 2. Chroma 不可达时的降级响应
# ===========================================================================

class TestHealthChromaDegraded:
    """测试 Chroma 不可达时的降级响应。"""

    @mock.patch("app.api.routes.health.check_llm", return_value=True)
    @mock.patch("app.api.routes.health.check_chroma", return_value=(False, 0))
    def test_chroma_down_returns_degraded(self, mock_chroma, mock_llm):
        """Chroma 不可达时 status 应为 'degraded'。"""
        client = _create_test_client()
        response = client.get("/api/health")
        data = response.json()
        assert data["status"] == "degraded"
        assert data["chroma_connected"] is False
        assert data["llm_available"] is True

    @mock.patch("app.api.routes.health.check_llm", return_value=True)
    @mock.patch("app.api.routes.health.check_chroma", return_value=(False, 0))
    def test_chroma_down_chunk_count_is_zero(self, mock_chroma, mock_llm):
        """Chroma 不可达时 chunk_count 应为 0。"""
        client = _create_test_client()
        response = client.get("/api/health")
        data = response.json()
        assert data["chunk_count"] == 0

    @mock.patch("app.api.routes.health.check_llm", return_value=True)
    @mock.patch("app.api.routes.health.check_chroma", return_value=(False, 0))
    def test_chroma_down_still_returns_200(self, mock_chroma, mock_llm):
        """Chroma 不可达时仍应返回 200（降级而非错误）。"""
        client = _create_test_client()
        response = client.get("/api/health")
        assert response.status_code == 200


# ===========================================================================
# 3. LLM 不可达时的降级响应
# ===========================================================================

class TestHealthLLMDegraded:
    """测试 LLM 不可达时的降级响应。"""

    @mock.patch("app.api.routes.health.check_llm", return_value=False)
    @mock.patch("app.api.routes.health.check_chroma", return_value=(True, 100))
    def test_llm_down_returns_degraded(self, mock_chroma, mock_llm):
        """LLM 不可达时 status 应为 'degraded'。"""
        client = _create_test_client()
        response = client.get("/api/health")
        data = response.json()
        assert data["status"] == "degraded"
        assert data["chroma_connected"] is True
        assert data["llm_available"] is False

    @mock.patch("app.api.routes.health.check_llm", return_value=False)
    @mock.patch("app.api.routes.health.check_chroma", return_value=(False, 0))
    def test_all_down_returns_degraded(self, mock_chroma, mock_llm):
        """所有组件不可达时 status 应为 'degraded'。"""
        client = _create_test_client()
        response = client.get("/api/health")
        data = response.json()
        assert data["status"] == "degraded"
        assert data["chroma_connected"] is False
        assert data["llm_available"] is False


# ===========================================================================
# 4. 响应格式验证
# ===========================================================================

class TestHealthResponseFormat:
    """测试响应格式的正确性。"""

    @mock.patch("app.api.routes.health.check_llm", return_value=True)
    @mock.patch("app.api.routes.health.check_chroma", return_value=(True, 42))
    def test_response_has_required_fields(self, mock_chroma, mock_llm):
        """响应应包含 CONTRACT-003 要求的所有字段。"""
        client = _create_test_client()
        response = client.get("/api/health")
        data = response.json()
        assert "status" in data
        assert "chroma_connected" in data
        assert "llm_available" in data
        assert "chunk_count" in data

    @mock.patch("app.api.routes.health.check_llm", return_value=True)
    @mock.patch("app.api.routes.health.check_chroma", return_value=(True, 42))
    def test_field_types_correct(self, mock_chroma, mock_llm):
        """各字段类型应符合契约。"""
        client = _create_test_client()
        response = client.get("/api/health")
        data = response.json()
        assert isinstance(data["status"], str)
        assert isinstance(data["chroma_connected"], bool)
        assert isinstance(data["llm_available"], bool)
        assert isinstance(data["chunk_count"], int)

    @mock.patch("app.api.routes.health.check_llm", return_value=True)
    @mock.patch("app.api.routes.health.check_chroma", return_value=(True, 42))
    def test_status_value_is_valid(self, mock_chroma, mock_llm):
        """status 应为 'healthy' 或 'degraded' 之一。"""
        client = _create_test_client()
        response = client.get("/api/health")
        data = response.json()
        assert data["status"] in ("healthy", "degraded")

    @mock.patch("app.api.routes.health.check_llm", return_value=True)
    @mock.patch("app.api.routes.health.check_chroma", return_value=(True, 42))
    def test_no_extra_fields(self, mock_chroma, mock_llm):
        """响应不应有超出契约的额外字段。"""
        client = _create_test_client()
        response = client.get("/api/health")
        data = response.json()
        expected_keys = {"status", "chroma_connected", "llm_available", "chunk_count"}
        assert set(data.keys()) == expected_keys


# ===========================================================================
# 5. check_chroma / check_llm 单元测试
# ===========================================================================

class TestCheckChroma:
    """测试 check_chroma 函数。"""

    def test_reuses_app_state_vector_store(self):
        """check_chroma 应优先复用 app.state.vector_store。"""
        from app.api.routes.health import check_chroma

        mock_request = mock.MagicMock()
        mock_vs = mock.MagicMock()
        mock_vs.count.return_value = 100
        mock_request.app.state.vector_store = mock_vs

        connected, count = check_chroma(mock_request)
        assert connected is True
        assert count == 100
        mock_vs.count.assert_called_once()

    def test_returns_false_when_no_state(self):
        """app.state.vector_store 为 None 时应返回 (False, 0)，不创建新实例。"""
        from app.api.routes.health import check_chroma

        mock_request = mock.MagicMock()
        mock_request.app.state.vector_store = None

        connected, count = check_chroma(mock_request)
        assert connected is False
        assert count == 0

    def test_returns_false_on_count_failure(self):
        """vector_store.count() 抛异常时返回 (False, 0)。"""
        from app.api.routes.health import check_chroma

        mock_request = mock.MagicMock()
        mock_vs = mock.MagicMock()
        mock_vs.count.side_effect = Exception("Connection lost")
        mock_request.app.state.vector_store = mock_vs

        connected, count = check_chroma(mock_request)
        assert connected is False
        assert count == 0


class TestCheckLLM:
    """测试 check_llm 函数。"""

    def test_check_llm_success(self):
        """check_llm 在 LLM API 可达时返回 True。"""
        from app.api.routes.health import check_llm

        with mock.patch("openai.OpenAI") as MockOpenAI:
            mock_client = mock.MagicMock()
            mock_response = mock.MagicMock()
            mock_response.choices = [mock.MagicMock()]
            mock_response.choices[0].message.content = "ok"
            mock_client.chat.completions.create.return_value = mock_response
            MockOpenAI.return_value = mock_client

            result = check_llm()
            assert result is True

    def test_check_llm_failure(self):
        """check_llm 在 LLM API 不可达时返回 False。"""
        import app.api.routes.health as health_mod
        from app.api.routes.health import check_llm

        # 重置缓存确保测试独立
        health_mod._llm_cache = (False, 0.0)

        with mock.patch("openai.OpenAI") as MockOpenAI:
            MockOpenAI.side_effect = Exception("Connection refused")
            result = check_llm()
            assert result is False

    def test_check_llm_timeout(self):
        """check_llm 在超时时返回 False。"""
        import app.api.routes.health as health_mod
        from app.api.routes.health import check_llm

        # 重置缓存确保测试独立
        health_mod._llm_cache = (False, 0.0)

        with mock.patch("openai.OpenAI") as MockOpenAI:
            mock_client = mock.MagicMock()
            mock_client.chat.completions.create.side_effect = TimeoutError("timeout")
            MockOpenAI.return_value = mock_client

            result = check_llm()
            assert result is False
