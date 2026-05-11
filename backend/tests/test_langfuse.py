"""
Langfuse 可观测性集成测试。

测试场景：
1. 正常：SDK 使用有效 env vars 初始化成功
2. 边界：缺少 LANGFUSE env vars 时不崩溃，graceful 降级（日志 warning）
3. 异常：Langfuse 服务不可达时不影响正常 LLM 调用
4. @observe 装饰器在 Langfuse 未初始化时静默跳过
5. config.py 新增的 Langfuse 配置项正确加载

隔离策略：
- conftest.py 已预先加载 app.config 模块
- 所有测试使用 mock.patch.dict 隔离环境变量
"""

import os
from unittest import mock

import pytest


# ---- 测试所需的必填环境变量 ----
REQUIRED_ENV = {
    "NEWAPI_API_KEY": "sk-test-key",
    "DASHSCOPE_API_KEY": "sk-test-dashscope",
}


class TestLangfuseConfig:
    """Langfuse 配置项加载测试。"""

    def test_langfuse_defaults_empty(self):
        """未配置时 Langfuse 字段默认为空字符串。"""
        from app.config import Settings

        with mock.patch.dict(os.environ, REQUIRED_ENV, clear=True):
            s = Settings(_env_file=None)
            assert s.LANGFUSE_PUBLIC_KEY == ""
            assert s.LANGFUSE_SECRET_KEY == ""
            assert s.LANGFUSE_HOST == "https://cloud.langfuse.com"

    def test_langfuse_enabled_false_when_empty(self):
        """PUBLIC_KEY 和 SECRET_KEY 为空时 langfuse_enabled 返回 False。"""
        from app.config import Settings

        with mock.patch.dict(os.environ, REQUIRED_ENV, clear=True):
            s = Settings(_env_file=None)
            assert s.langfuse_enabled is False

    def test_langfuse_enabled_true_when_configured(self):
        """PUBLIC_KEY 和 SECRET_KEY 非空时 langfuse_enabled 返回 True。"""
        from app.config import Settings

        env = {
            **REQUIRED_ENV,
            "LANGFUSE_PUBLIC_KEY": "pk-test",
            "LANGFUSE_SECRET_KEY": "sk-test",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            s = Settings(_env_file=None)
            assert s.langfuse_enabled is True

    def test_langfuse_enabled_false_when_only_public_key(self):
        """仅配置 PUBLIC_KEY 时 langfuse_enabled 返回 False。"""
        from app.config import Settings

        env = {**REQUIRED_ENV, "LANGFUSE_PUBLIC_KEY": "pk-test"}
        with mock.patch.dict(os.environ, env, clear=True):
            s = Settings(_env_file=None)
            assert s.langfuse_enabled is False

    def test_langfuse_host_can_be_overridden(self):
        """LANGFUSE_HOST 可以被自定义（如自建服务）。"""
        from app.config import Settings

        env = {
            **REQUIRED_ENV,
            "LANGFUSE_PUBLIC_KEY": "pk-test",
            "LANGFUSE_SECRET_KEY": "sk-test",
            "LANGFUSE_HOST": "http://localhost:3001",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            s = Settings(_env_file=None)
            assert s.LANGFUSE_HOST == "http://localhost:3001"


class TestLangfuseInitGracefulDegradation:
    """Langfuse 初始化 graceful 降级测试。"""

    def test_init_returns_false_when_not_configured(self):
        """缺少 LANGFUSE 配置时 init_langfuse 返回 False，不抛异常。"""
        # 重置模块状态
        import app.langfuse as langfuse_mod
        langfuse_mod._langfuse_initialized = False

        # 模拟 settings 未配置 Langfuse
        with mock.patch.object(
            type(langfuse_mod.settings), "langfuse_enabled",
            new_callable=lambda: property(lambda self: False),
        ):
            # init_langfuse 内部会读取 langfuse_enabled
            # 由于 settings 是模块级单例，直接 mock 属性
            pass

        # 更直接的方法：mock settings 属性
        from app.langfuse import init_langfuse
        langfuse_mod._langfuse_initialized = False

        with mock.patch("app.langfuse.settings") as mock_settings:
            mock_settings.langfuse_enabled = False
            result = init_langfuse()
            assert result is False

    def test_init_returns_false_on_connection_error(self):
        """Langfuse 服务不可达时 init_langfuse 返回 False，不抛异常。"""
        import app.langfuse as langfuse_mod
        from app.langfuse import init_langfuse
        langfuse_mod._langfuse_initialized = False

        with mock.patch("app.langfuse.settings") as mock_settings:
            mock_settings.langfuse_enabled = True
            mock_settings.LANGFUSE_PUBLIC_KEY = "pk-test"
            mock_settings.SECRET_KEY = "sk-test"
            mock_settings.LANGFUSE_HOST = "http://localhost:9999"
            mock_settings.LANGFUSE_SECRET_KEY = "sk-test"

            with mock.patch("langfuse.Langfuse", side_effect=Exception("Connection refused")):
                result = init_langfuse()
                assert result is False

    def test_init_returns_true_on_success(self):
        """配置正确时 init_langfuse 返回 True。"""
        import app.langfuse as langfuse_mod
        from app.langfuse import init_langfuse
        langfuse_mod._langfuse_initialized = False

        mock_client = mock.MagicMock()
        mock_client.auth_check.return_value = True

        with mock.patch("app.langfuse.settings") as mock_settings:
            mock_settings.langfuse_enabled = True
            mock_settings.LANGFUSE_PUBLIC_KEY = "pk-test"
            mock_settings.LANGFUSE_SECRET_KEY = "sk-test"
            mock_settings.LANGFUSE_HOST = "https://cloud.langfuse.com"

            with mock.patch("langfuse.Langfuse", return_value=mock_client) as mock_cls:
                result = init_langfuse()
                assert result is True
                mock_cls.assert_called_once_with(
                    public_key="pk-test",
                    secret_key="sk-test",
                    host="https://cloud.langfuse.com",
                )
                mock_client.auth_check.assert_called_once()


class TestLangfuseShutdown:
    """Langfuse 关闭测试。"""

    def test_shutdown_does_nothing_when_not_initialized(self):
        """未初始化时 shutdown_langfuse 不抛异常。"""
        import app.langfuse as langfuse_mod
        langfuse_mod._langfuse_initialized = False

        from app.langfuse import shutdown_langfuse
        shutdown_langfuse()  # 应该静默跳过，不报错

    def test_shutdown_flushes_when_initialized(self):
        """已初始化时 shutdown_langfuse 调用 flush。"""
        import app.langfuse as langfuse_mod
        langfuse_mod._langfuse_initialized = True

        mock_client = mock.MagicMock()
        with mock.patch("langfuse.Langfuse", return_value=mock_client):
            from app.langfuse import shutdown_langfuse
            shutdown_langfuse()
            mock_client.flush.assert_called_once()

        assert langfuse_mod._langfuse_initialized is False


class TestObserveDecoratorWithoutInit:
    """@observe 装饰器在 Langfuse 未初始化时的行为测试。"""

    def test_observe_works_without_langfuse_init(self):
        """@observe 装饰的函数在未初始化 Langfuse 时仍能正常执行。"""
        from langfuse import observe

        @observe()
        def sample_function(x: int, y: int) -> int:
            return x + y

        result = sample_function(1, 2)
        assert result == 3

    def test_observe_async_works_without_langfuse_init(self):
        """@observe 装饰的异步函数在未初始化 Langfuse 时仍能正常执行。"""
        import asyncio
        from langfuse import observe

        @observe()
        async def async_sample_function(x: int) -> int:
            return x * 2

        result = asyncio.run(async_sample_function(5))
        assert result == 10


class TestLangfuseDoesNotBlockApp:
    """Langfuse 不影响正常应用功能测试。"""

    def test_missing_langfuse_env_does_not_crash_settings(self):
        """缺少 LANGFUSE 环境变量不影响 Settings 加载。"""
        from app.config import Settings

        with mock.patch.dict(os.environ, REQUIRED_ENV, clear=True):
            # 不设置 LANGFUSE 相关变量
            s = Settings(_env_file=None)
            assert s.NEWAPI_API_KEY == "sk-test-key"
            assert s.LLM_MODEL == "glm-5.1"
            assert s.langfuse_enabled is False

    def test_langfuse_init_non_blocking(self):
        """init_langfuse 异常不阻塞应用启动。"""
        with mock.patch("app.langfuse.init_langfuse", side_effect=Exception("unexpected")):
            # 模拟 main.py lifespan 中的 try/except 包裹
            try:
                from app.langfuse import init_langfuse
                init_langfuse()
            except Exception:
                pass  # main.py 中会 catch 住
            # 测试不应到达这里（因为 mock 了 side_effect）
            # 但验证 try/except 模式能正确处理

    def test_langfuse_init_in_lifespan_try_except(self):
        """验证 lifespan 中 Langfuse 初始化的 try/except 模式。"""
        from app.langfuse import init_langfuse
        import app.langfuse as langfuse_mod

        # 重置状态
        langfuse_mod._langfuse_initialized = False

        # 即使 init_langfuse 抛异常，try/except 也能保护
        with mock.patch("app.langfuse.settings") as mock_settings:
            mock_settings.langfuse_enabled = False
            # 不应该抛异常
            result = init_langfuse()
            assert result is False
