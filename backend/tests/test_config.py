"""
config.py 单元测试。

测试场景：
- 正常：config.py 读取所有环境变量无报错
- 边界：环境变量缺失时有明确错误提示
- 异常：.env 文件不存在时使用默认值或报错
- 语义验证：非法值被拦截
- 跨字段约束：CHUNK_OVERLAP < CHUNK_SIZE 等
- 路径确定性：默认路径基于 backend/ 目录解析
- .env.example 与 config.py 字段一致性

隔离策略：
- conftest.py 已预先加载 app.config 模块，Settings class 已缓存
- 所有测试直接使用 Settings(...) 构造新实例（而非依赖模块级 settings）
- 所有 mock.patch.dict 使用 clear=True 隔离宿主环境
- 所有测试使用 _env_file=None 或临时 .env 文件，不读取本地 .env
"""

import os
import re
from pathlib import Path
from unittest import mock

import pytest

# conftest.py 已设置 sys.path 和预加载 app.config

# 计算 backend 目录的绝对路径
_BACKEND_DIR = Path(__file__).resolve().parent.parent


# ---- 测试所需的必填环境变量 ----
REQUIRED_ENV = {
    "NEWAPI_API_KEY": "sk-test-key",
    "DASHSCOPE_API_KEY": "sk-test-dashscope",
}


def _make_settings(env_overrides=None, env_file=None):
    """在隔离环境中创建 Settings 实例。

    Args:
        env_overrides: 额外的环境变量（会合并到 REQUIRED_ENV 中）
        env_file: .env 文件路径，None 表示不读取 .env
    """
    from app.config import Settings

    env = {**REQUIRED_ENV, **(env_overrides or {})}
    with mock.patch.dict(os.environ, env, clear=True):
        return Settings(_env_file=env_file)


class TestConfigNormal:
    """正常场景：所有环境变量正确配置"""

    def test_import_settings_without_error(self):
        """config.py 能正常导入，settings 对象创建无报错"""
        s = _make_settings()
        assert s is not None

    def test_fresh_module_import_creates_settings(self):
        """importlib.reload 后模块级 settings 能在隔离环境中重新创建"""
        import importlib

        import app.config

        original_settings = app.config.settings
        try:
            env = {**REQUIRED_ENV}
            with mock.patch.dict(os.environ, env, clear=True):
                importlib.reload(app.config)
                assert app.config.settings is not None
                assert app.config.settings.NEWAPI_API_KEY == "sk-test-key"
        finally:
            # 恢复 conftest 预加载的基线状态
            app.config.settings = original_settings

    def test_all_default_values_loaded(self):
        """所有有默认值的配置项都能正确读取"""
        s = _make_settings()
        assert s.NEWAPI_BASE_URL == "http://localhost:3000/v1"
        assert s.LLM_MODEL == "glm-5.1"
        assert s.LLM_MAX_TOKENS == 4096
        assert s.LLM_TEMPERATURE == 0.7
        assert s.EMBEDDING_MODEL == "tongyi-embedding-vision-flash"
        assert s.EMBEDDING_DIMENSION == 768
        assert s.OCR_MODEL == "qwen3.5-omni-plus"
        assert s.CHROMA_COLLECTION_NAME == "math_textbook"
        assert s.MAX_HISTORY_TURNS == 10
        assert s.RETRIEVAL_TOP_K == 30
        assert s.RERANK_TOP_K == 12
        assert s.CHUNK_SIZE == 512
        assert s.CHUNK_OVERLAP == 50
        assert s.MAX_RETRY_COUNT == 2
        assert s.RETRIEVAL_SCORE_THRESHOLD == 0.6
        assert s.API_HOST == "0.0.0.0"
        assert s.API_PORT == 8000
        assert s.CORS_ORIGINS == ["http://localhost:5173", "http://localhost:3000"]

    def test_required_values_from_env(self):
        """必填项从环境变量正确读取"""
        s = _make_settings()
        assert s.NEWAPI_API_KEY == "sk-test-key"
        assert s.DASHSCOPE_API_KEY == "sk-test-dashscope"

    def test_env_overrides_defaults(self):
        """环境变量覆盖默认值"""
        s = _make_settings({"LLM_MODEL": "custom-model", "CHUNK_SIZE": "1024", "API_PORT": "9000"})
        assert s.LLM_MODEL == "custom-model"
        assert s.CHUNK_SIZE == 1024
        assert s.API_PORT == 9000

    def test_settings_is_correct_type(self):
        """settings 对象具有预期的类型"""
        from pydantic_settings import BaseSettings

        s = _make_settings()
        assert isinstance(s, BaseSettings)


class TestConfigMissingRequired:
    """边界场景：必填环境变量缺失"""

    def test_missing_newapi_api_key_raises_error(self):
        """缺少 NEWAPI_API_KEY 时抛出 ValidationError"""
        from pydantic import ValidationError
        from app.config import Settings

        with mock.patch.dict(
            os.environ, {"DASHSCOPE_API_KEY": "sk-test"}, clear=True
        ):
            with pytest.raises(ValidationError) as exc_info:
                Settings(_env_file=None)
            error_msg = str(exc_info.value)
            assert "newapi_api_key" in error_msg.lower() or "NEWAPI_API_KEY" in error_msg

    def test_missing_dashscope_api_key_raises_error(self):
        """缺少 DASHSCOPE_API_KEY 时抛出 ValidationError"""
        from pydantic import ValidationError
        from app.config import Settings

        with mock.patch.dict(
            os.environ, {"NEWAPI_API_KEY": "sk-test"}, clear=True
        ):
            with pytest.raises(ValidationError) as exc_info:
                Settings(_env_file=None)
            error_msg = str(exc_info.value)
            assert "dashscope_api_key" in error_msg.lower() or "DASHSCOPE_API_KEY" in error_msg

    def test_missing_all_required_raises_error(self):
        """所有必填项都缺失时抛出 ValidationError"""
        from pydantic import ValidationError
        from app.config import Settings

        with mock.patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValidationError):
                Settings(_env_file=None)


class TestConfigNoEnvFile:
    """异常场景：.env 文件不存在时"""

    def test_no_env_file_with_env_vars_works(self):
        """没有 .env 文件但环境变量存在时，配置仍能正常加载"""
        s = _make_settings(env_file="/nonexistent/.env")
        assert s.NEWAPI_API_KEY == "sk-test-key"
        assert s.DASHSCOPE_API_KEY == "sk-test-dashscope"
        assert s.LLM_MODEL == "glm-5.1"


class TestCorsOriginsParsing:
    """CORS_ORIGINS 从 .env 文件解析"""

    def test_cors_origins_from_env_file_json_array(self):
        """从 .env 文件中读取 JSON 数组格式的 CORS_ORIGINS"""
        import json
        import tempfile

        from app.config import Settings

        origins = ["http://localhost:5173", "http://example.com"]
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".env", delete=False
        ) as f:
            f.write("NEWAPI_API_KEY=sk-test\n")
            f.write("DASHSCOPE_API_KEY=sk-test-ds\n")
            f.write(f"CORS_ORIGINS={json.dumps(origins)}\n")
            tmp_path = f.name

        try:
            with mock.patch.dict(os.environ, {}, clear=True):
                s = Settings(_env_file=tmp_path)
                assert s.CORS_ORIGINS == origins
        finally:
            os.unlink(tmp_path)

    def test_cors_origins_from_env_var(self):
        """从环境变量传入 JSON 数组格式的 CORS_ORIGINS"""
        import json

        origins = ["http://foo.bar"]
        s = _make_settings({"CORS_ORIGINS": json.dumps(origins)})
        assert s.CORS_ORIGINS == origins


class TestConfigSemanticValidation:
    """语义验证：非法值被拦截"""

    def _assert_validation_error(self, env_overrides):
        """辅助方法：断言给定环境变量会导致 ValidationError。"""
        from pydantic import ValidationError
        from app.config import Settings

        env = {**REQUIRED_ENV, **env_overrides}
        with mock.patch.dict(os.environ, env, clear=True):
            with pytest.raises(ValidationError):
                Settings(_env_file=None)

    def test_temperature_out_of_range(self):
        self._assert_validation_error({"LLM_TEMPERATURE": "3.0"})

    def test_temperature_negative(self):
        self._assert_validation_error({"LLM_TEMPERATURE": "-0.5"})

    def test_max_tokens_zero(self):
        self._assert_validation_error({"LLM_MAX_TOKENS": "0"})

    def test_threshold_out_of_range(self):
        self._assert_validation_error({"RETRIEVAL_SCORE_THRESHOLD": "1.5"})

    def test_port_zero(self):
        self._assert_validation_error({"API_PORT": "0"})

    def test_port_too_large(self):
        self._assert_validation_error({"API_PORT": "70000"})

    def test_chunk_overlap_negative(self):
        self._assert_validation_error({"CHUNK_OVERLAP": "-1"})

    def test_retry_count_negative(self):
        self._assert_validation_error({"MAX_RETRY_COUNT": "-1"})

    def test_embedding_dimension_zero(self):
        self._assert_validation_error({"EMBEDDING_DIMENSION": "0"})


class TestConfigCrossFieldConstraints:
    """跨字段约束验证"""

    def test_chunk_overlap_greater_than_chunk_size(self):
        """CHUNK_OVERLAP >= CHUNK_SIZE 时抛出 ValidationError"""
        from pydantic import ValidationError
        from app.config import Settings

        with mock.patch.dict(
            os.environ,
            {**REQUIRED_ENV, "CHUNK_SIZE": "10", "CHUNK_OVERLAP": "20"},
            clear=True,
        ):
            with pytest.raises(ValidationError):
                Settings(_env_file=None)

    def test_rerank_top_k_exceeds_retrieval_top_k(self):
        """RERANK_TOP_K > RETRIEVAL_TOP_K 时抛出 ValidationError"""
        from pydantic import ValidationError
        from app.config import Settings

        with mock.patch.dict(
            os.environ,
            {**REQUIRED_ENV, "RETRIEVAL_TOP_K": "3", "RERANK_TOP_K": "10"},
            clear=True,
        ):
            with pytest.raises(ValidationError):
                Settings(_env_file=None)


class TestConfigPathDeterminism:
    """路径确定性：默认路径基于 backend/ 目录解析"""

    def test_default_paths_are_absolute(self):
        """默认路径都是绝对路径"""
        s = _make_settings()
        assert os.path.isabs(s.CHROMA_PERSIST_DIR)
        assert os.path.isabs(s.DATA_RAW_DIR)
        assert os.path.isabs(s.DATA_PARSED_DIR)
        assert os.path.isabs(s.DATA_IMAGES_DIR)
        assert os.path.isabs(s.CONVERSATIONS_DB)

    def test_default_paths_point_to_backend_data(self):
        """默认路径指向 backend/data/ 下的正确位置"""
        s = _make_settings()
        assert s.DATA_RAW_DIR == str(_BACKEND_DIR / "data" / "raw")
        assert s.DATA_PARSED_DIR == str(_BACKEND_DIR / "data" / "parsed")
        assert s.DATA_IMAGES_DIR == str(_BACKEND_DIR / "data" / "images")
        assert s.CHROMA_PERSIST_DIR == str(_BACKEND_DIR / "data" / "chroma_db")
        assert s.CONVERSATIONS_DB == str(_BACKEND_DIR / "data" / "conversations.db")

    def test_relative_path_from_env_is_resolved_to_absolute(self):
        """通过环境变量传入的相对路径会被自动解析为绝对路径"""
        s = _make_settings({
            "DATA_RAW_DIR": "data/my_raw",
            "CHROMA_PERSIST_DIR": "data/my_chroma",
        })
        assert os.path.isabs(s.DATA_RAW_DIR)
        assert os.path.isabs(s.CHROMA_PERSIST_DIR)
        assert s.DATA_RAW_DIR == str(_BACKEND_DIR / "data" / "my_raw")
        assert s.CHROMA_PERSIST_DIR == str(_BACKEND_DIR / "data" / "my_chroma")

    def test_absolute_path_from_env_is_preserved(self):
        """通过环境变量传入的绝对路径被保留（可能经过 resolve）"""
        s = _make_settings({"DATA_RAW_DIR": "/var/tmp/custom_data"})
        assert os.path.isabs(s.DATA_RAW_DIR)
        assert "custom_data" in s.DATA_RAW_DIR

    def test_env_file_with_relative_paths_are_resolved(self):
        """从 .env 文件加载的相对路径也会被解析为绝对路径"""
        import tempfile

        from app.config import Settings

        # 创建临时 .env 文件，使用相对路径
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".env", delete=False
        ) as f:
            f.write("NEWAPI_API_KEY=sk-test-from-file\n")
            f.write("DASHSCOPE_API_KEY=sk-test-dashscope-file\n")
            f.write("DATA_RAW_DIR=data/from_env_file\n")
            f.write("CHROMA_PERSIST_DIR=data/chroma_from_env\n")
            tmp_path = f.name

        try:
            with mock.patch.dict(os.environ, {}, clear=True):
                s = Settings(_env_file=tmp_path)
                assert os.path.isabs(s.DATA_RAW_DIR)
                assert os.path.isabs(s.CHROMA_PERSIST_DIR)
                assert s.DATA_RAW_DIR == str(_BACKEND_DIR / "data" / "from_env_file")
                assert s.CHROMA_PERSIST_DIR == str(
                    _BACKEND_DIR / "data" / "chroma_from_env"
                )
                assert s.NEWAPI_API_KEY == "sk-test-from-file"
        finally:
            os.unlink(tmp_path)


class TestEnvExampleDrift:
    """.env.example 与 config.py 字段一致性"""

    def test_all_config_fields_present_in_env_example(self):
        """config.py 中每个字段都在 .env.example 中有对应条目"""
        from app.config import Settings

        env_example_path = _BACKEND_DIR / ".env.example"
        content = env_example_path.read_text()

        fields = Settings.model_fields
        for field_name in fields:
            assert field_name in content, (
                f"Field {field_name} from config.py is missing in .env.example"
            )

    def test_all_env_example_keys_exist_in_config(self):
        """.env.example 中每个 KEY= 都在 config.py 中有对应字段"""
        from app.config import Settings

        env_example_path = _BACKEND_DIR / ".env.example"
        content = env_example_path.read_text()

        env_keys = set(re.findall(r"^([A-Z_]+)=", content, re.MULTILINE))
        config_fields = set(Settings.model_fields.keys())

        extra_keys = env_keys - config_fields
        assert not extra_keys, (
            f"Keys in .env.example but not in config.py: {extra_keys}"
        )

    def test_env_example_values_match_defaults(self):
        """.env.example 中的值与 config.py 默认值一致"""
        from app.config import Settings

        env_example_path = _BACKEND_DIR / ".env.example"
        content = env_example_path.read_text()

        defaults = {
            "LLM_MODEL": "glm-5.1",
            "LLM_MAX_TOKENS": "4096",
            "LLM_TEMPERATURE": "0.7",
            "EMBEDDING_MODEL": "tongyi-embedding-vision-flash",
            "EMBEDDING_DIMENSION": "768",
            "OCR_MODEL": "qwen3.5-omni-plus",
            "API_PORT": "8000",
            "CHUNK_SIZE": "512",
            "CHUNK_OVERLAP": "50",
        }
        for key, expected_value in defaults.items():
            pattern = rf"^{key}=(.+)$"
            match = re.search(pattern, content, re.MULTILINE)
            assert match, f"Key {key} not found in .env.example"
            assert match.group(1) == expected_value, (
                f"Default mismatch for {key}: "
                f".env.example has '{match.group(1)}', expected '{expected_value}'"
            )
