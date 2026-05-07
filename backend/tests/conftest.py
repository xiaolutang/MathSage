"""
测试配置。

在 pytest 收集阶段预先加载 app.config 模块，
确保后续测试中的 from app.config import Settings
不会触发模块级 settings = Settings() 重新读取本地 .env。

加载时使用测试环境变量，而非本地 .env 文件中的值。
"""

import os
import sys
from unittest import mock

# 将 backend 目录加入路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# 预先用测试环境变量加载 app.config 模块
# 这样 Settings class 和 settings 实例都已缓存
# 后续测试中 from app.config import Settings 不会重新执行模块级代码
_test_env = {
    "NEWAPI_API_KEY": "sk-test-key-for-conftest",
    "DASHSCOPE_API_KEY": "sk-test-dashscope-for-conftest",
}
with mock.patch.dict(os.environ, _test_env, clear=True):
    import app.config  # noqa: F401
