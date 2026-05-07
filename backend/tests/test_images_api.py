"""
Images API 测试。

覆盖：
  - 正常图片返回（PNG 文件）
  - Content-Type 正确设置
  - 不存在的书籍返回 404
  - 不存在的页码返回 404
  - URL 编码的书名正确处理

契约: GET /api/images/{book}/{page}
Response: PNG image file
404 if not found
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest
from fastapi.testclient import TestClient

# 确保 backend 目录在路径中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _create_test_client_with_images(tmp_images_dir: str):
    """在测试环境变量下创建 FastAPI TestClient，使用临时图片目录。"""
    test_env = {
        "NEWAPI_API_KEY": "sk-test-key",
        "DASHSCOPE_API_KEY": "sk-test-dashscope",
        "DATA_IMAGES_DIR": tmp_images_dir,
        "CORS_ORIGINS": '["http://localhost:5173"]',
    }
    with mock.patch.dict(os.environ, test_env, clear=True):
        import importlib
        import app.config as config_mod
        importlib.reload(config_mod)
        # reload images 路由以使用新的 DATA_IMAGES_DIR
        import app.api.routes.images as images_mod
        importlib.reload(images_mod)
        import app.main as main_mod
        importlib.reload(main_mod)
        return TestClient(main_mod.app)


# ---------------------------------------------------------------------------
# 测试固件
# ---------------------------------------------------------------------------

@pytest.fixture
def images_dir():
    """创建带有测试图片的临时目录。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        # 创建一本书的目录
        book_dir = Path(tmpdir) / "测试书"
        book_dir.mkdir()

        # 创建一个简单的 PNG 文件（1x1 像素最小 PNG）
        # 最小有效 PNG: 8字节签名 + IHDR + IDAT + IEND
        import struct
        import zlib

        # PNG 签名
        png_sig = b'\x89PNG\r\n\x1a\n'

        # IHDR chunk: width=1, height=1, bit_depth=8, color_type=2(RGB)
        ihdr_data = struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0)
        ihdr_crc = zlib.crc32(b'IHDR' + ihdr_data) & 0xffffffff
        ihdr = struct.pack('>I', 13) + b'IHDR' + ihdr_data + struct.pack('>I', ihdr_crc)

        # IDAT chunk: 一行像素 [R, G, B] + filter byte 0
        raw_data = b'\x00\xff\x00\x00'  # filter=0, R=255, G=0, B=0
        compressed = zlib.compress(raw_data)
        idat_crc = zlib.crc32(b'IDAT' + compressed) & 0xffffffff
        idat = struct.pack('>I', len(compressed)) + b'IDAT' + compressed + struct.pack('>I', idat_crc)

        # IEND chunk
        iend_crc = zlib.crc32(b'IEND') & 0xffffffff
        iend = struct.pack('>I', 0) + b'IEND' + struct.pack('>I', iend_crc)

        png_content = png_sig + ihdr + idat + iend

        # 页码文件
        (book_dir / "page_1.png").write_bytes(png_content)
        (book_dir / "page_5.png").write_bytes(png_content)
        # 故意创建 page_0.png 以验证即使文件存在也拒绝 page <= 0
        (book_dir / "page_0.png").write_bytes(png_content)

        yield tmpdir


@pytest.fixture
def client(images_dir):
    """创建使用临时图片目录的 TestClient。"""
    return _create_test_client_with_images(images_dir)


# ===========================================================================
# 1. 正常图片返回
# ===========================================================================

class TestImageNormalReturn:
    """测试正常图片返回。"""

    def test_returns_200_for_existing_image(self, client):
        """存在的图片应返回 200。"""
        response = client.get("/api/images/%E6%B5%8B%E8%AF%95%E4%B9%A6/1")
        assert response.status_code == 200

    def test_returns_image_content(self, client):
        """应返回实际的图片二进制内容。"""
        response = client.get("/api/images/%E6%B5%8B%E8%AF%95%E4%B9%A6/1")
        assert len(response.content) > 0
        # PNG 文件应以 89 50 4E 47 开头
        assert response.content[:4] == b'\x89PNG'

    def test_returns_200_for_page_5(self, client):
        """页码 5 存在时也应返回 200。"""
        response = client.get("/api/images/%E6%B5%8B%E8%AF%95%E4%B9%A6/5")
        assert response.status_code == 200

    def test_handles_url_encoded_book_name(self, client):
        """URL 编码的书名应正确解码（测试书 = %E6%B5%8B%E8%AF%95%E4%B9%A6）。"""
        response = client.get("/api/images/%E6%B5%8B%E8%AF%95%E4%B9%A6/1")
        assert response.status_code == 200


# ===========================================================================
# 2. Content-Type 正确设置
# ===========================================================================

class TestImageContentType:
    """测试 Content-Type 头正确设置。"""

    def test_content_type_is_image_png(self, client):
        """Content-Type 应为 image/png。"""
        response = client.get("/api/images/%E6%B5%8B%E8%AF%95%E4%B9%A6/1")
        assert response.status_code == 200
        assert "image/png" in response.headers.get("content-type", "")


# ===========================================================================
# 3. 不存在的图片返回 404
# ===========================================================================

class TestImageNotFound:
    """测试不存在的图片返回 404。"""

    def test_404_for_nonexistent_book(self, client):
        """不存在的书名应返回 404。"""
        response = client.get("/api/images/%E4%B8%8D%E5%AD%98%E5%9C%A8%E7%9A%84%E4%B9%A6/1")
        assert response.status_code == 404

    def test_404_for_nonexistent_page(self, client):
        """存在的书但页码不存在时应返回 404。"""
        response = client.get("/api/images/%E6%B5%8B%E8%AF%95%E4%B9%A6/999")
        assert response.status_code == 404

    def test_404_for_page_0(self, client):
        """页码 0 不存在时应返回 404。"""
        response = client.get("/api/images/%E6%B5%8B%E8%AF%95%E4%B9%A6/0")
        assert response.status_code == 404

    def test_404_for_negative_page(self, client):
        """负页码应返回 404。"""
        response = client.get("/api/images/%E6%B5%8B%E8%AF%95%E4%B9%A6/-1")
        assert response.status_code == 404
