"""
run_l3_experiments.py 单元测试。

mock 掉 subprocess / httpx / 文件操作，测试：
  - .env 恢复
  - 健康检查失败
  - eval_l3 返回空结果
  - SIGINT 中断恢复
  - 部署失败恢复
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import httpx
import pytest

# 将 backend 加入 path
BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from scripts.run_l3_experiments import (
    EnvManager,
    ExperimentResult,
    EXPERIMENTS,
    _register_restore_handler,
    _restore_on_exit,
    extract_metrics,
    health_check,
    print_comparison_table,
    run_deploy,
    run_eval_l3,
    run_single_experiment,
    save_comparison_json,
    select_best_config,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_env_file(tmp_path):
    """创建一个临时 .env 文件。"""
    env_content = textwrap.dedent("""\
        RERANK_TOP_K=12
        SOURCE_KEY_MAX_PER=0
        PROMOTE_SCORE_RATIO=0.4
        NEWAPI_API_KEY=test-key
    """)
    env_path = tmp_path / ".env"
    env_path.write_text(env_content, encoding="utf-8")
    return env_path


@pytest.fixture
def env_manager(tmp_env_file):
    """创建 EnvManager 实例。"""
    return EnvManager(tmp_env_file)


# ---------------------------------------------------------------------------
# EnvManager 测试
# ---------------------------------------------------------------------------

class TestEnvManager:
    def test_backup_creates_copy(self, env_manager, tmp_env_file):
        env_manager.backup()
        assert env_manager.backup_path.exists()
        assert env_manager.backup_path.read_text() == tmp_env_file.read_text()

    def test_restore_restores_content(self, env_manager, tmp_env_file):
        original = tmp_env_file.read_text()
        env_manager.backup()

        # 修改 .env
        tmp_env_file.write_text("MODIFIED=true\n", encoding="utf-8")
        assert tmp_env_file.read_text() != original

        # 恢复
        env_manager.restore()
        assert tmp_env_file.read_text() == original

    def test_restore_removes_backup(self, env_manager):
        env_manager.backup()
        assert env_manager.backup_path.exists()

        env_manager.restore()
        assert not env_manager.backup_path.exists()

    def test_restore_idempotent(self, env_manager):
        env_manager.backup()
        env_manager.restore()
        # 第二次恢复不会崩溃
        env_manager.restore()

    def test_backup_restore_cycle_repeats(self, env_manager, tmp_env_file):
        """backup() → restore() → backup() → restore() 循环正常工作。"""
        original = tmp_env_file.read_text()
        env_manager.backup()
        tmp_env_file.write_text("FIRST=true\n", encoding="utf-8")
        env_manager.restore()
        assert tmp_env_file.read_text() == original

        # 第二轮 backup/update/restore
        env_manager.backup()
        tmp_env_file.write_text("SECOND=true\n", encoding="utf-8")
        env_manager.restore()
        assert tmp_env_file.read_text() == original

    def test_update_config_modifies_existing(self, env_manager, tmp_env_file):
        env_manager.update_config({"RERANK_TOP_K": 18})
        content = tmp_env_file.read_text()
        assert "RERANK_TOP_K=18" in content
        assert "SOURCE_KEY_MAX_PER=0" in content

    def test_update_config_appends_new(self, env_manager, tmp_env_file):
        env_manager.update_config({"NEW_CONFIG_KEY": 42})
        content = tmp_env_file.read_text()
        assert "NEW_CONFIG_KEY=42" in content

    def test_update_config_multiple_keys(self, env_manager, tmp_env_file):
        env_manager.update_config({
            "RERANK_TOP_K": 18,
            "SOURCE_KEY_MAX_PER": 3,
            "PROMOTE_SCORE_RATIO": 0.3,
        })
        content = tmp_env_file.read_text()
        assert "RERANK_TOP_K=18" in content
        assert "SOURCE_KEY_MAX_PER=3" in content
        assert "PROMOTE_SCORE_RATIO=0.3" in content

    def test_backup_and_restore_preserves_exactly(self, env_manager, tmp_env_file):
        original = tmp_env_file.read_text()
        env_manager.backup()
        env_manager.update_config({"RERANK_TOP_K": 999})
        assert tmp_env_file.read_text() != original

        env_manager.restore()
        assert tmp_env_file.read_text() == original


# ---------------------------------------------------------------------------
# 健康检查测试
# ---------------------------------------------------------------------------

class TestHealthCheck:
    @patch("scripts.run_l3_experiments.httpx.get")
    def test_health_check_success(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"status": "healthy"}
        mock_get.return_value = mock_resp

        assert health_check("http://localhost:8000", max_retries=1) is True

    @patch("scripts.run_l3_experiments.httpx.get")
    def test_health_check_connection_error(self, mock_get):
        mock_get.side_effect = httpx.ConnectError("refused")
        assert health_check("http://localhost:8000", max_retries=2, interval=0.01) is False

    @patch("scripts.run_l3_experiments.httpx.get")
    def test_health_check_timeout(self, mock_get):
        mock_get.side_effect = httpx.TimeoutException("timeout")
        assert health_check("http://localhost:8000", max_retries=2, interval=0.01) is False

    @patch("scripts.run_l3_experiments.httpx.get")
    def test_health_check_500_then_200(self, mock_get):
        """第一次 500，第二次 200 healthy，应该通过。"""
        mock_resp_500 = MagicMock()
        mock_resp_500.status_code = 500
        mock_resp_500.json.return_value = {"error": "internal"}

        mock_resp_200 = MagicMock()
        mock_resp_200.status_code = 200
        mock_resp_200.json.return_value = {"status": "healthy"}

        mock_get.side_effect = [mock_resp_500, mock_resp_200]
        assert health_check("http://localhost:8000", max_retries=3, interval=0.01) is True

    @patch("scripts.run_l3_experiments.httpx.get")
    def test_health_check_degraded_fails(self, mock_get):
        """status=degraded 应该不通过健康检查。"""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"status": "degraded"}
        mock_get.return_value = mock_resp
        assert health_check("http://localhost:8000", max_retries=2, interval=0.01) is False

    @patch("scripts.run_l3_experiments.httpx.get")
    def test_health_check_healthy_passes(self, mock_get):
        """status=healthy 应该通过健康检查。"""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"status": "healthy", "chroma_connected": True, "llm_available": True}
        mock_get.return_value = mock_resp
        assert health_check("http://localhost:8000", max_retries=2, interval=0.01) is True


# ---------------------------------------------------------------------------
# 部署测试
# ---------------------------------------------------------------------------

class TestRunDeploy:
    @patch("scripts.run_l3_experiments.subprocess.run")
    def test_deploy_success(self, mock_run, tmp_path):
        mock_run.return_value = MagicMock(returncode=0)
        deploy_sh = tmp_path / "deploy" / "deploy.sh"
        deploy_sh.parent.mkdir(parents=True)
        deploy_sh.write_text("#!/bin/bash\necho ok")
        assert run_deploy(tmp_path) is True

    @patch("scripts.run_l3_experiments.subprocess.run")
    def test_deploy_failure(self, mock_run, tmp_path):
        mock_run.return_value = MagicMock(returncode=1, stderr="build error")
        deploy_sh = tmp_path / "deploy" / "deploy.sh"
        deploy_sh.parent.mkdir(parents=True)
        deploy_sh.write_text("#!/bin/bash\necho ok")
        assert run_deploy(tmp_path) is False

    @patch("scripts.run_l3_experiments.subprocess.run")
    def test_deploy_timeout(self, mock_run, tmp_path):
        mock_run.side_effect = subprocess.TimeoutExpired(cmd="bash", timeout=300)
        deploy_sh = tmp_path / "deploy" / "deploy.sh"
        deploy_sh.parent.mkdir(parents=True)
        deploy_sh.write_text("#!/bin/bash\necho ok")
        assert run_deploy(tmp_path) is False

    def test_deploy_script_missing(self, tmp_path):
        assert run_deploy(tmp_path) is False


# ---------------------------------------------------------------------------
# eval_l3 测试
# ---------------------------------------------------------------------------

class TestRunEvalL3:
    @patch("scripts.run_l3_experiments.subprocess.run")
    def test_eval_success(self, mock_run, tmp_path):
        """eval_l3 正常执行并输出 JSON。"""
        # 创建假的 eval_l3.py 脚本
        scripts_dir = tmp_path / "scripts"
        scripts_dir.mkdir()
        (scripts_dir / "eval_l3.py").write_text("# mock")

        output_path = tmp_path / "result.json"
        eval_data = {
            "stats": {
                "valid_samples": 10,
                "context_recall": 0.85,
                "context_noise_ratio": 0.2,
            },
            "samples": [],
        }
        output_path.write_text(json.dumps(eval_data), encoding="utf-8")

        mock_run.return_value = MagicMock(returncode=0)

        result = run_eval_l3(
            dataset="test.json",
            endpoint="http://localhost:8000",
            output_path=output_path,
            backend_dir=tmp_path,
        )
        assert result is not None
        assert result["stats"]["valid_samples"] == 10

    @patch("scripts.run_l3_experiments.subprocess.run")
    def test_eval_returns_empty_result(self, mock_run, tmp_path):
        """eval_l3 返回空结果时不崩溃。"""
        # 创建假的 eval_l3.py 脚本
        scripts_dir = tmp_path / "scripts"
        scripts_dir.mkdir()
        (scripts_dir / "eval_l3.py").write_text("# mock")

        output_path = tmp_path / "result.json"
        eval_data = {"stats": {"valid_samples": 0}, "samples": []}
        output_path.write_text(json.dumps(eval_data), encoding="utf-8")

        mock_run.return_value = MagicMock(returncode=0)

        result = run_eval_l3(
            dataset="test.json",
            endpoint="http://localhost:8000",
            output_path=output_path,
            backend_dir=tmp_path,
        )
        assert result is not None
        assert result["stats"]["valid_samples"] == 0

    @patch("scripts.run_l3_experiments.subprocess.run")
    def test_eval_failure_returns_none(self, mock_run, tmp_path):
        """eval_l3 执行失败返回 None。"""
        scripts_dir = tmp_path / "scripts"
        scripts_dir.mkdir()
        (scripts_dir / "eval_l3.py").write_text("# mock")

        mock_run.return_value = MagicMock(returncode=1, stderr="error")
        output_path = tmp_path / "result.json"

        result = run_eval_l3(
            dataset="test.json",
            endpoint="http://localhost:8000",
            output_path=output_path,
            backend_dir=tmp_path,
        )
        assert result is None

    @patch("scripts.run_l3_experiments.subprocess.run")
    def test_eval_timeout_returns_none(self, mock_run, tmp_path):
        """eval_l3 超时返回 None。"""
        scripts_dir = tmp_path / "scripts"
        scripts_dir.mkdir()
        (scripts_dir / "eval_l3.py").write_text("# mock")

        mock_run.side_effect = subprocess.TimeoutExpired(cmd="python", timeout=600)
        output_path = tmp_path / "result.json"

        result = run_eval_l3(
            dataset="test.json",
            endpoint="http://localhost:8000",
            output_path=output_path,
            backend_dir=tmp_path,
        )
        assert result is None

    @patch("scripts.run_l3_experiments.subprocess.run")
    def test_eval_output_missing_returns_none(self, mock_run, tmp_path):
        """eval_l3 成功但输出文件不存在返回 None。"""
        scripts_dir = tmp_path / "scripts"
        scripts_dir.mkdir()
        (scripts_dir / "eval_l3.py").write_text("# mock")

        mock_run.return_value = MagicMock(returncode=0)
        # 不创建 output 文件
        output_path = tmp_path / "nonexistent" / "result.json"

        result = run_eval_l3(
            dataset="test.json",
            endpoint="http://localhost:8000",
            output_path=output_path,
            backend_dir=tmp_path,
        )
        assert result is None

    def test_eval_script_missing(self, tmp_path):
        """eval_l3.py 不存在时返回 None。"""
        result = run_eval_l3(
            dataset="test.json",
            endpoint="http://localhost:8000",
            output_path=tmp_path / "result.json",
            backend_dir=tmp_path,  # 没有 scripts/eval_l3.py
        )
        assert result is None


# ---------------------------------------------------------------------------
# 指标提取测试
# ---------------------------------------------------------------------------

class TestExtractMetrics:
    def test_extract_from_full_data(self):
        eval_data = {
            "stats": {
                "context_recall": 0.75,
                "context_noise_ratio": 0.3,
                "rerank_hit_rate": 0.8,
                "avg_chunks": 9.5,
                "any_mode": {
                    "context_recall": 0.78,
                    "context_noise_ratio": 0.25,
                },
                "all_mode": {
                    "evidence_coverage": 0.6,
                    "context_recall": 0.65,
                    "context_noise_ratio": 0.35,
                },
                "valid_samples": 10,
            },
            "samples": [{"skip_reason": None}] * 10,
        }
        metrics = extract_metrics(eval_data)
        assert metrics["context_recall"] == 0.75
        assert metrics["all_evidence_coverage"] == 0.6
        assert metrics["cr_any"] == 0.78
        assert metrics["cr_all"] == 0.65
        assert metrics["noise_any"] == 0.25
        assert metrics["noise_all"] == 0.35
        assert metrics["avg_chunks"] == 9.5

    def test_extract_from_minimal_data(self):
        eval_data = {"stats": {}, "samples": []}
        metrics = extract_metrics(eval_data)
        assert metrics["context_recall"] is None
        assert metrics["all_evidence_coverage"] is None

    def test_extract_no_all_mode(self):
        eval_data = {
            "stats": {
                "context_recall": 0.5,
                "any_mode": {"context_recall": 0.55},
                "avg_chunks": 7.2,
            },
            "samples": [{"skip_reason": None}] * 5,
        }
        metrics = extract_metrics(eval_data)
        assert metrics["context_recall"] == 0.5
        assert metrics["cr_all"] is None
        assert metrics["all_evidence_coverage"] is None
        assert metrics["avg_chunks"] == 7.2

    def test_extract_avg_chunks_from_stats(self):
        """eval_l3 v2+ 输出 stats.avg_chunks，extract_metrics 应直接提取。"""
        eval_data = {
            "stats": {
                "context_recall": 0.5,
                "avg_chunks": 8.3,
            },
            "samples": [],
        }
        metrics = extract_metrics(eval_data)
        assert metrics["avg_chunks"] == 8.3

    def test_extract_avg_chunks_missing(self):
        """旧版 eval_l3 不输出 avg_chunks 时返回 None。"""
        eval_data = {
            "stats": {
                "context_recall": 0.5,
            },
            "samples": [],
        }
        metrics = extract_metrics(eval_data)
        assert metrics["avg_chunks"] is None


# ---------------------------------------------------------------------------
# 单组实验集成测试（mock 全部外部依赖）
# ---------------------------------------------------------------------------

class TestRunSingleExperiment:
    @patch("scripts.run_l3_experiments.run_eval_l3")
    @patch("scripts.run_l3_experiments.health_check")
    @patch("scripts.run_l3_experiments.run_deploy")
    def test_skip_deploy_mode_baseline(self, mock_deploy, mock_health, mock_eval, tmp_env_file):
        """--skip-deploy 模式跑 baseline，验证 .env 恢复。"""
        env_mgr = EnvManager(tmp_env_file)
        env_mgr.backup()

        mock_health.return_value = True
        mock_eval.return_value = {
            "stats": {
                "valid_samples": 5,
                "context_recall": 0.8,
                "context_noise_ratio": 0.2,
                "rerank_hit_rate": 0.9,
                "any_mode": {"context_recall": 0.85, "context_noise_ratio": 0.15},
                "all_mode": {"evidence_coverage": 0.7, "context_recall": 0.75, "context_noise_ratio": 0.25},
            },
            "samples": [{"skip_reason": None}] * 5,
        }

        args = MagicMock(
            skip_deploy=True,
            endpoint="http://localhost:8000",
            dataset="test.json",
            health_timeout=10.0,
            health_retries=2,
            health_interval=3.0,
        )
        backend_dir = tmp_env_file.parent
        project_root = backend_dir.parent

        original_content = tmp_env_file.read_text()
        result = run_single_experiment(
            name="Baseline",
            config=EXPERIMENTS["Baseline"],
            env_mgr=env_mgr,
            args=args,
            backend_dir=backend_dir,
            project_root=project_root,
        )

        assert result.status == "success"
        assert result.context_recall == 0.8
        # --skip-deploy 模式下 .env 不被修改
        assert tmp_env_file.read_text() == original_content

        # deploy 没有被调用
        mock_deploy.assert_not_called()

    @patch("scripts.run_l3_experiments.health_check")
    @patch("scripts.run_l3_experiments.run_deploy")
    def test_skip_deploy_health_check_fail(self, mock_deploy, mock_health, tmp_env_file):
        """--skip-deploy 模式下健康检查失败返回 failed。"""
        env_mgr = EnvManager(tmp_env_file)
        env_mgr.backup()

        mock_health.return_value = False  # 健康检查失败

        args = MagicMock(
            skip_deploy=True,
            endpoint="http://localhost:8000",
            dataset="test.json",
            health_timeout=5.0,
            health_retries=2,
            health_interval=0.01,
        )
        backend_dir = tmp_env_file.parent
        project_root = backend_dir.parent

        result = run_single_experiment(
            name="Baseline",
            config=EXPERIMENTS["Baseline"],
            env_mgr=env_mgr,
            args=args,
            backend_dir=backend_dir,
            project_root=project_root,
        )

        assert result.status == "failed"
        assert result.error == "health_check_timeout"
        mock_deploy.assert_not_called()

    @patch("scripts.run_l3_experiments.run_eval_l3")
    @patch("scripts.run_l3_experiments.health_check")
    @patch("scripts.run_l3_experiments.run_deploy")
    def test_health_check_fail_records_error(self, mock_deploy, mock_health, mock_eval, tmp_env_file):
        """健康检查超时时跳过该实验并记录错误。"""
        env_mgr = EnvManager(tmp_env_file)
        env_mgr.backup()

        mock_deploy.return_value = True
        mock_health.return_value = False  # 健康检查失败

        args = MagicMock(
            skip_deploy=False,
            endpoint="http://localhost:8000",
            dataset="test.json",
            health_timeout=5.0,
            health_retries=1,
            health_interval=0.01,
        )
        backend_dir = tmp_env_file.parent
        project_root = backend_dir.parent

        result = run_single_experiment(
            name="A",
            config=EXPERIMENTS["A"],
            env_mgr=env_mgr,
            args=args,
            backend_dir=backend_dir,
            project_root=project_root,
        )

        assert result.status == "failed"
        assert result.error == "health_check_timeout"
        # eval_l3 不应该被调用
        mock_eval.assert_not_called()

        # .env 仍可恢复
        original = tmp_env_file.read_text()
        env_mgr.restore()
        assert tmp_env_file.read_text() == original

    @patch("scripts.run_l3_experiments.run_eval_l3")
    @patch("scripts.run_l3_experiments.health_check")
    @patch("scripts.run_l3_experiments.run_deploy")
    def test_eval_returns_none_records_failed(self, mock_deploy, mock_health, mock_eval, tmp_env_file):
        """eval_l3 返回空结果时不崩溃，记为 failed。"""
        env_mgr = EnvManager(tmp_env_file)
        env_mgr.backup()

        mock_deploy.return_value = True
        mock_health.return_value = True
        mock_eval.return_value = None  # 空结果

        args = MagicMock(
            skip_deploy=False,
            endpoint="http://localhost:8000",
            dataset="test.json",
            health_timeout=5.0,
            health_retries=1,
            health_interval=0.01,
        )
        backend_dir = tmp_env_file.parent
        project_root = backend_dir.parent

        result = run_single_experiment(
            name="B",
            config=EXPERIMENTS["B"],
            env_mgr=env_mgr,
            args=args,
            backend_dir=backend_dir,
            project_root=project_root,
        )

        assert result.status == "failed"
        assert result.error == "eval_l3_failed"

    @patch("scripts.run_l3_experiments.run_eval_l3")
    @patch("scripts.run_l3_experiments.health_check")
    @patch("scripts.run_l3_experiments.run_deploy")
    def test_eval_empty_result_records_failed(self, mock_deploy, mock_health, mock_eval, tmp_env_file):
        """eval_l3 返回空结果（valid_samples=0）时标记为 failed。"""
        env_mgr = EnvManager(tmp_env_file)
        env_mgr.backup()

        mock_deploy.return_value = True
        mock_health.return_value = True
        mock_eval.return_value = {
            "stats": {"valid_samples": 0, "total_samples": 0},
            "samples": [],
        }

        args = MagicMock(
            skip_deploy=False,
            endpoint="http://localhost:8000",
            dataset="test.json",
            health_timeout=5.0,
            health_retries=1,
            health_interval=0.01,
        )
        backend_dir = tmp_env_file.parent
        project_root = backend_dir.parent

        result = run_single_experiment(
            name="D",
            config=EXPERIMENTS["D"],
            env_mgr=env_mgr,
            args=args,
            backend_dir=backend_dir,
            project_root=project_root,
        )

        assert result.status == "failed"
        assert result.error == "eval_l3_empty_result"

    @patch("scripts.run_l3_experiments.run_eval_l3")
    @patch("scripts.run_l3_experiments.health_check")
    @patch("scripts.run_l3_experiments.run_deploy")
    def test_deploy_fail_env_restored(self, mock_deploy, mock_health, mock_eval, tmp_env_file):
        """部署失败时 .env 仍恢复，不阻塞后续实验。"""
        env_mgr = EnvManager(tmp_env_file)
        env_mgr.backup()

        mock_deploy.return_value = False  # 部署失败

        args = MagicMock(
            skip_deploy=False,
            endpoint="http://localhost:8000",
            dataset="test.json",
            health_timeout=5.0,
            health_retries=1,
            health_interval=0.01,
        )
        backend_dir = tmp_env_file.parent
        project_root = backend_dir.parent

        original_content = tmp_env_file.read_text()
        result = run_single_experiment(
            name="C",
            config=EXPERIMENTS["C"],
            env_mgr=env_mgr,
            args=args,
            backend_dir=backend_dir,
            project_root=project_root,
        )

        assert result.status == "failed"
        assert result.error == "deploy_failed"

        # 部署失败后 .env 自动恢复（finally 路径）
        assert tmp_env_file.read_text() == original_content

    @patch("scripts.run_l3_experiments.run_eval_l3")
    @patch("scripts.run_l3_experiments.health_check")
    @patch("scripts.run_l3_experiments.run_deploy")
    def test_multi_experiment_env_restore(
        self, mock_deploy, mock_health, mock_eval, tmp_env_file
    ):
        """多实验场景：每个实验后 .env 都恢复，后续实验不残留前一个配置。"""
        env_mgr = EnvManager(tmp_env_file)
        env_mgr.backup()

        mock_deploy.return_value = True
        mock_health.return_value = True
        mock_eval.return_value = {
            "stats": {
                "valid_samples": 5,
                "context_recall": 0.8,
                "context_noise_ratio": 0.2,
                "rerank_hit_rate": 0.9,
                "avg_chunks": 7.5,
                "any_mode": {"context_recall": 0.85, "context_noise_ratio": 0.15},
                "all_mode": {"evidence_coverage": 0.7, "context_recall": 0.75, "context_noise_ratio": 0.25},
            },
            "samples": [{"skip_reason": None}] * 5,
        }

        args = MagicMock(
            skip_deploy=False,
            endpoint="http://localhost:8000",
            dataset="test.json",
            health_timeout=5.0,
            health_retries=1,
            health_interval=0.01,
        )
        backend_dir = tmp_env_file.parent
        project_root = backend_dir.parent
        original_content = tmp_env_file.read_text()

        # 实验 1
        result1 = run_single_experiment(
            name="Baseline", config=EXPERIMENTS["Baseline"],
            env_mgr=env_mgr, args=args,
            backend_dir=backend_dir, project_root=project_root,
        )
        assert result1.status == "success"
        assert tmp_env_file.read_text() == original_content

        # 实验 2
        result2 = run_single_experiment(
            name="A", config=EXPERIMENTS["A"],
            env_mgr=env_mgr, args=args,
            backend_dir=backend_dir, project_root=project_root,
        )
        assert result2.status == "success"
        assert tmp_env_file.read_text() == original_content


# ---------------------------------------------------------------------------
# 信号中断测试
# ---------------------------------------------------------------------------

class TestSignalHandler:
    def test_restore_on_exit_called(self, tmp_env_file):
        """atexit 注册后调用 _restore_on_exit 能恢复 .env。"""
        env_mgr = EnvManager(tmp_env_file)
        env_mgr.backup()

        original = tmp_env_file.read_text()
        tmp_env_file.write_text("MODIFIED=true\n")

        # 手动模拟 atexit 调用
        import scripts.run_l3_experiments as mod
        mod._env_manager = env_mgr
        _restore_on_exit()

        assert tmp_env_file.read_text() == original

    def test_signal_handler_restores_env(self, tmp_env_file):
        """SIGINT handler 会恢复 .env。"""
        import scripts.run_l3_experiments as mod

        env_mgr = EnvManager(tmp_env_file)
        env_mgr.backup()

        original = tmp_env_file.read_text()
        tmp_env_file.write_text("MODIFIED=true\n")

        # 设置全局 _env_manager
        old_mgr = mod._env_manager
        mod._env_manager = env_mgr

        try:
            # 模拟信号处理器直接调用（不真的发送信号）
            with pytest.raises(SystemExit):
                mod._signal_handler(signal.SIGINT, None)

            assert tmp_env_file.read_text() == original
        finally:
            mod._env_manager = old_mgr

    def test_signal_handler_sigterm(self, tmp_env_file):
        """SIGTERM handler 也能恢复 .env。"""
        import scripts.run_l3_experiments as mod

        env_mgr = EnvManager(tmp_env_file)
        env_mgr.backup()

        original = tmp_env_file.read_text()
        tmp_env_file.write_text("MODIFIED=true\n")

        old_mgr = mod._env_manager
        mod._env_manager = env_mgr

        try:
            with pytest.raises(SystemExit):
                mod._signal_handler(signal.SIGTERM, None)

            assert tmp_env_file.read_text() == original
        finally:
            mod._env_manager = old_mgr


# ---------------------------------------------------------------------------
# 对比输出测试
# ---------------------------------------------------------------------------

class TestComparisonOutput:
    def test_print_comparison_table(self, capsys):
        results = [
            ExperimentResult(
                name="Baseline", status="success",
                config={"RERANK_TOP_K": 12},
                context_recall=0.75,
                all_evidence_coverage=0.6,
                context_noise_ratio=0.3,
                hit_rate=0.8,
                cr_any=0.78,
                cr_all=0.65,
                noise_any=0.25,
                noise_all=0.35,
                avg_chunks=10.0,
            ),
            ExperimentResult(
                name="A", status="failed",
                config={"RERANK_TOP_K": 18},
                error="eval_l3_failed",
            ),
        ]
        print_comparison_table(results)
        output = capsys.readouterr().out
        assert "Baseline" in output
        assert "A" in output
        assert "failed" in output

    def test_save_comparison_json(self, tmp_path):
        results = [
            ExperimentResult(
                name="Baseline", status="success",
                config={"RERANK_TOP_K": 12, "SOURCE_KEY_MAX_PER": 0, "PROMOTE_SCORE_RATIO": 0.4},
                context_recall=0.75,
                elapsed_seconds=120.5,
            ),
        ]
        output_path = tmp_path / "l3_comparison.json"
        save_comparison_json(results, output_path)

        assert output_path.exists()
        data = json.loads(output_path.read_text(encoding="utf-8"))
        assert len(data["experiments"]) == 1
        exp = data["experiments"][0]
        assert exp["name"] == "Baseline"
        assert exp["status"] == "success"
        assert "config" in exp
        assert exp["config"]["RERANK_TOP_K"] == 12
        assert exp["config"]["SOURCE_KEY_MAX_PER"] == 0
        assert exp["config"]["PROMOTE_SCORE_RATIO"] == 0.4
        assert "metrics" in exp

    def test_save_comparison_with_error(self, tmp_path):
        results = [
            ExperimentResult(
                name="C", status="failed",
                config={"RERANK_TOP_K": 18},
                error="health_check_timeout",
            ),
        ]
        output_path = tmp_path / "l3_comparison.json"
        save_comparison_json(results, output_path)

        data = json.loads(output_path.read_text(encoding="utf-8"))
        exp = data["experiments"][0]
        assert exp["error"] == "health_check_timeout"


# ---------------------------------------------------------------------------
# 实验矩阵完整性测试
# ---------------------------------------------------------------------------

class TestExperimentMatrix:
    def test_all_experiments_defined(self):
        assert set(EXPERIMENTS.keys()) == {"Baseline", "A", "B", "C", "D"}

    def test_each_experiment_has_required_keys(self):
        for name, config in EXPERIMENTS.items():
            assert "RERANK_TOP_K" in config, f"{name} missing RERANK_TOP_K"
            assert "SOURCE_KEY_MAX_PER" in config, f"{name} missing SOURCE_KEY_MAX_PER"
            assert "PROMOTE_SCORE_RATIO" in config, f"{name} missing PROMOTE_SCORE_RATIO"

    def test_baseline_config(self):
        b = EXPERIMENTS["Baseline"]
        assert b["RERANK_TOP_K"] == 12
        assert b["SOURCE_KEY_MAX_PER"] == 0
        assert b["PROMOTE_SCORE_RATIO"] == 0.4


# ---------------------------------------------------------------------------
# 最优配置选型测试
# ---------------------------------------------------------------------------

class TestSelectBestConfig:
    """测试 select_best_config() 排名选型逻辑。"""

    @staticmethod
    def _make_result(
        name: str,
        cr: float | None = 0.82,
        evc: float | None = 0.5,
        noise: float | None = 0.6,
        status: str = "success",
        config: dict | None = None,
    ) -> ExperimentResult:
        return ExperimentResult(
            name=name,
            status=status,
            config=config or EXPERIMENTS.get(name, {}),
            context_recall=cr,
            all_evidence_coverage=evc,
            context_noise_ratio=noise,
        )

    def test_all_five_success_pick_highest_evc(self):
        """5 组全部成功，选 ALL EVC 最高的。"""
        results = [
            self._make_result("Baseline", cr=0.82, evc=0.54, noise=0.62),
            self._make_result("A", cr=0.84, evc=0.60, noise=0.64),
            self._make_result("B", cr=0.85, evc=0.72, noise=0.58),
            self._make_result("C", cr=0.83, evc=0.65, noise=0.55),
            self._make_result("D", cr=0.84, evc=0.68, noise=0.60),
        ]
        best = select_best_config(results)
        assert best is not None
        assert best.name == "B"  # ALL EVC 0.72 最高

    def test_failed_experiments_excluded(self):
        """失败的实验从排序中排除。"""
        results = [
            self._make_result("Baseline", cr=0.82, evc=0.54, noise=0.62),
            self._make_result("A", cr=0.84, evc=0.70, noise=0.60, status="failed"),
            self._make_result("B", cr=0.85, evc=0.60, noise=0.58),
        ]
        best = select_best_config(results)
        assert best is not None
        assert best.name == "B"  # A failed, excluded

    def test_all_cr_below_baseline_keeps_baseline(self):
        """所有实验 CR 低于 Baseline，保留 Baseline 配置。"""
        results = [
            self._make_result("Baseline", cr=0.82, evc=0.54, noise=0.62),
            self._make_result("A", cr=0.80, evc=0.70, noise=0.55),  # CR < Baseline
            self._make_result("B", cr=0.79, evc=0.65, noise=0.50),  # CR < Baseline
        ]
        best = select_best_config(results)
        assert best is not None
        assert best.name == "Baseline"

    def test_tie_evc_noise_uses_diversity_priority(self):
        """ALL EVC 和 Noise 相同时，按 B→C→D→A 优先。"""
        results = [
            self._make_result("Baseline", cr=0.82, evc=0.60, noise=0.55),
            self._make_result("A", cr=0.82, evc=0.60, noise=0.55),
            self._make_result("B", cr=0.82, evc=0.60, noise=0.55),
            self._make_result("C", cr=0.82, evc=0.60, noise=0.55),
            self._make_result("D", cr=0.82, evc=0.60, noise=0.55),
        ]
        best = select_best_config(results)
        assert best is not None
        assert best.name == "B"  # B highest priority

    def test_tie_b_c_d_a_order(self):
        """验证完整优先级链 B > C > D > A。"""
        results = [
            self._make_result("Baseline", cr=0.82, evc=0.60, noise=0.55),
            self._make_result("A", cr=0.82, evc=0.60, noise=0.55),
            self._make_result("C", cr=0.82, evc=0.60, noise=0.55),
            self._make_result("D", cr=0.82, evc=0.60, noise=0.55),
        ]
        best = select_best_config(results)
        assert best.name == "C"  # B absent, C next

    def test_missing_evc_excluded_from_top(self):
        """ALL EVC 缺失的组排末位。"""
        results = [
            self._make_result("Baseline", cr=0.82, evc=0.54, noise=0.62),
            self._make_result("A", cr=0.83, evc=None, noise=0.50),  # EVC 缺失
            self._make_result("B", cr=0.84, evc=0.60, noise=0.58),
        ]
        best = select_best_config(results)
        assert best.name == "B"

    def test_missing_cr_excluded(self):
        """CR 缺失的组不满足门槛。"""
        results = [
            self._make_result("Baseline", cr=0.82, evc=0.54, noise=0.62),
            self._make_result("A", cr=None, evc=0.80, noise=0.40),  # CR 缺失
        ]
        best = select_best_config(results)
        assert best.name == "Baseline"  # A 不满足门槛

    def test_no_successful_experiments(self):
        """无成功实验返回 None。"""
        results = [
            self._make_result("Baseline", status="failed"),
            self._make_result("A", status="failed"),
        ]
        best = select_best_config(results)
        assert best is None

    def test_noise_tiebreak(self):
        """ALL EVC 相同时，Noise 低的胜出。"""
        results = [
            self._make_result("Baseline", cr=0.82, evc=0.60, noise=0.62),
            self._make_result("A", cr=0.83, evc=0.65, noise=0.58),
            self._make_result("B", cr=0.84, evc=0.65, noise=0.52),  # Same EVC, lower noise
        ]
        best = select_best_config(results)
        assert best.name == "B"

    def test_baseline_always_passes_threshold(self):
        """Baseline 自身 CR 总是通过门槛。"""
        results = [
            self._make_result("Baseline", cr=0.82, evc=0.54, noise=0.62),
        ]
        best = select_best_config(results)
        assert best.name == "Baseline"

    def test_selected_with_missing_noise(self):
        """被选中的最优结果 Noise 缺失时不会崩溃。"""
        results = [
            self._make_result("Baseline", cr=0.82, evc=0.54, noise=None),
        ]
        best = select_best_config(results)
        assert best is not None
        assert best.context_noise_ratio is None  # None metric survives selection

    def test_baseline_failed_no_cr_gate(self):
        """Baseline 失败时无法建立 CR 门槛，所有成功的都是候选。"""
        results = [
            self._make_result("Baseline", cr=0.82, evc=0.54, noise=0.62, status="failed"),
            self._make_result("A", cr=0.80, evc=0.60, noise=0.55),
        ]
        best = select_best_config(results)
        assert best is not None
        assert best.name == "A"  # Baseline failed, no gate → A wins by EVC

    def test_baseline_absent_all_candidates(self):
        """无 Baseline 时所有成功的都是候选。"""
        results = [
            self._make_result("A", cr=0.84, evc=0.60, noise=0.58),
            self._make_result("B", cr=0.85, evc=0.70, noise=0.55),
        ]
        best = select_best_config(results)
        assert best is not None
        assert best.name == "B"  # No Baseline, B has highest EVC
