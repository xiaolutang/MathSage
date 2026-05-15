#!/usr/bin/env python3
"""
L3 实验矩阵运行脚本。

自动循环执行 5 组实验（Baseline / A / B / C / D），每组实验：
  1. 备份原始 .env
  2. 修改 .env 中的实验参数
  3. 部署服务（或 --skip-deploy 跳过）
  4. 健康检查
  5. 运行 eval_l3.py
  6. 收集指标
  7. 对比输出

实验矩阵:
  Baseline: RERANK_TOP_K=12, SOURCE_KEY_MAX_PER=0, PROMOTE_SCORE_RATIO=0.4
  A:        RERANK_TOP_K=18, SOURCE_KEY_MAX_PER=0, PROMOTE_SCORE_RATIO=0.4
  B:        RERANK_TOP_K=18, SOURCE_KEY_MAX_PER=3, PROMOTE_SCORE_RATIO=0.4
  C:        RERANK_TOP_K=18, SOURCE_KEY_MAX_PER=3, PROMOTE_SCORE_RATIO=0.3
  D:        RERANK_TOP_K=18, SOURCE_KEY_MAX_PER=2, PROMOTE_SCORE_RATIO=0.4

用法:
  python scripts/run_l3_experiments.py
  python scripts/run_l3_experiments.py --experiments Baseline A
  python scripts/run_l3_experiments.py --skip-deploy --experiments Baseline
  python scripts/run_l3_experiments.py --dataset evals/golden_dataset_retrieval_v1.json
"""

from __future__ import annotations

import argparse
import atexit
import json
import logging
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

# 将 backend 目录加入 Python 路径
BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import httpx

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 实验矩阵配置
# ---------------------------------------------------------------------------

EXPERIMENTS: dict[str, dict[str, Any]] = {
    "Baseline": {
        "RERANK_TOP_K": 12,
        "SOURCE_KEY_MAX_PER": 0,
        "PROMOTE_SCORE_RATIO": 0.4,
    },
    "A": {
        "RERANK_TOP_K": 18,
        "SOURCE_KEY_MAX_PER": 0,
        "PROMOTE_SCORE_RATIO": 0.4,
    },
    "B": {
        "RERANK_TOP_K": 18,
        "SOURCE_KEY_MAX_PER": 3,
        "PROMOTE_SCORE_RATIO": 0.4,
    },
    "C": {
        "RERANK_TOP_K": 18,
        "SOURCE_KEY_MAX_PER": 3,
        "PROMOTE_SCORE_RATIO": 0.3,
    },
    "D": {
        "RERANK_TOP_K": 18,
        "SOURCE_KEY_MAX_PER": 2,
        "PROMOTE_SCORE_RATIO": 0.4,
    },
}


# ---------------------------------------------------------------------------
# .env 管理
# ---------------------------------------------------------------------------

class EnvManager:
    """管理 .env 文件的备份、修改、恢复。

    内存中保存原始内容用于恢复。磁盘 .backup 文件作为 kill -9 防御，
    可在进程异常终止后手动恢复。
    """

    def __init__(self, env_path: Path):
        self.env_path = env_path
        self.backup_path = Path(str(env_path) + ".backup")
        self._original_content: str | None = None

    def backup(self) -> None:
        """备份 .env 原始内容到内存和磁盘（防御 kill -9）。"""
        self._original_content = self.env_path.read_text(encoding="utf-8")
        shutil.copy2(self.env_path, self.backup_path)
        logger.info("已备份 .env -> %s", self.backup_path)

    def restore(self) -> None:
        """恢复 .env 到原始内容并清除状态。"""
        if self._original_content is None:
            return
        self.env_path.write_text(self._original_content, encoding="utf-8")
        logger.info("已恢复 .env 到原始状态")
        if self.backup_path.exists():
            self.backup_path.unlink()
            logger.debug("已删除备份文件 %s", self.backup_path)
        self._original_content = None

    def reset_to_original(self) -> None:
        """恢复 .env 但保留内存备份（用于多实验循环中的 restore+re-arm）。

        比 restore() + backup() 节省 3 次文件 I/O（删除 .backup、
        重新读取 .env、重新复制 .backup），只做 1 次写回。
        """
        if self._original_content is None:
            return
        self.env_path.write_text(self._original_content, encoding="utf-8")
        logger.info("已恢复 .env 到原始状态（保留备份用于下一实验）")

    def update_config(self, config: dict[str, Any]) -> None:
        """修改 .env 中指定配置项的值。"""
        content = self.env_path.read_text(encoding="utf-8")
        for key, value in config.items():
            # 匹配 KEY=VALUE 或 KEY=value（行首或行内）
            pattern = rf"^{re.escape(key)}=.*$"
            replacement = f"{key}={value}"
            new_content, count = re.subn(pattern, replacement, content, flags=re.MULTILINE)
            if count == 0:
                # 如果 key 不存在，追加到末尾
                new_content = content.rstrip("\n") + f"\n{key}={value}\n"
                logger.info("追加 %s=%s 到 .env", key, value)
            content = new_content
        self.env_path.write_text(content, encoding="utf-8")
        logger.info("已更新 .env: %s", config)


# ---------------------------------------------------------------------------
# 全局 .env 恢复保护
# ---------------------------------------------------------------------------

_env_manager: EnvManager | None = None


def _register_restore_handler(env_mgr: EnvManager) -> None:
    """注册 atexit 和 signal handler 确保异常退出时恢复 .env。"""
    global _env_manager
    _env_manager = env_mgr

    atexit.register(_restore_on_exit)

    # 注册信号处理器
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _signal_handler)


def _restore_on_exit() -> None:
    """atexit 回调：恢复 .env。"""
    if _env_manager is not None:
        _env_manager.restore()


def _signal_handler(signum: int, frame: Any) -> None:
    """信号处理器：恢复 .env 后退出。"""
    sig_name = signal.Signals(signum).name
    print(f"\n收到信号 {sig_name}，正在恢复 .env ...")
    if _env_manager is not None:
        _env_manager.restore()
    sys.exit(130 if signum == signal.SIGINT else 1)


# ---------------------------------------------------------------------------
# 健康检查
# ---------------------------------------------------------------------------

def health_check(endpoint: str, timeout: float = 10.0, max_retries: int = 12, interval: float = 10.0) -> bool:
    """检查服务是否健康。

    Args:
        endpoint: API 端点，如 http://localhost:8000
        timeout: 单次请求超时（秒）
        max_retries: 最大重试次数
        interval: 重试间隔（秒）

    Returns:
        True 表示健康，False 表示超时
    """
    url = f"{endpoint.rstrip('/')}/api/health"
    for i in range(max_retries):
        try:
            resp = httpx.get(url, timeout=timeout)
            if resp.status_code == 200:
                body = resp.json()
                if body.get("status") in ("healthy", "ok"):
                    logger.info("健康检查通过 (第 %d 次)", i + 1)
                    return True
        except (httpx.ConnectError, httpx.TimeoutException) as e:
            logger.debug("健康检查失败 (第 %d 次): %s", i + 1, e)
        except Exception as e:
            logger.debug("健康检查异常 (第 %d 次): %s", i + 1, e)
        if i < max_retries - 1:
            time.sleep(interval)
    return False


# ---------------------------------------------------------------------------
# 部署
# ---------------------------------------------------------------------------

def run_deploy(project_root: Path) -> bool:
    """执行 deploy.sh 部署。

    Returns:
        True 表示成功，False 表示失败
    """
    deploy_script = project_root / "deploy" / "deploy.sh"
    if not deploy_script.exists():
        logger.error("部署脚本不存在: %s", deploy_script)
        return False
    try:
        result = subprocess.run(
            ["bash", str(deploy_script)],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=300,  # 5 分钟超时
        )
        if result.returncode != 0:
            logger.error("部署失败 (exit code %d):\n%s", result.returncode, result.stderr)
            return False
        logger.info("部署成功")
        return True
    except subprocess.TimeoutExpired:
        logger.error("部署超时 (>300s)")
        return False
    except Exception as e:
        logger.error("部署异常: %s", e)
        return False


# ---------------------------------------------------------------------------
# 运行 eval_l3
# ---------------------------------------------------------------------------

def run_eval_l3(
    dataset: str,
    endpoint: str,
    output_path: Path,
    backend_dir: Path,
) -> dict[str, Any] | None:
    """运行 eval_l3.py 并返回解析后的 JSON 结果。

    Returns:
        解析后的 JSON 字典，失败返回 None
    """
    eval_script = backend_dir / "scripts" / "eval_l3.py"
    if not eval_script.exists():
        logger.error("eval_l3.py 不存在: %s", eval_script)
        return None

    cmd = [
        sys.executable, str(eval_script),
        "--dataset", dataset,
        "--endpoint", endpoint,
        "--output", str(output_path),
    ]
    try:
        result = subprocess.run(
            cmd,
            cwd=str(backend_dir),
            capture_output=True,
            text=True,
            timeout=600,  # 10 分钟超时
        )
        if result.returncode != 0:
            logger.error("eval_l3 执行失败 (exit code %d):\n%s", result.returncode, result.stderr)
            return None

        # 解析输出 JSON
        if output_path.exists():
            with open(output_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            logger.info("eval_l3 完成，有效样本: %d", data.get("stats", {}).get("valid_samples", 0))
            return data
        else:
            logger.error("eval_l3 输出文件不存在: %s", output_path)
            return None

    except subprocess.TimeoutExpired:
        logger.error("eval_l3 超时 (>600s)")
        return None
    except json.JSONDecodeError as e:
        logger.error("eval_l3 输出 JSON 解析失败: %s", e)
        return None
    except Exception as e:
        logger.error("eval_l3 异常: %s", e)
        return None


# ---------------------------------------------------------------------------
# 指标格式化
# ---------------------------------------------------------------------------

def _format_metric(val: float | None, width: int = 4) -> str:
    """格式化指标值为字符串。None 返回 N/A。"""
    if val is None:
        return "N/A".rjust(width)
    return f"{val:.{width}f}"


# ---------------------------------------------------------------------------
# 指标提取
# ---------------------------------------------------------------------------

@dataclass
class ExperimentResult:
    """单次实验的汇总结果。"""
    name: str
    status: str  # success | failed | skipped
    config: dict[str, Any]
    error: str | None = None

    # 核心指标
    context_recall: float | None = None  # CR (总体)
    all_evidence_coverage: float | None = None  # ALL EVC
    context_noise_ratio: float | None = None  # Noise Ratio (总体)
    hit_rate: float | None = None  # Rerank HitRate (总体)

    # 按模式分组
    cr_any: float | None = None  # CR(ANY)
    cr_all: float | None = None  # CR(ALL)
    noise_any: float | None = None  # Noise(ANY)
    noise_all: float | None = None  # Noise(ALL)
    avg_chunks: float | None = None  # 平均 chunk 数（从样本计算）

    # 原始 stats
    raw_stats: dict[str, Any] | None = None

    # 耗时
    elapsed_seconds: float | None = None


def extract_metrics(eval_data: dict[str, Any]) -> dict[str, float | None]:
    """从 eval_l3 的 JSON 输出提取关键指标。"""
    stats = eval_data.get("stats", {})
    metrics: dict[str, float | None] = {}

    # 总体指标
    metrics["context_recall"] = stats.get("context_recall")
    metrics["context_noise_ratio"] = stats.get("context_noise_ratio")
    metrics["hit_rate"] = stats.get("rerank_hit_rate")

    # ALL 模式 Evidence Coverage
    all_mode = stats.get("all_mode", {})
    metrics["all_evidence_coverage"] = all_mode.get("evidence_coverage") if all_mode else None

    # ANY 模式
    any_mode = stats.get("any_mode", {})
    metrics["cr_any"] = any_mode.get("context_recall") if any_mode else None
    metrics["noise_any"] = any_mode.get("context_noise_ratio") if any_mode else None

    # ALL 模式
    metrics["cr_all"] = all_mode.get("context_recall") if all_mode else None
    metrics["noise_all"] = all_mode.get("context_noise_ratio") if all_mode else None

    # 平均 chunk 数：从 stats.avg_chunks 获取（eval_l3 v2+ 输出）
    metrics["avg_chunks"] = stats.get("avg_chunks")

    return metrics


# ---------------------------------------------------------------------------
# 对比输出
# ---------------------------------------------------------------------------

def print_comparison_table(results: list[ExperimentResult]) -> None:
    """打印对比表格。"""
    print("\n" + "=" * 100)
    print("L3 实验矩阵对比结果")
    print("=" * 100)

    # 表头
    header = f"{'实验':<12} {'状态':<10} {'CR':>8} {'ALL EVC':>10} {'Noise':>8} {'HitRate':>8} " \
             f"{'CR(ANY)':>8} {'CR(ALL)':>8} {'Noise(ANY)':>11} {'Noise(ALL)':>11} {'AvgChunks':>10}"
    print(header)
    print("-" * 100)

    for r in results:
        row = (
            f"{r.name:<12} {r.status:<10} "
            f"{_format_metric(r.context_recall):>8} "
            f"{_format_metric(r.all_evidence_coverage):>10} "
            f"{_format_metric(r.context_noise_ratio):>8} "
            f"{_format_metric(r.hit_rate):>8} "
            f"{_format_metric(r.cr_any):>8} "
            f"{_format_metric(r.cr_all):>8} "
            f"{_format_metric(r.noise_any):>11} "
            f"{_format_metric(r.noise_all):>11} "
            f"{_format_metric(r.avg_chunks):>10}"
        )
        if r.error:
            row += f"  [error: {r.error}]"
        print(row)

    print("=" * 100)


def save_comparison_json(
    results: list[ExperimentResult],
    output_path: Path,
) -> None:
    """保存对比结果为 JSON。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    comparison = {
        "generated_at": datetime.now().isoformat(),
        "experiments": [],
    }

    for r in results:
        exp_data: dict[str, Any] = {
            "name": r.name,
            "status": r.status,
            "config": r.config,
            "metrics": {
                "context_recall": r.context_recall,
                "all_evidence_coverage": r.all_evidence_coverage,
                "context_noise_ratio": r.context_noise_ratio,
                "hit_rate": r.hit_rate,
                "cr_any": r.cr_any,
                "cr_all": r.cr_all,
                "noise_any": r.noise_any,
                "noise_all": r.noise_all,
                "avg_chunks": r.avg_chunks,
            },
        }
        if r.error:
            exp_data["error"] = r.error
        if r.elapsed_seconds is not None:
            exp_data["elapsed_seconds"] = r.elapsed_seconds
        if r.raw_stats is not None:
            exp_data["raw_stats"] = r.raw_stats

        comparison["experiments"].append(exp_data)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)

    print(f"\n对比结果已保存到: {output_path}")


# ---------------------------------------------------------------------------
# 最优配置选型
# ---------------------------------------------------------------------------

# 并列时的优先级：diversity 实验优先（B→C→D→A），Baseline 最低
DIVERSITY_PRIORITY: dict[str, int] = {
    "B": 0,
    "C": 1,
    "D": 2,
    "A": 3,
    "Baseline": 4,
}


def select_best_config(results: list[ExperimentResult]) -> ExperimentResult | None:
    """按排序规则选出最优实验配置。

    规则:
      1. 排除 status != "success" 的实验
      2. 以 Baseline 的 CR 为门槛，过滤 CR >= Baseline.CR 的候选组
         （指标缺失视为不满足门槛）
      3. 候选组按 ALL EVC 降序排序
      4. ALL EVC 并列时按 Noise 升序
      5. Noise 也并列时按 B→C→D→A 优先（diversity 优先）
      6. 所有候选组 CR 均低于 Baseline → 返回 Baseline
      7. 无 Baseline 且无候选 → 返回 None
    """
    # 1. 只考虑成功的实验
    successful = [r for r in results if r.status == "success"]

    if not successful:
        return None

    # 2. 找到 Baseline 的 CR 作为门槛
    baseline = next((r for r in successful if r.name == "Baseline"), None)
    if baseline is None:
        # 没有 Baseline，无法确定门槛，所有成功的都是候选
        candidates = successful
    else:
        baseline_cr = baseline.context_recall
        if baseline_cr is None:
            # Baseline CR 缺失，所有成功的都是候选
            candidates = successful
        else:
            # 过滤 CR >= Baseline.CR（缺失 CR 的不满足门槛）
            candidates = [
                r for r in successful
                if r.context_recall is not None and r.context_recall >= baseline_cr
            ]

    if not candidates:
        # 所有候选组 CR 低于 Baseline，返回 Baseline
        return baseline

    # 3-5. 排序：ALL EVC 降序 → Noise 升序 → diversity 优先
    def sort_key(r: ExperimentResult) -> tuple:
        # ALL EVC: 缺失排最后（用 -inf）
        evc = r.all_evidence_coverage if r.all_evidence_coverage is not None else float("-inf")
        # Noise: 缺失排最后（用 +inf，升序中排末尾）
        noise = r.context_noise_ratio if r.context_noise_ratio is not None else float("inf")
        # Diversity priority: 数字越小优先级越高
        priority = DIVERSITY_PRIORITY.get(r.name, 99)
        return (-evc, noise, priority)

    candidates.sort(key=sort_key)
    return candidates[0]


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def run_single_experiment(
    name: str,
    config: dict[str, Any],
    env_mgr: EnvManager,
    args: argparse.Namespace,
    backend_dir: Path,
    project_root: Path,
) -> ExperimentResult:
    """运行单组实验。"""
    print(f"\n{'=' * 60}")
    print(f"开始实验: {name}")
    print(f"配置: {config}")
    print(f"{'=' * 60}")

    start_time = time.time()
    mutated_env = not args.skip_deploy

    try:
        # 1. 修改 .env + 部署（--skip-deploy 跳过两者，假设服务已以目标配置运行）
        if not args.skip_deploy:
            env_mgr.update_config(config)

            # 2. 部署
            if not run_deploy(project_root):
                elapsed = time.time() - start_time
                return ExperimentResult(
                    name=name, status="failed", config=config,
                    error="deploy_failed", elapsed_seconds=elapsed,
                )

            # 3. 健康检查
            if not health_check(
                args.endpoint,
                timeout=args.health_timeout,
                max_retries=args.health_retries,
                interval=args.health_interval,
            ):
                elapsed = time.time() - start_time
                return ExperimentResult(
                    name=name, status="failed", config=config,
                    error="health_check_timeout", elapsed_seconds=elapsed,
                )
        else:
            logger.info("跳过部署 (--skip-deploy)，假设服务已以 %s 配置运行", name)
            # 即使跳过部署也做健康检查，失败则记录错误跳过该实验
            if not health_check(
                args.endpoint,
                timeout=args.health_timeout,
                max_retries=args.health_retries,
                interval=args.health_interval,
            ):
                elapsed = time.time() - start_time
                return ExperimentResult(
                    name=name, status="failed", config=config,
                    error="health_check_timeout", elapsed_seconds=elapsed,
                )

        # 4. 运行 eval_l3
        exp_output_dir = backend_dir / "evals" / "experiments" / name.lower()
        exp_output_dir.mkdir(parents=True, exist_ok=True)
        eval_output_path = exp_output_dir / "l3_result.json"

        eval_data = run_eval_l3(
            dataset=args.dataset,
            endpoint=args.endpoint,
            output_path=eval_output_path,
            backend_dir=backend_dir,
        )

        elapsed = time.time() - start_time

        if eval_data is None:
            return ExperimentResult(
                name=name, status="failed", config=config,
                error="eval_l3_failed", elapsed_seconds=elapsed,
            )

        # 5. 检查空结果
        raw_stats = eval_data.get("stats", {})
        if raw_stats.get("valid_samples", 0) == 0:
            logger.warning("实验 %s: eval_l3 返回 0 个有效样本，标记为 failed", name)
            return ExperimentResult(
                name=name, status="failed", config=config,
                error="eval_l3_empty_result", elapsed_seconds=elapsed,
                raw_stats=raw_stats,
            )

        # 6. 提取指标
        metrics = extract_metrics(eval_data)

        return ExperimentResult(
            name=name,
            status="success",
            config=config,
            context_recall=metrics.get("context_recall"),
            all_evidence_coverage=metrics.get("all_evidence_coverage"),
            context_noise_ratio=metrics.get("context_noise_ratio"),
            hit_rate=metrics.get("hit_rate"),
            cr_any=metrics.get("cr_any"),
            cr_all=metrics.get("cr_all"),
            noise_any=metrics.get("noise_any"),
            noise_all=metrics.get("noise_all"),
            avg_chunks=metrics.get("avg_chunks"),
            raw_stats=raw_stats,
            elapsed_seconds=elapsed,
        )
    finally:
        # 每个实验后恢复 .env 并保留内存备份（为下个实验准备）
        if mutated_env:
            env_mgr.reset_to_original()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="L3 实验矩阵运行脚本",
    )
    parser.add_argument(
        "--experiments", nargs="+", default=None,
        choices=list(EXPERIMENTS.keys()),
        help="选择性运行实验组（默认全部 5 组）",
    )
    parser.add_argument(
        "--skip-deploy", action="store_true",
        help="跳过部署（假设服务已运行，需配合 --experiments 指定单个实验）",
    )
    parser.add_argument(
        "--dataset", type=str,
        default="evals/golden_dataset_retrieval_v1.json",
        help="数据集路径（相对于 backend/，默认: evals/golden_dataset_retrieval_v1.json）",
    )
    parser.add_argument(
        "--endpoint", type=str, default="http://localhost:8000",
        help="API 端点（默认: http://localhost:8000）",
    )
    parser.add_argument(
        "--health-timeout", type=float, default=10.0,
        help="健康检查单次超时秒数（默认: 10）",
    )
    parser.add_argument(
        "--health-retries", type=int, default=12,
        help="健康检查最大重试次数（默认: 12）",
    )
    parser.add_argument(
        "--health-interval", type=float, default=10.0,
        help="健康检查重试间隔秒数（默认: 10）",
    )
    parser.add_argument(
        "--output", type=str, default="evals/experiments/l3_comparison.json",
        help="对比结果输出路径（相对于 backend/，默认: evals/experiments/l3_comparison.json）",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="详细日志输出",
    )
    parser.add_argument(
        "--select-best", action="store_true",
        help="运行所有实验后自动选择最优配置并写入 .env",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    backend_dir = Path(BACKEND_DIR)
    project_root = backend_dir.parent
    env_path = backend_dir / ".env"

    # 验证 .env 存在
    if not env_path.exists():
        print(f"错误: .env 文件不存在: {env_path}", file=sys.stderr)
        return 1

    # 确定实验列表
    experiment_names = args.experiments or list(EXPERIMENTS.keys())

    # --skip-deploy 只允许单实验，否则所有实验评估同一个运行中配置，结果无意义
    if args.skip_deploy and len(experiment_names) > 1:
        print(
            f"错误: --skip-deploy 模式只支持单实验，"
            f"当前选择了 {len(experiment_names)} 个: {', '.join(experiment_names)}",
            file=sys.stderr,
        )
        return 1

    print(f"L3 实验矩阵: {', '.join(experiment_names)}")
    print(f"跳过部署: {args.skip_deploy}")
    print(f"端点: {args.endpoint}")

    # 初始化 .env 管理器
    env_mgr = EnvManager(env_path)
    env_mgr.backup()

    # 注册恢复保护
    _register_restore_handler(env_mgr)

    # 运行实验
    results: list[ExperimentResult] = []
    for name in experiment_names:
        config = EXPERIMENTS[name]
        try:
            result = run_single_experiment(
                name=name,
                config=config,
                env_mgr=env_mgr,
                args=args,
                backend_dir=backend_dir,
                project_root=project_root,
            )
        except Exception as e:
            logger.error("实验 %s 异常: %s", name, e)
            result = ExperimentResult(
                name=name, status="failed", config=config,
                error=str(e),
            )
        results.append(result)
        print(f"实验 {name} 完成: status={result.status}"
              + (f", error={result.error}" if result.error else "")
              + (f", 耗时={result.elapsed_seconds:.1f}s" if result.elapsed_seconds else ""))

    # 最终保障恢复 .env
    env_mgr.restore()

    # 输出对比表
    print_comparison_table(results)

    # 保存对比结果
    output_path = backend_dir / args.output
    save_comparison_json(results, output_path)

    # 汇总
    success_count = sum(1 for r in results if r.status == "success")
    failed_count = sum(1 for r in results if r.status == "failed")
    print(f"\n实验完成: 成功 {success_count}, 失败 {failed_count}, 总计 {len(results)}")

    # 最优配置选型
    best = select_best_config(results)
    if best is None:
        print("\n警告: 无法选出最优配置（无成功实验）")
    else:
        print(f"\n最优实验组: {best.name}")
        print(f"  配置: {best.config}")
        print(f"  CR={_format_metric(best.context_recall)}, ALL EVC={_format_metric(best.all_evidence_coverage)}, "
              f"Noise={_format_metric(best.context_noise_ratio)}")

        if args.select_best and best.config:
            # 校验 Baseline 存在且有有效 CR，否则拒绝持久化
            baseline_result = next(
                (r for r in results if r.name == "Baseline" and r.status == "success"),
                None,
            )
            if baseline_result is None or baseline_result.context_recall is None:
                print(
                    "\n错误: --select-best 要求 Baseline 实验成功且有有效 CR，"
                    "无法安全选型。配置未写入 .env。",
                    file=sys.stderr,
                )
            else:
                env_mgr.update_config(best.config)
                # 写入后不需要再恢复（这就是最终配置）
                # 取消 atexit/signal 恢复，防止覆盖
                global _env_manager
                _env_manager = None
                print(f"\n已将最优配置写入 .env: {best.config}")

                # 更新 l3_comparison.json 添加选型结果
                comparison = json.loads(output_path.read_text(encoding="utf-8"))
                comparison["selected_best"] = best.name
                comparison["selection_criteria"] = (
                    "CR >= Baseline.CR → ALL EVC desc → Noise asc → B→C→D→A priority"
                )
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(comparison, f, ensure_ascii=False, indent=2)
        elif best.config:
            print(f"\n提示: 使用 --select-best 可自动将最优配置写入 .env")

    return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
