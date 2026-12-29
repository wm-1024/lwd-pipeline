#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LWD 模型产物流水线（独立编排层）。

顺序：约束解码(占位) -> 模型混淆 -> 模型切分(edge/cloud)

固定路径（不通过 config.env 覆盖）:
  CONFUSION_DIR = /vllm-workspace/lwd-tools/confusion_tool_factory
  VLLM_DIR      = /vllm-workspace/vllm
  OUTPUT_ROOT   = /vllm-workspace/lwd-output

seed 固定取 MODEL_NAME（模型名本身），不再从 config.env 读取。

用法:
  python run_pipeline.py --config config.env
  python run_pipeline.py --help
"""
from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path


# ===== 固定的镜像内路径 =====
CONFUSION_DIR = Path("/vllm-workspace/lwd-tools/confusion_tool_factory")
VLLM_DIR = Path("/vllm-workspace/vllm")
OUTPUT_ROOT = Path("/vllm-workspace/lwd-output")

# vLLM LWD 侧只约定占位名 edge_dir/cloud_dir，没有硬编码路径；
# 切片通过 `vllm serve --model <切片目录>` 加载，因此这里把边云产物目录固定下来。
OBFUSCATED_DIR = Path("/vllm-workspace/lwd-output/obfuscated")
EDGE_DIR = Path("/vllm-workspace/lwd-output/edge")
CLOUD_DIR = Path("/vllm-workspace/lwd-output/cloud")
LOG_DIR = Path("/vllm-workspace/lwd-output/logs")


class ConfigError(Exception):
    pass


class ToolError(Exception):
    def __init__(self, message: str, code: int = 1):
        super().__init__(message)
        self.code = code


class Logger:
    def __init__(self, path: Path | None = None):
        self.path = path
        self._fh = path.open("a", encoding="utf-8") if path else None

    def log(self, message: str) -> None:
        print(message, flush=True)
        if self._fh:
            self._fh.write(message + "\n")
            self._fh.flush()

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None


def load_config(path: Path) -> dict[str, str]:
    """读取简单 KEY=VALUE 配置文件（每行一条，支持引号包裹的值）。"""
    values: dict[str, str] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if "=" not in line:
            raise ConfigError(f"{path}:{lineno}: 不是 KEY=VALUE 格式: {raw}")
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        values[key] = value
    return values


def cfg_get(cfg: dict[str, str], key: str, default: str = "") -> str:
    value = cfg.get(key, default)
    return value if value is not None else default


def preflight(
    cfg: dict[str, str], logger: Logger, dry_run: bool, python_bin: str,
    confusion_dir: Path, vllm_dir: Path, model_dir: Path,
) -> None:
    logger.log("预检查开始")
    if not model_dir.is_dir():
        raise ConfigError(f"MODEL_DIR 不存在: {model_dir}")
    if not (model_dir / "config.json").is_file():
        raise ConfigError(f"MODEL_DIR 缺少 config.json: {model_dir}")
    if next(model_dir.rglob("*.safetensors"), None) is None:
        raise ConfigError(f"MODEL_DIR 下没有 *.safetensors: {model_dir}")
    if not (confusion_dir / "transform_by_config_mp.py").is_file():
        raise ConfigError(
            f"找不到混淆入口: {confusion_dir / 'transform_by_config_mp.py'}"
        )
    if not (vllm_dir / "scripts" / "lwd" / "split_lwd_checkpoint.py").is_file():
        raise ConfigError(
            f"找不到切分脚本: {vllm_dir / 'scripts' / 'lwd' / 'split_lwd_checkpoint.py'}"
        )
    if shutil.which(python_bin) is None:
        raise ConfigError(f"找不到 Python 解释器: {python_bin}")

    if not dry_run:
        check_code = (
            "import importlib.util, sys; "
            "missing=[m for m in ('torch','safetensors','regex') "
            "if importlib.util.find_spec(m) is None]; "
            "print('缺少 Python 模块: '+', '.join(missing), file=sys.stderr) if missing else None; "
            "sys.exit(1 if missing else 0)"
        )
        result = subprocess.run(
            [python_bin, "-c", check_code],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode != 0:
            if result.stderr:
                sys.stderr.write(result.stderr)
            raise ConfigError("Python 依赖检查失败（需要 torch、safetensors、regex）")
    logger.log("预检查通过")


def run_cmd(cmd: list[str], logger: Logger, dry_run: bool) -> None:
    logger.log("+ " + shlex.join(cmd))
    if dry_run:
        return
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        logger.log(line.rstrip("\n"))
    code = proc.wait()
    if code != 0:
        raise ToolError(f"命令执行失败（退出码 {code}）: {shlex.join(cmd[:2])}", code)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True, help="配置文件路径（见 config.env.example）")
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    if not config_path.is_file():
        print(f"ERROR: 配置文件不存在: {config_path}", file=sys.stderr)
        return 2

    try:
        cfg = load_config(config_path)
        python_bin = cfg_get(cfg, "PYTHON_BIN", "python3")
        model_raw = cfg_get(cfg, "MODEL_DIR")
        model_name = cfg_get(cfg, "MODEL_NAME")
        # seed 固定为当前输入的模型名；15 个注册模型名均满足可见 ASCII、长度 <= 32。
        seed = model_name
        num_workers = cfg_get(cfg, "NUM_WORKERS")
        batch_size = cfg_get(cfg, "BATCH_SIZE", "5")
        mtp_dir = cfg_get(cfg, "MTP_DIR")
        mtp_output_dir = cfg_get(cfg, "MTP_OUTPUT_DIR")
        mtp_type = cfg_get(cfg, "MTP_TYPE")
        max_shard_gb = cfg_get(cfg, "MAX_SHARD_GB", "5")
        split_jobs = cfg_get(cfg, "SPLIT_JOBS", "0")
        split_metadata = cfg_get(cfg, "SPLIT_METADATA", "auto")
        decode_enabled = cfg_get(cfg, "DECODE_ENABLED", "0")
        dry_run = cfg_get(cfg, "DRY_RUN", "0") == "1"

        for key, value in (
            ("MODEL_DIR", model_raw),
            ("MODEL_NAME", model_name),
        ):
            if not value:
                raise ConfigError(f"{key} 未配置")

        confusion_dir = CONFUSION_DIR
        vllm_dir = VLLM_DIR
        model_dir = Path(model_raw)
        output_root = OUTPUT_ROOT
        obfuscated_dir = OBFUSCATED_DIR
        edge_dir = EDGE_DIR
        cloud_dir = CLOUD_DIR
        log_dir = LOG_DIR

        mtp_values = [mtp_dir, mtp_output_dir, mtp_type]
        if any(mtp_values) and not all(mtp_values):
            raise ConfigError("MTP_DIR / MTP_OUTPUT_DIR / MTP_TYPE 必须同时配置或同时留空")
        if decode_enabled not in ("0", "1"):
            raise ConfigError("DECODE_ENABLED 只能是 0 或 1")
        if decode_enabled == "1":
            raise ConfigError(
                "DECODE_ENABLED=1，但约束解码工具尚未接入；请先在 run_constraint_decode() 中补齐"
            )
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    logger = Logger()
    if not dry_run:
        try:
            output_root.mkdir(parents=True, exist_ok=True)
            log_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(f"ERROR: 无法创建输出/日志目录: {exc}", file=sys.stderr)
            return 2
        log_path = log_dir / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"
        logger = Logger(log_path)
    logger.log(f"流水线开始，日志: {logger.path or '<dry-run>'}")

    try:
        preflight(cfg, logger, dry_run, python_bin, confusion_dir, vllm_dir, model_dir)

        # ===== 步骤 1：约束解码（预留位置，尚未接入）=====
        # 工具就绪后在这里调用它：输入 $MODEL_DIR，输出 $DECODE_OUTPUT_DIR
        # （默认 $OUTPUT_ROOT/decoded），并把 post_decode_dir 指向该输出目录。
        post_decode_dir = model_dir
        logger.log("[1/3] 约束解码：未接入，跳过（原样使用 MODEL_DIR）")

        logger.log(f"[2/3] 模型混淆：{post_decode_dir} -> {obfuscated_dir}")
        obf_cmd = [
            python_bin,
            str(confusion_dir / "transform_by_config_mp.py"),
            "--model_dir", str(post_decode_dir),
            "--output_dir", str(obfuscated_dir),
            "--model_name", model_name,
            "--batch_size", batch_size,
        ]
        if num_workers:
            obf_cmd += ["--num_workers", num_workers]
        obf_cmd += ["--seed", seed]
        if mtp_dir:
            obf_cmd += [
                "--mtp_dir", mtp_dir,
                "--mtp_output_dir", mtp_output_dir,
                "--mtp_type", mtp_type,
            ]
        run_cmd(obf_cmd, logger, dry_run)
        if not dry_run and not obfuscated_dir.is_dir():
            raise ConfigError(f"混淆输出目录不存在: {obfuscated_dir}")

        split_cmd_base = [
            python_bin,
            str(vllm_dir / "scripts" / "lwd" / "split_lwd_checkpoint.py"),
            "--src", str(obfuscated_dir),
            "--max-shard-gb", max_shard_gb,
            "--jobs", split_jobs,
            "--metadata", split_metadata,
        ]
        for role, dst in (("edge", edge_dir), ("cloud", cloud_dir)):
            logger.log(f"[3/3] 模型切分 role={role} -> {dst}")
            run_cmd(split_cmd_base + ["--dst", str(dst), "--role", role], logger, dry_run)

        if not dry_run:
            if not edge_dir.is_dir():
                raise ConfigError(f"边侧产物目录不存在: {edge_dir}")
            if not cloud_dir.is_dir():
                raise ConfigError(f"云侧产物目录不存在: {cloud_dir}")
            logger.log(
                f"流水线完成: edge={edge_dir} cloud={cloud_dir} obfuscated={obfuscated_dir}"
            )
        else:
            logger.log("dry-run 完成")
        return 0
    except ConfigError as exc:
        logger.log(f"ERROR: {exc}")
        return 2
    except ToolError as exc:
        logger.log(f"ERROR: {exc}")
        return exc.code if exc.code else 1
    finally:
        logger.close()


if __name__ == "__main__":
    sys.exit(main())
