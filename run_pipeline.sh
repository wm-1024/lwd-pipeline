#!/usr/bin/env bash
# -*- coding: utf-8 -*-
# LWD 模型产物流水线（独立编排层，纯 Bash）
# 顺序：约束解码(占位) -> 模型混淆 -> 模型切分(edge/cloud)
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="$SCRIPT_DIR/config.env"

usage() {
    cat <<'EOF'
用法:
  ./run_pipeline.sh [--config /path/to/config.env]
  ./run_pipeline.sh --help

不指定 --config 时默认用脚本同目录的 config.env。

顺序:
  1. 约束解码  (当前占位；DECODE_ENABLED=0 时跳过并原样使用 MODEL_DIR)
  2. 模型混淆  (transform_by_config_mp.py；seed 固定取 MODEL_NAME)
  3. 模型切分  (split_lwd_checkpoint.py，edge + cloud 各一次)

固定路径（不由 config.env 覆盖）:
  CONFUSION_DIR = /vllm-workspace/lwd-tools/confusion_tool_factory
  VLLM_DIR      = /vllm-workspace/vllm
  OUTPUT_ROOT   = /vllm-workspace/lwd-output

固定输出:
  /vllm-workspace/lwd-output/obfuscated
  /vllm-workspace/lwd-output/edge
  /vllm-workspace/lwd-output/cloud
  /vllm-workspace/lwd-output/logs
EOF
}

die() { echo "ERROR: $*" >&2; exit 2; }
log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)
            [[ $# -ge 2 ]] || die "--config 需要一个文件路径"
            CONFIG_FILE="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            usage >&2
            die "未知参数: $1"
            ;;
    esac
done

[[ -f "$CONFIG_FILE" ]] || die "配置文件不存在: $CONFIG_FILE"

# 受信任的本地配置：KEY=VALUE 形式（Bash source 语法）
# shellcheck disable=SC1090
set -a
source "$CONFIG_FILE"
set +a

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_DIR="${MODEL_DIR:-}"
MODEL_NAME="${MODEL_NAME:-}"
NUM_WORKERS="${NUM_WORKERS:-}"
BATCH_SIZE="${BATCH_SIZE:-5}"
MTP_DIR="${MTP_DIR:-}"
MTP_OUTPUT_DIR="${MTP_OUTPUT_DIR:-}"
MTP_TYPE="${MTP_TYPE:-}"
MAX_SHARD_GB="${MAX_SHARD_GB:-5}"
SPLIT_JOBS="${SPLIT_JOBS:-0}"
SPLIT_METADATA="${SPLIT_METADATA:-auto}"
DECODE_ENABLED="${DECODE_ENABLED:-0}"
DRY_RUN="${DRY_RUN:-0}"

# ===== 固定路径（覆盖 config.env 中任何同名项）=====
CONFUSION_DIR="/vllm-workspace/lwd-tools/confusion_tool_factory"
VLLM_DIR="/vllm-workspace/vllm"
OUTPUT_ROOT="/vllm-workspace/lwd-output"
OBFUSCATED_DIR="$OUTPUT_ROOT/obfuscated"
EDGE_DIR="$OUTPUT_ROOT/edge"
CLOUD_DIR="$OUTPUT_ROOT/cloud"
LOG_DIR="$OUTPUT_ROOT/logs"

[[ -n "$MODEL_DIR" ]] || die "MODEL_DIR 未配置"
[[ -n "$MODEL_NAME" ]] || die "MODEL_NAME 未配置"

if [[ -z "$MTP_DIR$MTP_OUTPUT_DIR$MTP_TYPE" ]]; then
    :
elif [[ -z "$MTP_DIR" || -z "$MTP_OUTPUT_DIR" || -z "$MTP_TYPE" ]]; then
    die "MTP_DIR / MTP_OUTPUT_DIR / MTP_TYPE 必须同时配置或同时留空"
fi

case "$DECODE_ENABLED" in
    0|1) ;;
    *) die "DECODE_ENABLED 只能是 0 或 1" ;;
esac
if [[ "$DECODE_ENABLED" == "1" ]]; then
    die "DECODE_ENABLED=1，但约束解码工具尚未接入；请先在 step_constraint_decode 中补齐"
fi

case "$DRY_RUN" in
    0|1) ;;
    *) die "DRY_RUN 只能是 0 或 1" ;;
esac

LOG_FILE="<dry-run>"
if [[ "$DRY_RUN" != "1" ]]; then
    mkdir -p "$OUTPUT_ROOT" "$LOG_DIR"
    LOG_FILE="$LOG_DIR/run_$(date '+%Y%m%d_%H%M%S').log"
    exec > >(tee -a "$LOG_FILE") 2>&1
fi

run_cmd() {
    printf '+'
    printf ' %q' "$@"
    printf '\n'
    if [[ "$DRY_RUN" == "1" ]]; then
        return 0
    fi
    "$@"
}

preflight() {
    log "预检查开始"
    [[ -d "$MODEL_DIR" ]] || die "MODEL_DIR 不存在: $MODEL_DIR"
    [[ -f "$MODEL_DIR/config.json" ]] || die "MODEL_DIR 缺少 config.json: $MODEL_DIR"
    if ! find "$MODEL_DIR" -maxdepth 2 -name '*.safetensors' -print -quit | grep -q .; then
        die "MODEL_DIR 下没有 *.safetensors: $MODEL_DIR"
    fi
    [[ -f "$CONFUSION_DIR/transform_by_config_mp.py" ]] \
        || die "找不到混淆入口: $CONFUSION_DIR/transform_by_config_mp.py"
    [[ -f "$VLLM_DIR/scripts/lwd/split_lwd_checkpoint.py" ]] \
        || die "找不到切分脚本: $VLLM_DIR/scripts/lwd/split_lwd_checkpoint.py"
    command -v "$PYTHON_BIN" >/dev/null 2>&1 \
        || die "找不到 Python 解释器: $PYTHON_BIN"
    if [[ "$DRY_RUN" != "1" ]]; then
        "$PYTHON_BIN" - <<'PY' || die "Python 依赖检查失败（需要 torch、safetensors、regex）"
import importlib.util
import sys

missing = [
    m for m in ("torch", "safetensors", "regex")
    if importlib.util.find_spec(m) is None
]
if missing:
    print("缺少 Python 模块: " + ", ".join(missing), file=sys.stderr)
    sys.exit(1)
PY
    fi
    log "预检查通过"
}

step_constraint_decode() {
    # ===== 步骤 1：约束解码（预留位置，尚未接入）=====
    # 工具就绪后在这里调用它：输入 $MODEL_DIR，输出 $OUTPUT_ROOT/decoded，
    # 然后把 POST_DECODE_DIR 设为该输出目录。
    if [[ "$DECODE_ENABLED" != "0" ]]; then
        die "DECODE_ENABLED=1，但约束解码工具尚未接入；请先补齐 step_constraint_decode"
    fi
    POST_DECODE_DIR="$MODEL_DIR"
    log "[1/3] 约束解码：未接入，跳过（原样使用 MODEL_DIR）"
}

step_obfuscation() {
    log "[2/3] 模型混淆：$POST_DECODE_DIR -> $OBFUSCATED_DIR"
    local obf_cmd=(
        "$PYTHON_BIN"
        "$CONFUSION_DIR/transform_by_config_mp.py"
        --model_dir "$POST_DECODE_DIR"
        --output_dir "$OBFUSCATED_DIR"
        --model_name "$MODEL_NAME"
        --batch_size "$BATCH_SIZE"
        --seed "$MODEL_NAME"
    )
    if [[ -n "$NUM_WORKERS" ]]; then
        obf_cmd+=(--num_workers "$NUM_WORKERS")
    fi
    if [[ -n "$MTP_DIR" ]]; then
        obf_cmd+=(--mtp_dir "$MTP_DIR" --mtp_output_dir "$MTP_OUTPUT_DIR" --mtp_type "$MTP_TYPE")
    fi
    run_cmd "${obf_cmd[@]}"
    if [[ "$DRY_RUN" != "1" && ! -d "$OBFUSCATED_DIR" ]]; then
        die "混淆输出目录不存在: $OBFUSCATED_DIR"
    fi
}

step_split() {
    local role="$1"
    local dst="$2"
    log "[3/3] 模型切分 role=$role -> $dst"
    run_cmd "$PYTHON_BIN" "$VLLM_DIR/scripts/lwd/split_lwd_checkpoint.py" \
        --src "$OBFUSCATED_DIR" \
        --dst "$dst" \
        --role "$role" \
        --max-shard-gb "$MAX_SHARD_GB" \
        --jobs "$SPLIT_JOBS" \
        --metadata "$SPLIT_METADATA"
}

log "流水线开始，日志: $LOG_FILE"
preflight
step_constraint_decode
step_obfuscation
step_split edge "$EDGE_DIR"
step_split cloud "$CLOUD_DIR"

if [[ "$DRY_RUN" == "1" ]]; then
    log "dry-run 完成"
    exit 0
fi

[[ -d "$EDGE_DIR" ]] || die "边侧产物目录不存在: $EDGE_DIR"
[[ -d "$CLOUD_DIR" ]] || die "云侧产物目录不存在: $CLOUD_DIR"
log "流水线完成: edge=$EDGE_DIR cloud=$CLOUD_DIR obfuscated=$OBFUSCATED_DIR"
