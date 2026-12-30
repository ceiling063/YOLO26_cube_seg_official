#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-$ROOT/models/cube_v3_yolo26s}"
ENGINE="${ENGINE:-$MODEL_DIR/best_fp16.engine}"
MANIFEST="${MANIFEST:-$MODEL_DIR/model.yaml}"
APP="${BUILD_DIR:-$ROOT/build}/yolo26_zed_deploy"

# 链接了 ROS 2 的程序在进入 main 前就需要加载共享库。
if [[ -f /opt/ros/humble/setup.bash && ":${AMENT_PREFIX_PATH:-}:" != *:/opt/ros/humble:* ]]; then
  set +u
  source /opt/ros/humble/setup.bash
  set -u
fi

# 仅本次运行优先使用与 ZED 深度模块匹配的 TensorRT 11。
TRT="${TENSORRT_ROOT:-/usr/local/cuda-12.8}"
export LD_LIBRARY_PATH="$TRT/lib64:$TRT/lib:${ZED_ROOT:-/usr/local/zed}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

fail() { printf '启动检查失败，%s\n' "$1" >&2; exit 1; }
[[ -x "$APP" ]] || fail "找不到程序 $APP，请先执行 bash scripts/build.sh"
args=()
check=false
while (( $# )); do
  case "$1" in
    --help|-h) exec "$APP" --help ;;
    --check) check=true ;;
    --engine) ENGINE="${2:?--engine 需要文件路径}"; shift ;;
    --manifest) MANIFEST="${2:?--manifest 需要文件路径}"; shift ;;
    --output) OUTPUT_DIR="${2:?--output 需要目录}"; shift ;;
    *) args+=("$1") ;;
  esac
  shift
done
for file in "$ENGINE" "$MANIFEST"; do
  [[ -r "$file" && -s "$file" ]] || fail "文件缺失或不可读 $file"
done
printf '引擎 %s\n配置 %s\n' "$ENGINE" "$MANIFEST"
if [[ "$check" == true ]]; then
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
  fi
  engine_dir="$(dirname "$ENGINE")"
  if [[ "$(basename "$ENGINE")" == best_fp16.engine && -f "$engine_dir/SHA256SUMS.txt" ]]; then
    (cd "$engine_dir" && grep '  best_fp16\.engine$' SHA256SUMS.txt | sha256sum -c -)
  fi
  grep -E '^(model_version|imgsz|conf|iou):' "$MANIFEST" || true
  df -h "$ROOT"
  if command -v lsusb >/dev/null; then
    lsusb -d 2b03: || echo 'USB 暂未检测到 ZED，请接入 USB 3 接口后再启动。'
  fi
  exec "$APP" --check --engine "$ENGINE" --manifest "$MANIFEST" "${args[@]}"
fi

[[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] || fail '请从本机图形桌面启动。'
# 目录由 C++ 在相机和引擎就绪后创建。显式指定的目录也保护已有记录。
model="$(basename "$(dirname "$ENGINE")")"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/runs/$model/$(date +%Y%m%d_%H%M%S_%N)}"
for file in "$OUTPUT_DIR/realtime.avi" "$OUTPUT_DIR/predictions.jsonl"; do
  [[ ! -e "$file" && ! -L "$file" ]] || fail "$file 已存在，请换用空目录或省略输出路径。"
done
printf '本次输出 %s\n点击画面按 Q 或 Esc 退出并保存。\n' "$OUTPUT_DIR"
exec "$APP" --engine "$ENGINE" --manifest "$MANIFEST" --output "$OUTPUT_DIR" "${args[@]}"
