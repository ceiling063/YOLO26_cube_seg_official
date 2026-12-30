#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-$ROOT/models/cube_v3_yolo26s}"
ONNX="${ONNX:-$MODEL_DIR/best_fp16.onnx}"
ENGINE="${ENGINE:-$MODEL_DIR/best_fp16.engine}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
APP="$BUILD_DIR/yolo26_onnx_to_engine"

args=()
while (( $# )); do
  case "$1" in
    --help|-h) exec "$APP" --help ;;
    --onnx) ONNX="${2:?--onnx 需要文件路径}"; shift ;;
    --engine) ENGINE="${2:?--engine 需要文件路径}"; shift ;;
    *) args+=("$1") ;;
  esac
  shift
done
if [[ ! -s "$ONNX" || ! -f "$ONNX" || "$ONNX" -ef "$ENGINE" || -d "$ENGINE" ]]; then
  echo "请检查 ONNX 输入和引擎输出路径 $ONNX -> $ENGINE" >&2
  exit 1
fi

dir=$(dirname -- "$ENGINE")
manifest="${MANIFEST:-$dir/model.yaml}"
if [[ -n "${MANIFEST:-}" && ! -s "$manifest" ]]; then
  echo "找不到模型配置 $manifest" >&2
  exit 1
fi

# 临时文件与目标同目录，构建中断或写盘失败时保留原引擎。
tmp=$(mktemp -- "$ENGINE.tmp.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
"$APP" --onnx "$ONNX" --engine "$tmp" "${args[@]}"
[[ -s "$tmp" ]] || { echo '转换器未生成有效文件' >&2; exit 1; }
if [[ -f "$manifest" ]]; then
  # 只验证模型，兼容未启用 NEURAL 的构建。
  ENGINE="$tmp" MANIFEST="$manifest" bash "$ROOT/scripts/run_zed.sh" --check --depth-mode QUALITY
fi
if [[ -f "$ENGINE" ]]; then
  backup="$ENGINE.before_cpp.$(date +%Y%m%d_%H%M%S_%N).bak"
  cp -p -- "$ENGINE" "$backup"
  echo "旧引擎已备份到 $backup"
fi
mv -T -- "$tmp" "$ENGINE"
if [[ "$(basename "$ENGINE")" == best_fp16.engine && -f "$dir/SHA256SUMS.txt" ]]; then
  hash=$(sha256sum < "$ENGINE")
  sed -i -E "s/^[0-9a-f]{64}  best_fp16\.engine$/${hash%% *}  best_fp16.engine/" "$dir/SHA256SUMS.txt"
fi
echo "引擎已保存到 $ENGINE"
