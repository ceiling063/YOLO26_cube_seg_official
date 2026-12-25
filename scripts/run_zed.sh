#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE="${ENGINE:-${ROOT}/models/cube_v1/best_fp16.engine}"
MANIFEST="${MANIFEST:-${ROOT}/models/cube_v1/model.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/runs}"

# 链接了 ROS 2 的程序在进入 main 前就需要加载共享库。
if [[ -f /opt/ros/humble/setup.bash && ":${AMENT_PREFIX_PATH:-}:" != *:/opt/ros/humble:* ]]; then
  set +u
  source /opt/ros/humble/setup.bash
  set -u
fi

exec "${ROOT}/build/yolo26_zed_deploy" \
  --engine "${ENGINE}" \
  --manifest "${MANIFEST}" \
  --output "${OUTPUT_DIR}" \
  "$@"
