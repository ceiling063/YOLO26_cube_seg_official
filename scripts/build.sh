#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TENSORRT_ROOT="${TENSORRT_ROOT:-/usr/local/cuda-12.8}"
BUILD_DIR="${BUILD_DIR:-${ROOT}/build}"

if [[ -f /opt/ros/humble/setup.bash ]]; then
  set +u
  source /opt/ros/humble/setup.bash
  set -u
fi

cmake -S "${ROOT}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -U 'TENSORRT_*_LIBRARY' -U TENSORRT_INCLUDE_DIR \
  -U 'ZED_*_LIBRARY' -U ZED_INCLUDE_DIR -U fmt_DIR \
  -DTENSORRT_ROOT="${TENSORRT_ROOT}" -DZED_ROOT="${ZED_ROOT:-/usr/local/zed}" "$@"
cmake --build "${BUILD_DIR}" -j"$(nproc)"
