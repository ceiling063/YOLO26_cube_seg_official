#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TENSORRT_ROOT="${TENSORRT_ROOT:-/home/ceiling/tools/TensorRT-10.16.1}"
BUILD_DIR="${BUILD_DIR:-${ROOT}/build}"

cmake -S "${ROOT}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DTENSORRT_ROOT="${TENSORRT_ROOT}"
cmake --build "${BUILD_DIR}" -j"$(nproc)"
