#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ONNX="${ONNX:-${ROOT}/models/cube_v1/best.onnx}"
ENGINE="${ENGINE:-${ROOT}/models/cube_v1/best_fp16.engine}"

if [[ -f "${ENGINE}" ]]; then
  BACKUP="${ENGINE}.before_cpp.$(date +%Y%m%d_%H%M%S).bak"
  cp -p "${ENGINE}" "${BACKUP}"
  echo "Backed up existing engine -> ${BACKUP}"
fi

exec "${ROOT}/build/yolo26_onnx_to_engine" \
  --onnx "${ONNX}" \
  --engine "${ENGINE}" \
  "$@"
