#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE="${ENGINE:-${ROOT}/models/cube_v1/best_fp16.engine}"
MANIFEST="${MANIFEST:-${ROOT}/models/cube_v1/model.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/runs}"

# 使用 --ros-publish 时自动加载本机 ROS 2 Humble 环境，避免运行时找不到 RMW。
ROS_PUBLISH_REQUESTED=0
for arg in "$@"; do
  if [[ "${arg}" == "--ros-publish" ]]; then
    ROS_PUBLISH_REQUESTED=1
    break
  fi
done
if [[ "${ROS_PUBLISH_REQUESTED}" -eq 1 && -f /opt/ros/humble/setup.bash ]]; then
  case ":${AMENT_PREFIX_PATH:-}:" in
    *":/opt/ros/humble:"*) ;;
    *)
      set +u
      # shellcheck disable=SC1091
      source /opt/ros/humble/setup.bash
      set -u
      ;;
  esac
fi

exec "${ROOT}/build/yolo26_zed_deploy" \
  --engine "${ENGINE}" \
  --manifest "${MANIFEST}" \
  --output "${OUTPUT_DIR}" \
  "$@"
