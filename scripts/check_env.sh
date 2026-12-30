#!/usr/bin/env bash
set -u

TRT_ROOT="${TENSORRT_ROOT:-/usr/local/cuda-12.8}"
ZED_ROOT="${ZED_ROOT:-/usr/local/zed}"

section() {
  printf '\n===== %s =====\n' "$1"
}

section "OS / kernel"
uname -a

section "NVIDIA driver"
nvidia-smi 2>&1 || true
ls -l /dev/nvidia* 2>&1 || true

section "CUDA compiler"
NVCC="$(command -v nvcc || echo "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc")"
"$NVCC" --version 2>&1 || true

section "OpenCV C++"
pkg-config --modversion opencv4 2>&1 || true

section "nlohmann JSON"
ls -l /usr/include/nlohmann/json.hpp 2>&1 || true

section "ROS 2 (optional publisher)"
ls -ld /opt/ros/humble 2>&1 || true
ls -l /opt/ros/humble/lib/librclcpp.so 2>&1 || true
ls -l /opt/ros/humble/share/geometry_msgs/cmake 2>&1 || true

section "TensorRT C++ SDK"
printf 'TRT_ROOT=%s\n' "${TRT_ROOT}"
ls -l "${TRT_ROOT}/include/NvInfer.h" 2>&1 || true
ls -l "${TRT_ROOT}"/lib*/libnvinfer.so 2>&1 || true
ls -l "${TRT_ROOT}"/lib*/libnvonnxparser.so 2>&1 || true
ls -l "${TRT_ROOT}"/lib*/libnvinfer_plugin.so 2>&1 || true

section "ZED SDK"
ls -ld "${ZED_ROOT}/include" "${ZED_ROOT}/lib" 2>&1 || true
ls -l "${ZED_ROOT}/lib/libsl_zed.so" 2>&1 || true

if [[ "${1:-}" == --python ]]; then
  section "Optional Python packages (current environment)"
  python3 -c 'import tensorrt as trt; print("TensorRT", trt.__version__, trt.__file__)' 2>&1 || true
  python3 -c 'import pyzed.sl as sl; print("pyzed", sl.__file__)' 2>&1 || true
fi

section "ZED USB"
lsusb 2>&1 | grep -i 2b03 || true
lsusb -t 2>&1 || true
ls -l /dev/video* 2>&1 || true

section "Current display"
printf 'DISPLAY=%s\n' "${DISPLAY:-<unset>}"
printf 'XDG_SESSION_TYPE=%s\n' "${XDG_SESSION_TYPE:-<unset>}"

section "Camera users"
ps -eo pid,comm | grep -Ei 'zed' || true
