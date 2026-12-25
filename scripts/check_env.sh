#!/usr/bin/env bash
set -u

TRT_ROOT="${TENSORRT_ROOT:-/home/ceiling/tools/TensorRT-10.16.1}"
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
nvcc --version 2>&1 || true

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
ls -l "${TRT_ROOT}/lib/libnvinfer.so" 2>&1 || true
ls -l "${TRT_ROOT}/lib/libnvonnxparser.so" 2>&1 || true

section "TensorRT Python"
if [[ -f /home/ceiling/anaconda3/etc/profile.d/conda.sh ]]; then
  # shellcheck disable=SC1091
  source /home/ceiling/anaconda3/etc/profile.d/conda.sh
  conda activate yolo_cu128 2>/dev/null || true
fi
python - <<'PY' 2>&1 || true
try:
    import tensorrt as trt
    print("tensorrt", trt.__version__)
    print("module", trt.__file__)
except Exception as exc:
    print("import tensorrt failed:", repr(exc))
PY

section "ZED SDK"
ls -ld "${ZED_ROOT}/include" "${ZED_ROOT}/lib" 2>&1 || true
ls -l "${ZED_ROOT}/lib/libsl_zed.so" 2>&1 || true
python - <<'PY' 2>&1 || true
try:
    import pyzed.sl as sl
    print("pyzed OK", sl.__file__)
except Exception as exc:
    print("import pyzed.sl failed:", repr(exc))
PY

section "ZED USB"
lsusb 2>&1 | grep -i 2b03 || true
lsusb -t 2>&1 || true
ls -l /dev/video* 2>&1 || true

section "Current display"
printf 'DISPLAY=%s\n' "${DISPLAY:-<unset>}"
printf 'XDG_SESSION_TYPE=%s\n' "${XDG_SESSION_TYPE:-<unset>}"

section "Camera users"
ps -eo pid,comm,args | grep -Ei 'ZED|zed_wrapper|zed_video_recorder|yolo26_zed' | grep -v grep || true
