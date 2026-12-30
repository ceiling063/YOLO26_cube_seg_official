# YOLO26 方块检测 C++ 部署与运行文档

本机已完成第三版模型的离线推理验证。接入 ZED 后，按第 8 节验证采集、深度和录像。实时处理流程如下。

```text
ZED 左目画面 + 深度/XYZ 点云
→ TensorRT FP16 推理
→ bbox + class + score + mask
→ 天空方块顶面颜色判断
→ 可见表面米制 XYZ 三维坐标
→ OpenCV 实时显示
→ 自动录像 + JSONL
→ 可选 ROS 2 发布
```

顶面判断、XYZ 坐标和 JSONL 默认启用；ROS 2 发布器在检测到本机
ROS 2 Humble 开发包时自动编译，运行时通过 `--ros-publish` 发布。

---

## 1. 路径约定

```text
训练/导出工程：
/home/ceiling/桌面/yolo26 训练-s

C++ 部署工程：
/home/ceiling/桌面/YOLO26_cube_seg_official

模型目录：
/home/ceiling/桌面/YOLO26_cube_seg_official/models/cube_v3_yolo26s
（旧模型包含 cube_v2_yolo26s、cube_v2_yolo26n 和 cube_v1_yolo26s）

TensorRT C++ SDK（与 ZED SDK 同版本，TensorRT 11，CUDA 12.8 自带）：
/usr/local/cuda-12.8

ZED SDK：
/usr/local/zed
```

常用进入命令：

```bash
cd /home/ceiling/桌面/YOLO26_cube_seg_official
```

---

## 2. 当前工程结构

```text
YOLO26_cube_seg_official/
├── CMakeLists.txt
├── README.md
├── docs/
│   ├── README_CPP_DEPLOY.md
│   └── DEPLOYMENT_GUIDE.md
├── tests/                  # 无需 GPU 的 CPU 测试
├── include/
│   ├── deploy_types.hpp
│   ├── model_config.hpp
│   ├── parse_number.hpp     # 命令行和模型配置共用的数值检查
│   ├── tensorrt_engine.hpp
│   ├── yolo_seg.hpp
│   ├── sky_top.hpp          # 天空方块顶面判断
│   ├── position.hpp         # ZED XYZ 三维坐标估计
│   └── ros_publisher.hpp    # 可选 ROS 2 发布
├── src/
│   ├── onnx_to_engine.cpp   # ONNX → TensorRT engine
│   ├── tensorrt_engine.cpp  # engine 加载、CUDA buffer、enqueueV3
│   ├── model_config.cpp     # 读取 model.yaml
│   ├── yolo_seg.cpp         # 预处理、后处理、NMS、mask、绘图
│   ├── zed_main.cpp         # ZED 实时显示、坐标、JSONL、录像
│   ├── sky_top.cpp          # 天空方块顶面判断
│   ├── position.cpp         # ZED XYZ 三维坐标估计
│   └── ros_publisher.cpp    # 可选 ROS 2 PoseArray/JSON 发布
├── scripts/
│   ├── check_env.sh
│   ├── build.sh
│   ├── build_engine_cpp.sh
│   └── run_zed.sh
└── models/cube_v3_yolo26s/
```

---

## 3. 环境检查

执行：

```bash
cd /home/ceiling/桌面/YOLO26_cube_seg_official
bash scripts/check_env.sh
```

默认检查 C++ 和设备环境。需要查看当前 Python 环境的 TensorRT 和 pyzed 时使用 `bash scripts/check_env.sh --python`。脚本不会切换 Conda 环境。

### 3.1 NVIDIA 驱动

```bash
nvidia-smi
ls -l /dev/nvidia*
```

必须正常。

### 3.2 CUDA

```bash
nvcc --version
```

当前预期：

```text
CUDA 12.8
```

### 3.3 TensorRT Python

仅 Python 导出和检查需要：

```bash
source /home/ceiling/anaconda3/etc/profile.d/conda.sh
conda activate yolo_cu128
python -c "import tensorrt as trt; print(trt.__version__)"
```

当前预期：

```text
10.16.1.11
```

这是 conda 环境里的 Python 版 TensorRT，只用于检查/实验；C++ 运行时和
ZED SDK 5.5.1 统一使用 CUDA 12.8 自带的 **TensorRT 11**（`libnvinfer.so.11`）。
不要混链：ZED 的 NEURAL 深度模块 `libsl_ai.so` 是按 TensorRT 11 编译的，
若部署程序链接 TensorRT 10，`libsl_ai.so` 的符号会被绑到 TRT 10 上，
初始化 NEURAL 深度时段错误。

注意 Python 属性是：

```python
trt.__version__
```

不是：

```python
trt.version
```

### 3.4 TensorRT C++ SDK

```bash
ls -l /usr/local/cuda-12.8/include/NvInfer.h
ls -l /usr/local/cuda-12.8/lib64/libnvinfer.so
ls -l /usr/local/cuda-12.8/lib64/libnvonnxparser.so
```

C++ 不需要激活 conda。

### 3.5 ZED

```bash
lsusb | grep -i 2b03
lsusb -t
ls -l /dev/video*
```

ZED 应使用 USB 3.0，速率应为：

```text
5000M
```

测试官方工具：

```bash
ZED_Explorer
```

测试完必须关闭 ZED Explorer，否则会占用相机。

---

## 4. 编译 C++

本机使用 g++ 11，要求 C++17 标准库支持浮点 `std::from_chars`。在普通终端即可编译。脚本会在子进程中加载本机的 ROS 2 Humble 环境。用 `bash scripts/build.sh -DENABLE_ROS2=OFF` 可以禁用发布器，恢复时指定 `-DENABLE_ROS2=ON`。

```bash
cd /home/ceiling/桌面/YOLO26_cube_seg_official
bash scripts/build.sh
```

生成：

```text
build/yolo26_onnx_to_engine
build/yolo26_zed_deploy
```

当前实际链接：

```text
TensorRT 11.0（/usr/local/cuda-12.8/lib64/libnvinfer.so.11）
CUDA 12.8
OpenCV 4.5.4
ZED SDK 5.5.1
```

---

## 5. 模型输入输出约定

当前模型：

```text
models/cube_v3_yolo26s/best.pt
models/cube_v3_yolo26s/best.onnx        FP32 ONNX
models/cube_v3_yolo26s/best_fp16.onnx   FP16 ONNX（I/O 仍 float32，TRT 11 构建 FP16 engine 用）
models/cube_v3_yolo26s/best_fp16.engine TensorRT 11 FP16 engine
models/cube_v3_yolo26s/model.yaml
models/cube_v3_yolo26s/onnx_check.json
```

ONNX 输入输出：

```text
输入：
  images  [1, 3, 640, 640]  float32

输出：
  output0 [1, 39, 8400]     float32
  output1 [1, 32, 160, 160] float32
```

含义：

```text
output0 = 4 bbox + 3 class scores + 32 mask coefficients
output1 = 32 mask prototypes
```

---

## 6. 第二版 ONNX 导出记录

本节保留第二版的路径和验证结果。第三版已完成转换，本机实测直接使用第 8 节。第三版的导出参数和验证结果保存在 `models/cube_v3_yolo26s/转换说明.md` 和 `onnx_check.json` 中。

```bash
source /home/ceiling/anaconda3/etc/profile.d/conda.sh
conda activate yolo_cu128

python - <<'PY'
from pathlib import Path
from ultralytics import YOLO

pt = Path("/home/ceiling/桌面/YOLO26_cube_seg_official/models/cube_v2_yolo26s/best.pt")
model = YOLO(str(pt))
onnx_path = model.export(
    format="onnx",
    imgsz=640,
    half=False,
    dynamic=False,
    simplify=True,
    opset=17,
)
print("ONNX:", onnx_path)
PY
```

检查 ONNX：

```bash
python - <<'PY'
import onnxruntime as ort

path = "/home/ceiling/桌面/YOLO26_cube_seg_official/models/cube_v2_yolo26s/best.onnx"
session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

print("inputs:")
for item in session.get_inputs():
    print(item.name, item.shape, item.type)

print("outputs:")
for item in session.get_outputs():
    print(item.name, item.shape, item.type)
PY
```

导出 FP16 ONNX（给 TensorRT 11 强类型网络构建 FP16 engine；I/O 仍是 float32）：

```bash
mkdir -p /tmp/yolo_fp16 && cp models/cube_v2_yolo26s/best.pt /tmp/yolo_fp16/
python - <<'PY'
from ultralytics import YOLO
model = YOLO("/tmp/yolo_fp16/best.pt")
print(model.export(format="onnx", imgsz=640, dynamic=False, simplify=True,
                   opset=17, quantize=16, device="cpu"))
PY
cp /tmp/yolo_fp16/best.onnx models/cube_v2_yolo26s/best_fp16.onnx
```

PT/ONNX 一致性检查（已跑过的结果记录在同目录 `onnx_check.json`）：

- 20 张 val 图上 PT 与 ONNX 原始输出最大差：bbox 0.0043 px、类别 7.3e-6、mask 系数 7.7e-5、proto 4.1e-5；
- ONNX 在 249 张 val 图上（软件 NMS）Box mAP50-95 0.9842、Mask mAP50-95 0.9138，
  与关闭 end2end 后的 PT val 相差 < 0.0004。训练时验证走 end2end 分支，Mask mAP50-95 为 0.9213。

---

## 7. 重新构建 TensorRT Engine

### 7.1 使用工程内 C++ Builder

本机已有可用引擎，日常启动无需重建。TensorRT 11 是**强类型网络**：精度由 ONNX 张量类型决定，没有旧版
`BuilderFlag::kFP16`。工程里有两份 ONNX：

```text
models/cube_v3_yolo26s/best.onnx        FP32 ONNX → TRT 11 FP32/TF32 engine
models/cube_v3_yolo26s/best_fp16.onnx   FP16 ONNX（I/O 仍为 FP32）→ FP16 engine
```

默认生成 FP16 engine（推荐，与之前 TRT 10 FP16 的速度/精度基本一致）：

```bash
cd /home/ceiling/桌面/YOLO26_cube_seg_official
bash scripts/build_engine_cpp.sh --workspace-mb 4096
```

默认输入输出：

```text
ONNX:   models/cube_v3_yolo26s/best_fp16.onnx
Engine: models/cube_v3_yolo26s/best_fp16.engine
```

生成 FP32/TF32 engine（显式指定 FP32 ONNX 和另一个输出文件名）：

```bash
ONNX=$PWD/models/cube_v3_yolo26s/best.onnx \
ENGINE=$PWD/models/cube_v3_yolo26s/best.engine \
bash scripts/build_engine_cpp.sh --workspace-mb 4096
```

脚本先在目标目录生成临时文件。存在同目录的 `model.yaml` 或设定了 `MANIFEST` 时，脚本会加载临时引擎做一次测试推理。转换或自检失败时保留原引擎。通过后将已有引擎备份为 `best_fp16.engine.before_cpp.<时间戳>.bak`，再替换目标文件。重建默认引擎时也会更新现有 `SHA256SUMS.txt` 中对应的校验值。

`--no-fp16` 只对 TensorRT 10 构建有意义，TRT 11 下忽略。

### 7.2 验证 Engine

从项目根目录执行自检，无需接入 ZED 或打开图形桌面。

```bash
bash scripts/run_zed.sh --check
```

脚本显示显卡、磁盘和 USB 状态，默认引擎有校验清单时还会核对文件。看到 `TensorRT 11 测试推理通过` 表示程序已加载引擎及模型配置，并完成一张 1280×720 灰图的推理。未检测到 ZED 时仅提示。自检不会打开相机、录像或发布 ROS 2 消息。相机取图、深度准确性和实时帧率需接入设备后验证。

本机 `~/tools/TensorRT-10.16.1/bin/trtexec` 只适用于 TRT 10 引擎。比较不同引擎时可在实时运行的终端查看 `infer_ms`。

---

## 8. ZED 实时检测和录像

### 8.1 启动

在项目根目录运行 `bash scripts/run_zed.sh` 即可启动第三版。顶面判断默认开启，需要在画面上显示统计带时再加 `--show-top-band`。启动脚本会优先加载本机 CUDA 12.8 内的 TensorRT 11 和 ZED SDK 库，不更改全局配置。

接入 USB 3 后，可先执行第 7.2 节中的自检。检测不到设备时检查 USB 线和接口，关闭占用相机的其他程序。

```bash
cd /home/ceiling/桌面/YOLO26_cube_seg_official
bash scripts/run_zed.sh
```

当前默认配置：

```text
分辨率：HD720
帧率：30 FPS
深度：NEURAL（默认，TensorRT 11）
坐标：RIGHT_HANDED_Z_UP_X_FWD，单位米
输入：ZED 左目
输出：runs/cube_v3_yolo26s/<时间戳>/realtime.avi、runs/cube_v3_yolo26s/<时间戳>/predictions.jsonl
```

窗口名称：

```text
YOLO26 cube realtime
```

窗口显示：

```text
ZED 左目实时画面
检测框、类别和置信度
实例分割 mask
sky 顶面状态（RED_TOP/BLUE_TOP/SIDE_TOP/UNKNOWN）
XYZ +x +y +z m 位置标签
可选顶面统计带（--show-top-band）
ZED 时间戳实测帧率
单帧处理、推理、深度、顶面、坐标耗时（ms）
```

终端同步输出：

```text
frame=0 detections=... real_fps=... proc_ms=... infer_ms=... depth_ms=... top_ms=... pos_ms=...
```

按：

```text
q
```

或者：

```text
Esc
```

退出程序并完成录像写入。

### 8.2 录像和 JSONL 输出

自动保存：

```text
runs/cube_v3_yolo26s/<时间戳>/realtime.avi
runs/cube_v3_yolo26s/<时间戳>/predictions.jsonl
```

JSONL 每行一帧，包含 `frame_index`、`timestamp_ns`、耗时、顶面状态及
`top_metrics`、bbox、类别、分数、坐标 `position_m` 和无效原因。

注意：

- 启动脚本为每次测试分配独立目录，并在终端显示实际路径。
- 使用 `q` 或 `Esc` 正常退出才能正确结束录像文件；
- 视频是画好框、mask、顶面状态和 XYZ 标签的结果；
- 使用 MJPEG AVI，避免当前系统缺少 MPEG-4 解码器导致 MP4 打不开；
- 加 `--no-jsonl` 可以在高帧率调试时关闭 JSONL 写入。

### 8.3 更换模型路径

在项目根目录执行 `MODEL_DIR="$PWD/models/cube_v2_yolo26s" bash scripts/run_zed.sh --show-top-band` 可临时切回第二版。也可以分别指定引擎及配置文件。

```bash
ENGINE=/path/to/model.engine \
MANIFEST=/path/to/model.yaml \
bash scripts/run_zed.sh
```

---

## 9. 运行时调整位置

### 9.1 调检测阈值

文件：

```text
models/cube_v3_yolo26s/model.yaml
```

当前：

```yaml
conf: 0.85
iou: 0.50
```

调整：

```text
误检多：提高 conf
漏检多：降低 conf
同一目标多个框：降低 iou
重叠目标被合并：提高 iou
```

只改 `conf`、`iou` 不需要重新编译，直接重新运行即可。

### 9.2 调相机和录像

文件：

```text
src/zed_main.cpp
```

当前关键配置：

```cpp
init.camera_resolution = sl::RESOLUTION::HD720;
init.camera_fps = 30;
init.depth_mode = sl::DEPTH_MODE::NEURAL;
init.coordinate_units = sl::UNIT::METER;
init.coordinate_system = sl::COORDINATE_SYSTEM::RIGHT_HANDED_Z_UP_X_FWD;

runtime.enable_depth = true;
```

启动脚本的默认输出目录是 `runs/<模型名>/<时间戳>/`，主程序会写入 `realtime.avi` 和 `predictions.jsonl`。
深度模式可用 `--depth-mode NEURAL` / `NEURAL_LIGHT` / `PERFORMANCE` / `ULTRA` 临时切换（TRT 11 下 NEURAL 可用）。

可调：

- 分辨率；
- 相机帧率；
- 录像路径；
- 录像帧率；
- 窗口标题；
- HUD 文字位置和大小。

修改后重新编译：

```bash
bash scripts/build.sh
```

### 9.3 调框、mask 和画图

文件：

```text
src/yolo_seg.cpp
```

主要包括：

```text
letterbox
BGR → RGB
0-1 归一化
HWC → CHW
bbox 解码
类别和置信度过滤
同类 NMS
mask prototype 解码
绘制框、mask 和文字
```

常用调整：

| 功能 | 当前值 |
|---|---:|
| letterbox 填充颜色 | `cv::Scalar(114, 114, 114)` |
| 归一化 | `1.0 / 255.0` |
| mask 阈值 | 去除补边并双线性插值后，保留 `logit > 0` 的像素 |
| 检测框文字字号 | `0.48` |
| conf | `model.yaml` |
| iou | `model.yaml` |

修改后重新编译：

```bash
bash scripts/build.sh
```

### 9.4 TensorRT 底层

文件：

```text
src/tensorrt_engine.cpp
```

包含：

```text
createInferRuntime
deserializeCudaEngine
createExecutionContext
cudaStreamCreate
cudaMalloc
cudaMemcpyAsync
enqueueV3
```

一般不需要修改。

### 9.5 ONNX 转 Engine 工具

文件：

```text
src/onnx_to_engine.cpp
```

常用命令：

```bash
bash scripts/build_engine_cpp.sh --workspace-mb 4096
bash scripts/build_engine_cpp.sh --no-fp16
```

---

## 10. 顶面、坐标、JSONL 和 ROS 2

以下功能现在默认参与编译并接入实时程序：

```text
src/sky_top.cpp         天空方块顶面颜色/朝向判断
src/position.cpp        ZED XYZ 深度坐标
src/zed_main.cpp        JSONL 和画面叠加
src/ros_publisher.cpp   可选 ROS 2 PoseArray/JSON 发布
```

### 10.1 顶面判断

对类别名为 `sky` 且存在实例 mask 的目标调用
`estimate_sky_top`，只在方块 mask 最上方统计带内分析红蓝比例，输出：

```text
RED_TOP / BLUE_TOP / SIDE_TOP / UNKNOWN
```

可调参数：

```bash
bash scripts/run_zed.sh   --top-band-ratio 0.20   --red-dominance 0.62   --blue-dominance 0.38   --show-top-band
```

### 10.2 三维坐标

ZED 以米为单位输出 XYZ 点云，实时程序取每个目标 mask 的中心区域，做
中位数和离群点滤波，输出：

```text
X = 向前，Y = 向左，Z = 向上，单位米
```

可调参数：

```bash
bash scripts/run_zed.sh   --min-depth 0.20   --max-depth 20.0   --core-distance-ratio 0.25   --min-depth-points 10
```

### 10.3 JSONL

默认写入：

```text
runs/cube_v3_yolo26s/<时间戳>/predictions.jsonl
```

每帧包含：

```text
frame_index / timestamp_ns
inference_ms / depth_ms / top_ms / position_ms / total_ms
coordinate_system
detections[]
  class_id / class_name / score / bbox_xyxy / center_uv
  has_mask / mask_source / truncated
  top_state / top_state_valid / top_confidence / top_metrics
  position_valid / position_m / coordinate_frame
```

### 10.4 ROS 2 发布

CMake 会自动检测 `/opt/ros/humble`。检测成功时，运行时加 `--ros-publish`：

```bash
bash scripts/run_zed.sh --ros-publish
```

默认话题：

```text
/sky_cube/poses             geometry_msgs/msg/PoseArray
/sky_cube/detections_json   std_msgs/msg/String
```

如果当前机器没有 ROS 2 开发包，工程仍可编译，但 `--ros-publish` 会报错并提示
安装 `ros-humble-rclcpp`、`ros-humble-geometry-msgs`、`ros-humble-std-msgs`
后重新编译。

---

## 11. 当前已知事项

### 11.1 dataset_version

第三版的 `model.yaml` 记录 `dataset_version: cube_dataset_v3`。C++ 运行时读取输入大小、类别、置信度和 IoU 阈值。

### 11.2 录像和日志

脚本默认按模型名和时间戳分目录。若明确指定 `OUTPUT_DIR` 或 `--output`，脚本会在已有同名录像或日志时退出。直接运行二进制会跳过该保护。

### 11.3 深度和坐标默认开启

当前默认：

```cpp
init.depth_mode = sl::DEPTH_MODE::NEURAL;
runtime.enable_depth = true;
```

- 工程默认链接 CUDA 12.8 自带的 TensorRT 11，与 ZED SDK 5.5.1 的 NEURAL
  深度同版本，`--depth-mode NEURAL` / `NEURAL_LIGHT` / `NEURAL_PLUS` 可用；
- 如果链接旧 TensorRT 10（`TENSORRT_ROOT=~/tools/TensorRT-10.16.1`），
  本机程序会在打开相机前拒绝 NEURAL 系列模式。请使用 QUALITY、PERFORMANCE 或 ULTRA。
- 不要直接关闭深度（`DEPTH_MODE::NONE`），否则 XYZ 坐标不可用。

---

## 12. 常见问题

### `CUDA initialization failure with error: 100`

```bash
nvidia-smi
ls -l /dev/nvidia*
```

驱动或设备节点异常。

### `deserializeCudaEngine failed`

engine 与当前 TensorRT/GPU 不匹配：

```bash
bash scripts/build_engine_cpp.sh --workspace-mb 4096
```

### ZED 打开失败

关闭：

```text
ZED Explorer
ZED Studio
zed_wrapper
zed_video_recorder
```

### ZED 段错误或深度初始化失败

如果崩溃堆栈是 `sl::Camera::open → libsl_ai.so → NeuralDepth::init →
libnvinfer.so.10`，原因是 **ZED AI 模块（TRT 11）与程序链接的 TRT 10
符号冲突**。两种办法：

1. 用 TensorRT 11 重新编译工程和 engine（当前默认）：

```bash
bash scripts/build.sh
bash scripts/build_engine_cpp.sh --workspace-mb 4096
bash scripts/run_zed.sh --show-top-band --depth-mode NEURAL
```

2. 临时用经典深度（不加载 `libsl_ai.so`，不需要重编）：

```bash
bash scripts/run_zed.sh --show-top-band --depth-mode QUALITY
```

先确认 NVIDIA 驱动、CUDA 和 ZED SDK 版本匹配：

```bash
nvidia-smi
ls -l /dev/nvidia*
bash scripts/check_env.sh
```

不要直接用 `DEPTH_MODE::NONE`，否则位置坐标功能不可用。

### 录像文件无法播放

必须使用 `q` 或 `Esc` 正常退出程序，不能直接关闭终端。异常退出时视频文件可能没有正确写完。

---

## 13. 最短日常使用流程

编译过一次以后，日常只需要：

```bash
cd /home/ceiling/桌面/YOLO26_cube_seg_official
bash scripts/run_zed.sh
```

实时窗口会显示检测结果、顶面状态和 XYZ 坐标，同时自动录制并写入 JSONL：

```text
runs/cube_v3_yolo26s/<时间戳>/realtime.avi
runs/cube_v3_yolo26s/<时间戳>/predictions.jsonl
```

按 `q` 或 `Esc` 退出并完成录像。
