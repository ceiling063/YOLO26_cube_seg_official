# YOLO26 方块检测 C++ 部署与运行文档

本文记录当前工程已经实际跑通的完整操作流程。

当前实时功能已恢复完整链路：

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
/home/ceiling/桌面/YOLO26_cube_seg

C++ 部署工程：
/home/ceiling/桌面/YOLO26_cube_seg_official

模型目录：
/home/ceiling/桌面/YOLO26_cube_seg_official/models/cube_v1

TensorRT C++ SDK：
/home/ceiling/tools/TensorRT-10.16.1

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
├── README_CPP_DEPLOY.md
├── DEPLOYMENT_GUIDE.md
├── include/
│   ├── deploy_types.hpp
│   ├── model_config.hpp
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
└── models/cube_v1/
```

---

## 3. 环境检查

执行：

```bash
cd /home/ceiling/桌面/YOLO26_cube_seg_official
bash scripts/check_env.sh
```

重点确认：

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
ls -l /home/ceiling/tools/TensorRT-10.16.1/include/NvInfer.h
ls -l /home/ceiling/tools/TensorRT-10.16.1/lib/libnvinfer.so
ls -l /home/ceiling/tools/TensorRT-10.16.1/lib/libnvonnxparser.so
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
TensorRT 10.16.1
CUDA 12.8
OpenCV 4.5.4
ZED SDK
```

---

## 5. 模型输入输出约定

当前模型：

```text
models/cube_v1/best.pt
models/cube_v1/best.onnx
models/cube_v1/best_fp16.engine
models/cube_v1/model.yaml
models/cube_v1/metrics.json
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

## 6. 从 best.pt 重新导出 ONNX

只有重新训练或更换模型时才需要。

```bash
source /home/ceiling/anaconda3/etc/profile.d/conda.sh
conda activate yolo_cu128

python - <<'PY'
from pathlib import Path
from ultralytics import YOLO

pt = Path("/home/ceiling/桌面/YOLO26_cube_seg_official/models/cube_v1/best.pt")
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

path = "/home/ceiling/桌面/YOLO26_cube_seg_official/models/cube_v1/best.onnx"
session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

print("inputs:")
for item in session.get_inputs():
    print(item.name, item.shape, item.type)

print("outputs:")
for item in session.get_outputs():
    print(item.name, item.shape, item.type)
PY
```

PT/ONNX 一致性检查：

```bash
cd /home/ceiling/桌面/YOLO26_cube_seg

python scripts/check_pt_onnx_consistency.py \
  --pt /home/ceiling/桌面/YOLO26_cube_seg_official/models/cube_v1/best.pt \
  --onnx /home/ceiling/桌面/YOLO26_cube_seg_official/models/cube_v1/best.onnx \
  --output /home/ceiling/桌面/YOLO26_cube_seg/artifacts/pt_onnx_consistency_val.json
```

---

## 7. 重新构建 TensorRT Engine

### 7.1 使用工程内 C++ Builder

```bash
cd /home/ceiling/桌面/YOLO26_cube_seg_official
bash scripts/build_engine_cpp.sh --workspace-mb 4096
```

默认输入输出：

```text
ONNX:   models/cube_v1/best.onnx
Engine: models/cube_v1/best_fp16.engine
```

脚本会先备份旧 engine：

```text
best_fp16.engine.before_cpp.YYYYMMDD_HHMMSS.bak
```

FP32 构建：

```bash
bash scripts/build_engine_cpp.sh --no-fp16
```

### 7.2 使用 trtexec

```bash
cd /home/ceiling/桌面/YOLO26_cube_seg_official

export LD_LIBRARY_PATH=/home/ceiling/tools/TensorRT-10.16.1/lib:$LD_LIBRARY_PATH

/home/ceiling/tools/TensorRT-10.16.1/bin/trtexec \
  --onnx=models/cube_v1/best.onnx \
  --saveEngine=models/cube_v1/best_fp16.engine \
  --fp16 \
  --memPoolSize=workspace:4096
```

不要写成：

```text
--memPoolSize=workspace:4096MiB
```

### 7.3 验证 Engine

```bash
export LD_LIBRARY_PATH=/home/ceiling/tools/TensorRT-10.16.1/lib:$LD_LIBRARY_PATH

/home/ceiling/tools/TensorRT-10.16.1/bin/trtexec \
  --loadEngine=/home/ceiling/桌面/YOLO26_cube_seg_official/models/cube_v1/best_fp16.engine \
  --shapes=images:1x3x640x640 \
  --iterations=10
```

---

## 8. ZED 实时检测和录像

### 8.1 启动

```bash
cd /home/ceiling/桌面/YOLO26_cube_seg_official
bash scripts/run_zed.sh
```

当前默认配置：

```text
分辨率：HD720
帧率：30 FPS
深度：NEURAL（默认启用）
坐标：RIGHT_HANDED_Z_UP_X_FWD，单位米
输入：ZED 左目
输出：runs/realtime.avi、runs/predictions.jsonl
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
runs/realtime.avi
runs/predictions.jsonl
```

JSONL 每行一帧，包含 `frame_index`、`timestamp_ns`、耗时、顶面状态及
`top_metrics`、bbox、类别、分数、坐标 `position_m` 和无效原因。

注意：

- 每次运行都会覆盖 `runs/realtime.avi` 和 `runs/predictions.jsonl`；
- 使用 `q` 或 `Esc` 正常退出才能正确结束录像文件；
- 视频是画好框、mask、顶面状态和 XYZ 标签的结果；
- 使用 MJPEG AVI，避免当前系统缺少 MPEG-4 解码器导致 MP4 打不开；
- 加 `--no-jsonl` 可以在高帧率调试时关闭 JSONL 写入。

### 8.3 更换模型路径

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
models/cube_v1/model.yaml
```

当前：

```yaml
conf: 0.35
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

默认输出目录是 `runs/`，主程序会写入 `realtime.avi` 和 `predictions.jsonl`。
深度模式可用 `--depth-mode NEURAL_LIGHT` 等方式临时切换。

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
| mask 阈值 | `0.5F` |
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
runs/predictions.jsonl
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

`model.yaml` 当前仍是：

```yaml
dataset_version: cube_dataset_pending
```

当前精简 C++ 运行时不解析该字段，不影响实时检测。

正式交付前改成真实版本，例如：

```yaml
dataset_version: cube_dataset_20261212
```

### 11.2 录像覆盖

每次运行都会覆盖：

```text
runs/realtime.avi
```

需要保留旧录像时运行后手动重命名。

### 11.3 深度和坐标默认开启

当前固定：

```cpp
init.depth_mode = sl::DEPTH_MODE::NEURAL;
runtime.enable_depth = true;
```

如果某个深度模式在目标机器上不稳定，可先用
`bash scripts/run_zed.sh --depth-mode NEURAL_LIGHT` 验证，不要直接关闭深度，
否则 XYZ 坐标不可用。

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

先确认 NVIDIA 驱动、CUDA 和 ZED SDK 版本匹配：

```bash
nvidia-smi
ls -l /dev/nvidia*
bash scripts/check_env.sh
```

当前程序默认使用 `NEURAL` 深度。若目标 GPU 显存或性能不足，可尝试：

```bash
bash scripts/run_zed.sh --depth-mode NEURAL_LIGHT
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
runs/realtime.avi
runs/predictions.jsonl
```

按 `q` 或 `Esc` 退出并完成录像。
