# YOLO26 Cube C++ 实时检测（完整功能）

当前实时链路已恢复完整功能：

```text
ZED 左目图像 + 深度/XYZ 点云
→ TensorRT FP16 推理
→ bbox + class + score + mask
→ 天空方块顶面颜色/朝向判断
→ 可见表面米制三维坐标 XYZ
→ OpenCV 叠加显示（mask、顶面状态、可选顶面统计带、XYZ 标签）
→ runs/realtime.avi
→ runs/predictions.jsonl
→ 可选 ROS 2 PoseArray + JSON 元数据发布
```

坐标约定：

```text
坐标系：RIGHT_HANDED_Z_UP_X_FWD（ROS REP-103）
X = 向前
Y = 向左
Z = 向上
单位：米
原点：ZED 左目光心
```

## 目录

```text
YOLO26_cube_seg_official/
├── CMakeLists.txt
├── include/
│   ├── deploy_types.hpp
│   ├── model_config.hpp
│   ├── tensorrt_engine.hpp
│   ├── yolo_seg.hpp
│   ├── sky_top.hpp
│   ├── position.hpp
│   └── ros_publisher.hpp
├── src/
│   ├── onnx_to_engine.cpp    # ONNX → TensorRT engine
│   ├── tensorrt_engine.cpp   # engine 加载和推理
│   ├── yolo_seg.cpp          # 预处理、解码、NMS、mask、叠加绘制
│   ├── sky_top.cpp           # 顶面红/蓝/侧面判断
│   ├── position.cpp          # ZED XYZ 点云三维坐标估计
│   ├── ros_publisher.cpp     # 可选 ROS 2 发布
│   └── zed_main.cpp          # ZED 实时主程序
├── scripts/
│   ├── build.sh
│   ├── build_engine_cpp.sh
│   ├── run_zed.sh
│   └── check_env.sh
└── models/cube_v1/
```

## 编译

```bash
cd /home/ceiling/桌面/YOLO26_cube_seg_official
bash scripts/build.sh
```

不需要激活 conda。C++ 工程链接：

```text
/home/ceiling/tools/TensorRT-10.16.1
/usr/local/cuda-12.8
/usr/local/zed
```

顶面判断和坐标模块现在默认编译并接入实时程序。检测到本机
`/opt/ros/humble` 时会自动编译 ROS 2 发布器；没有 ROS 2 开发包时仍可正常
构建普通实时程序。

## 构建 Engine

```bash
bash scripts/build_engine_cpp.sh --workspace-mb 4096
```

默认：

```text
ONNX:   models/cube_v1/best.onnx
Engine: models/cube_v1/best_fp16.engine
```

## ZED 实时检测

```bash
bash scripts/run_zed.sh
```

默认已启用：

- ZED 深度（默认 `NEURAL`）和 XYZ 点云；
- `sky` 方块顶面状态判断；
- 所有目标 mask 中心区域的三维坐标估计；
- 画面显示顶面状态和 `XYZ ±x ±y ±z m`；
- 自动录像 `runs/realtime.avi`；
- 逐帧 JSONL `runs/predictions.jsonl`。

常用选项：

```bash
# 在画面中画出顶面统计带
bash scripts/run_zed.sh --show-top-band

# 切换 ZED 深度模式
bash scripts/run_zed.sh --depth-mode NEURAL_LIGHT

# 不写 JSONL
bash scripts/run_zed.sh --no-jsonl

# 启用 ROS 2 发布
bash scripts/run_zed.sh --ros-publish
```

按 `q` 或 `Esc` 退出。

## 输出说明

### 顶面状态

```text
RED_TOP    红色顶面朝上
BLUE_TOP   蓝色顶面朝上
SIDE_TOP   顶面左右半区红蓝明显相反，判为侧面朝上
UNKNOWN    像素覆盖不足或没有实例 mask
```

对应阈值可通过 `--top-band-ratio`、`--red-dominance`、`--blue-dominance`
调整。

### 三维坐标

`position.cpp` 取实例 mask 中心区域内的有效 XYZ 点，做中位数和离群点滤波，
输出当前视角下目标可见表面的稳健中心点。它不代表物体精确几何中心。

JSONL 每行是一帧，包含：

```text
frame_index / timestamp_ns
inference_ms / depth_ms / top_ms / position_ms / total_ms
detections[]
  class_id / class_name / score / bbox_xyxy / center_uv
  has_mask / truncated
  top_state / top_state_valid / top_confidence / top_metrics
  position_valid / position_m{x,y,z,distance_m,valid_point_count,reason}
  coordinate_frame
```

### ROS 2（可选）

```bash
bash scripts/run_zed.sh --ros-publish
```

发布：

```text
/sky_cube/poses             geometry_msgs/msg/PoseArray
/sky_cube/detections_json   std_msgs/msg/String
```

可用 `--ros-frame-id`、`--ros-pose-topic`、`--ros-meta-topic` 修改。
`PoseArray` 只包含坐标有效目标，顺序与 JSON 元数据中的有效目标一致。

## 模型输出

```text
input:
  images  [1, 3, 640, 640]  float32

output0:
  [1, 39, 8400]  = 4 bbox + 3 class + 32 mask coefficients

output1:
  [1, 32, 160, 160] = mask prototypes
```

## 已知事项

- 运行完整链路需要可用的 NVIDIA GPU、ZED SDK 和 ZED 相机。
- 每次运行都会覆盖 `runs/realtime.avi` 和 `runs/predictions.jsonl`。
- `model.yaml` 中 `dataset_version: cube_dataset_pending` 当前不影响推理。
