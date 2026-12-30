# YOLO26 Cube C++ 实时检测（完整功能）

当前实时链路已恢复完整功能：

```text
ZED 左目图像 + 深度/XYZ 点云
→ TensorRT FP16 推理
→ bbox + class + score + mask
→ 天空方块顶面颜色/朝向判断
→ 可见表面米制三维坐标 XYZ
→ OpenCV 叠加显示（mask、顶面状态、可选顶面统计带、XYZ 标签）
→ runs/cube_v3_yolo26s/<时间戳>/realtime.avi
→ runs/cube_v3_yolo26s/<时间戳>/predictions.jsonl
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
│   ├── parse_number.hpp
│   ├── tensorrt_engine.hpp
│   ├── yolo_seg.hpp
│   ├── sky_top.hpp
│   ├── position.hpp
│   └── ros_publisher.hpp
├── src/
│   ├── onnx_to_engine.cpp    # ONNX → TensorRT engine
│   ├── tensorrt_engine.cpp   # engine 加载和推理
│   ├── model_config.cpp      # 模型输入、类别和阈值检查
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
└── models/cube_v3_yolo26s/
```

## 编译

```bash
cd /home/ceiling/桌面/YOLO26_cube_seg_official
bash scripts/build.sh
```

本机使用 g++ 11 编译 C++17，构建和运行均无需激活 Conda。`bash scripts/check_env.sh` 检查本机 C++ 部署环境，添加 `--python` 时才额外检查当前 Python 包。工程默认链接以下目录的库。

```text
/usr/local/cuda-12.8  (TensorRT 11, 与 ZED SDK 同版本)
/usr/local/zed
```

顶面判断和坐标模块现在默认编译并接入实时程序。检测到本机
`/opt/ros/humble` 时会自动编译 ROS 2 发布器；没有 ROS 2 开发包时仍可正常
构建普通实时程序。

## 构建 Engine

本机已有第三版引擎，日常实测可直接跳至下一节。

```bash
bash scripts/build_engine_cpp.sh --workspace-mb 4096
```

默认（TRT 11 强类型，精度由 ONNX 决定）：

```text
ONNX:   models/cube_v3_yolo26s/best_fp16.onnx  → FP16 engine（推荐）
Engine: models/cube_v3_yolo26s/best_fp16.engine
```

FP32/TF32：`ONNX=$PWD/models/cube_v3_yolo26s/best.onnx ENGINE=$PWD/models/cube_v3_yolo26s/best.engine bash scripts/build_engine_cpp.sh --workspace-mb 4096`

## ZED 实时检测

启动前可用 `bash scripts/run_zed.sh --check` 查看显卡和 USB 状态，并通过第三版引擎推理一张灰图。自检无需接入相机，也不写录像或发布 ROS 2 消息。接入 ZED 后，在项目根目录执行以下命令启动实测。

```bash
bash scripts/run_zed.sh
```

默认已启用：

- ZED 深度（默认 `NEURAL`，TensorRT 11）和 XYZ 点云；
- `sky` 方块顶面状态判断；
- 所有目标 mask 中心区域的三维坐标估计；
- 画面显示顶面状态和 `XYZ ±x ±y ±z m`；
- 自动录像 `runs/cube_v3_yolo26s/<时间戳>/realtime.avi`；
- 逐帧 JSONL `runs/cube_v3_yolo26s/<时间戳>/predictions.jsonl`。

常用选项：

```bash
# 在画面中画出顶面统计带
bash scripts/run_zed.sh --show-top-band

# 切换 ZED 深度模式（TRT 11 下 NEURAL 可用）
bash scripts/run_zed.sh --depth-mode NEURAL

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
SIDE_TOP   顶面左右半区红蓝明显相反，或两色占比接近
UNKNOWN    像素覆盖不足或没有实例 mask
```

`--top-band-ratio` 调整统计带高度。两个颜色阈值都针对红色占比。红色占比 ≥ `--red-dominance`（默认 0.62）判红顶，≤ `--blue-dominance`（默认 0.38）判蓝顶。左右明显分色时优先判为 `SIDE_TOP`。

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

## 切换模型与保存结果

默认引擎为 `models/cube_v3_yolo26s/best_fp16.engine`。在项目根目录执行 `MODEL_DIR="$PWD/models/cube_v2_yolo26s" bash scripts/run_zed.sh --show-top-band` 可临时切换第二版，程序会同时选择对应的 model.yaml。

启动脚本默认按模型名和启动时间分目录保存结果。手动指定 `OUTPUT_DIR` 或 `--output` 时请使用空目录。直接运行 C++ 二进制会跳过脚本的同名文件保护。
