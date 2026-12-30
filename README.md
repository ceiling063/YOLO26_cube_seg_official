# YOLO26 方块实例分割与三维定位

面向 ROBOCON 的 C++17 视觉部署项目。ZED 左目图像经 TensorRT 分割得到每个方块的掩膜，再用对应 XYZ 点云估计可见表面的位置。对双色方块额外判断朝向，可通过 ROS 2 发布定位结果。

## 从这里开始

| 任务 | 说明 |
| --- | --- |
| 配环境、导出 ONNX、构建 Engine | [部署与运行指南](docs/DEPLOYMENT_GUIDE.md) |
| 了解实时流程、坐标系与输出 | [C++ 实时检测说明](docs/README_CPP_DEPLOY.md) |
| 检查双色方块朝向 | [sky_top 优化笔记](docs/sky_top_部署优化笔记.md) |
| 复测、检查改动或回退 | [代码检查与 Git 笔记](docs/部署代码检查与Git笔记.md) |

指南中的绝对路径和实测结果来自原开发机，换机时请调整。`src/` 是实现，`include/` 是接口，`scripts/` 提供构建与启动脚本，`tests/` 提供 CPU 测试。

## 快速验证

从仓库根目录执行。CPU 测试使用模拟推理输出，需要 Bash、支持 C++17 浮点 `std::from_chars` 的编译器（本机 g++ 11）、pkg-config 和 OpenCV 4 开发包，无需显卡、相机或模型权重。

```bash
bash tests/check.sh
```

## 实机运行

本机已配置第三版 YOLO26s-seg。将 ZED 直连 USB 3 接口，关闭 ZED Explorer、ZED Studio 和其他占用相机的程序，然后在项目根目录执行以下命令。

```bash
bash scripts/run_zed.sh
```

- 顶面判断默认开启。如需画出顶面统计带，可加 `--show-top-band`。
- 启动后确认窗口有实时画面和 XYZ 标签。点击画面，按 **Q** 或 **Esc** 结束录像。每次启动自动新建 `runs/cube_v3_yolo26s/<时间戳>/`，内有 `realtime.avi` 和 `predictions.jsonl`。
- 在本机直接运行，无需激活 Conda。`bash scripts/run_zed.sh --check` 会检查 GPU 和 USB，加载引擎并用一张灰图做推理。此命令不会打开相机、录像或发布 ROS 2 消息。
- 默认 HD720、30 FPS、NEURAL 深度。需要更轻量的深度模式时加 `--depth-mode NEURAL_LIGHT`。ROS 2 发布默认关闭，联调时加 `--ros-publish`。
- 临时对比第二版可执行 `MODEL_DIR="$PWD/models/cube_v2_yolo26s" bash scripts/run_zed.sh`。

新机器需另备 CMake 3.20+、CUDA、TensorRT C++ SDK、ZED SDK、nlohmann/json 与模型文件。仅在首次构建或更换环境时，按[部署指南](docs/DEPLOYMENT_GUIDE.md)编译程序并根据匹配的 FP16 ONNX 构建引擎。

## 数据与输出约定

- 类别：`0 blue`、`1 red`、`2 sky`（红蓝双色方块）。`sky` 是一个实例，不按两个颜色拆分。
- 当前默认模型为 `models/cube_v3_yolo26s/`，使用识别数据集 3（训练 1118 张、验证 279 张）的第 53 轮最佳权重。部署阈值为置信度 0.85、同类框 NMS IoU 0.50。
- 默认模型配置见 [model.yaml](models/cube_v3_yolo26s/model.yaml)。当前推理代码要求静态输入 `[1,3,640,640]`、输出 `[1,39,8400]` 与 `[1,32,160,160]`，I/O 类型为 FP32。
- 位置单位为米，左相机坐标系，X 向前、Y 向左、Z 向上。位置代表可见表面，不等于立方体几何中心。
- `RED_TOP` 和 `BLUE_TOP` 表示有效的朝上颜色；`SIDE_TOP` 和 `UNKNOWN` 不提供有效颜色。下游应检查 `top_state_valid`。
- 普通 Git 检出不包含训练集、权重、Engine、录像或构建产物。迁移前请另外核对这些资源的存放位置与校验值。

## 第三版离线复测

在数据集 3 的 279 张验证图上，固定同一份第三版引擎和上述阈值，按置信度从高到低匹配同类实例，每个标注只匹配一次，要求掩膜 IoU ≥ 0.50。修正掩膜去补边和缩放顺序后，610 个匹配实例的平均掩膜 IoU 从 91.65% 提高到 95.10%。两次均有 16 个误检和 17 个漏检。该指标只反映已匹配的轮廓与标注的重合度，实机深度精度仍需单独测量。
