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

从仓库根目录执行。仅 CPU 测试需要 Bash、支持 C++17 的 g++、pkg-config 和 OpenCV 4 开发包，使用模拟推理输出，不需要显卡、相机或模型权重。

```bash
bash tests/check.sh
```

## 实机运行

另需 CMake 3.20+、CUDA、TensorRT C++ SDK（含 ONNX Parser）、ZED SDK 和 nlohmann/json。ROS 2 Humble 可选。先准备与模型配置匹配的 `models/cube_v1/best.onnx`。如 SDK 不在默认目录，先设置 `TENSORRT_ROOT` 或调整 CMake 路径。

```bash
bash scripts/check_env.sh
bash scripts/build.sh
bash scripts/build_engine_cpp.sh
bash scripts/run_zed.sh --show-top-band
```

启用 ROS 2 时使用 `bash scripts/run_zed.sh --ros-publish`。启动前请另存需要保留的同名录像与日志，默认写到 `runs/realtime.avi` 和 `runs/predictions.jsonl`。

## 数据与输出约定

- 类别：`0 blue`、`1 red`、`2 sky`（红蓝双色方块）。`sky` 是一个实例，不按两个颜色拆分。
- 默认模型配置见 [model.yaml](models/cube_v1/model.yaml)。当前推理代码要求静态输入 `[1,3,640,640]`、输出 `[1,39,8400]` 与 `[1,32,160,160]`，I/O 类型为 FP32。
- 位置单位为米，左相机坐标系，X 向前、Y 向左、Z 向上。位置代表可见表面，不等于立方体几何中心。
- `RED_TOP` 和 `BLUE_TOP` 表示有效的朝上颜色；`SIDE_TOP` 和 `UNKNOWN` 不提供有效颜色。下游应检查 `top_state_valid`。
- 普通 Git 检出不包含训练集、权重、Engine、录像或构建产物。迁移前请另外核对这些资源的存放位置与校验值。
