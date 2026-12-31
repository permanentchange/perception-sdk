# Perception SDK

C++17 原生感知推理库，支持 Ubuntu 22.04 / NVIDIA GPU（x86_64、Jetson Orin）。当前源码版本为 **0.4.0**，公开库为 `libperception.so`。模型权重、ONNX 和 TensorRT Engine 由使用者提供，不随 SDK 打包。平台及精度验收范围见 [VALIDATION](docs/VALIDATION.md)。

| 后端 | 输入 | 输出 | 状态 |
|---|---|---|---|
| CenterPointVoxel | 点云 | Detection | CUDA / TensorRT / libspconv |
| BEVFusionDet | 点云 + 模型声明的多路 RGB 图像 | Detection | CUDA / TensorRT 10.3+ / libspconv；仅 V2 模型契约 |
| BEVFusion | 联合传感器 | Detection + Occupancy | 预留接口，返回 NotSupported |
| GRAE-3DMOT | Detection + FrameContext | Tracking | 正式 ITracker；TensorRT 10.3+ |
| GRAEKFTracker | Detection + FrameContext | 带历史的 Tracking | [GRAE 关联 + XY Kalman](docs/GRAE_KF.md)，提供检测及 CV 组合 |
| CVPredictor | 当前跟踪结果 | 恒速未来轨迹 | 独立 CPU 算法 ICVPredictor |
| CenterPointGRAETrackerCVPredictor / BEVFusionDetGRAETrackerCVPredictor | 对应检测器输入及位姿 | Detection + Tracking（历史）+ Prediction | [CV 组合](docs/CV_PREDICTOR.md) |
| CenterPointGRAETracker | 点云 + FrameContext | Detection + Tracking | ICenterPointGRAETracker；CenterPointVoxel + GRAE |
| BEVFusionDetGRAETracker | 点云 + 多路图像 + FrameContext | Detection + Tracking | IBEVFusionDetGRAETracker；BEVFusionDet + GRAE |

BEVFusionDet 为 **Detection-only**，不伪造 OCC 或速度；五个真实算法可分别构建或一起构建。对外 API 不依赖 CUDA、TensorRT 头文件；同步 `Infer` / `Update`、同实例串行调用，成功结果拥有自己的存储。

## 安装与构建

在目标平台配置匹配的 CUDA、TensorRT 和 yaml-cpp，并按所选后端准备额外依赖后：

~~~bash
# x86_64
bash install_x86_64.sh --check-only
bash install_x86_64.sh

# Jetson Orin（在 Orin 上执行）
bash install_orin.sh --check-only
bash install_orin.sh
~~~

两个平台脚本均支持五个真实算法的任意非空组合，默认启用 CenterPointVoxel、BEVFusionDet、GRAE、GRAEKFTracker 和 CVPredictor。仅安装 GRAE 的示例：

~~~bash
PERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF PERCEPTION_ENABLE_BEVFUSION_DET=OFF \
  PERCEPTION_ENABLE_GRAE_3DMOT=ON PERCEPTION_ENABLE_GRAE_KF=OFF PERCEPTION_ENABLE_CV_PREDICTOR=OFF bash install_x86_64.sh
~~~

Orin 使用相同选项。仅交付生产库可设置 `BUILD_TESTING=OFF PERCEPTION_BUILD_EXAMPLES=OFF`；GRAE-only 不需要 NVCC、libspconv 或 Protobuf。普通安装默认位于 `~/.local/perception-sdk`，安装后可执行：

~~~bash
source "$HOME/.local/perception-sdk/env.sh"
perception-sdk-version --version
~~~

完整依赖、手工 CMake、CTest 和独立消费者使用方法见 [构建与安装](docs/BUILD_AND_RUN.md)。发行 DEB 见 [打包](docs/PACKAGING.md)。

## 模型与推理

训练仓库负责导出模型计算图与契约；SDK 离线工具在目标 GPU 构建部署资产。运行库只加载已有资产，不依赖训练框架或自动重建 Engine。

- [CenterPointVoxel](docs/CENTERPOINT_VOXEL.md)：模型包、PCD/BIN 示例、推理和模型契约。
- [BEVFusionDet](docs/BEVFUSION_DET.md)：V2 模型资产、相机槽与标定、输入约束及真实数据烟测。
- [GRAE-3DMOT](docs/GRAE_3DMOT.md)：Tracker 模型、关联、状态管理与使用方法。
- [检测器 + GRAE 完整链路](docs/DETECTION_TRACKING.md)：CenterPointVoxel / BEVFusionDet 的真实传感器序列、公共 API 连续跟踪和 JSONL 输出，明确记录位姿来源。
- [原始 Recording 检测与可视化](docs/BENCHMARK.md)：直接使用 `--nus-root`，不需要单独准备传感器文件。
- [全部工具导航](tools/README.md)：部署、开发诊断、参考验证和数据集专用入口及依赖。
- [TensorRT 离线工具](docs/TENSORRT_TOOLS.md)：在目标 GPU 构建、检查和验证 Engine。
- [Profiling / Benchmark](docs/BENCHMARK.md)：测量完整 `Infer` / `Update`，生成 JSON/CSV 报告。

业务应用通过 `find_package(Perception 0.4.0 EXACT CONFIG REQUIRED COMPONENTS CenterPointVoxel)` 选择真实能力，并链接 `Perception::perception`。其他组件含 CVPredictor、CenterPointGRAETrackerCVPredictor、BEVFusionDetGRAETrackerCVPredictor，详见 [CV 预测](docs/CV_PREDICTOR.md)；其他检测跟踪组件为 BEVFusionDet、GRAE3DMOT、CenterPointGRAETracker、BEVFusionDetGRAETracker；组合组件由对应检测器和 GRAE 同时启用获得。独立示例见 `examples/minimal_centerpoint/`、`examples/minimal_bevfusion_det/` 和 `examples/grae_3dmot/`，组合接口见 [检测与跟踪](docs/DETECTION_TRACKING.md#公共-c-组合接口)。

## 开发与验证

| 文档 | 内容 |
|---|---|
| [开发约束](AGENTS.md) | 后续修改的简洁边界与验证要求 |
| [架构](docs/ARCHITECTURE.md) | 公共层、算法层及内部 CUDA 基础设施边界 |
| [单文件配置](docs/CONFIGURATION.md) | 算法配置模块、部署和一次性迁移 |
| [API](docs/API_SPEC.md) / [数据](docs/DATA_SPEC.md) | 生命周期、错误、坐标和内存约定 |
| [验证状态](docs/VALIDATION.md) | 已验证范围和正式发布前必须完成的检查 |
| [第三方来源](third_party/README.md) | libspconv 和改编代码的来源与许可注意事项 |

仓库内包含少量 Xtreme1 文件用于功能烟测；可视化正常不代表 mAP 或生产精度通过。**正式公开发布前必须确认项目整体许可证、内置 libspconv 二进制以及测试数据的再分发权限。** 仓库内尚未给出能替代这些授权确认的许可声明。
