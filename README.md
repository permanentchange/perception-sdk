# Perception SDK

C++17 原生感知推理库，支持 Ubuntu 22.04 / NVIDIA GPU（x86_64、Jetson Orin）。当前源码版本为 **0.3.0**，公开库为 `libperception.so`。GPU 模型和 TensorRT Engine 均由使用者提供，不随 SDK 打包。

| 后端 | 输入 | 输出 | 状态 |
|---|---|---|---|
| CenterPointVoxel | 点云 | Detection | CUDA / TensorRT / libspconv |
| BEVFusionDet | 点云 + 5 路 RGB 图像 | Detection | CUDA / TensorRT 10.3+ / libspconv |
| BEVFusion | 联合传感器 | Detection + Occupancy | 预留接口，返回 NotSupported |
| GRAE-3DMOT | Detection + FrameContext | Tracking | 正式 ITracker；TensorRT 10.3+，默认关闭，已验证 x86_64 / SM89 |

BEVFusionDet 为 **Detection-only**，不伪造 OCC 或速度；三个真实后端可分别构建或一起构建。对外 API 不依赖 CUDA、TensorRT 头文件；同步 `Infer` / `Update`、同实例串行调用，成功结果拥有自己的存储。

## 安装与构建

在目标平台配置匹配的 CUDA、TensorRT、Protobuf 和 yaml-cpp 后：

~~~bash
# x86_64
bash install_x86_64.sh --check-only
bash install_x86_64.sh

# Jetson Orin（在 Orin 上执行）
bash install_orin.sh --check-only
bash install_orin.sh
~~~

安装脚本默认启用两个检测器后端。GRAE 默认关闭，按 [GRAE 文档](docs/GRAE_3DMOT.md) 使用 CMake 单独启用。检测器可按需选择其中一种：

~~~bash
PERCEPTION_ENABLE_BEVFUSION_DET=OFF bash install_orin.sh
PERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF bash install_orin.sh
~~~

两项不能同时关闭。普通安装默认位于 `~/.local/perception-sdk`，安装后可执行：

~~~bash
source "$HOME/.local/perception-sdk/env.sh"
perception-sdk-version --version
~~~

完整依赖、手工 CMake、CTest 和独立消费者使用方法见 [构建与安装](docs/BUILD_AND_RUN.md)。发行 DEB 见 [打包](docs/PACKAGING.md)。

## 模型与推理

- [CenterPointVoxel](docs/CENTERPOINT_VOXEL.md)：模型包、PCD/BIN 示例、推理和模型契约。
- [BEVFusionDet](docs/BEVFUSION_DET.md)：五路相机标定、输入约束、Engine 准备、Xtreme1 真实数据烟测。
- [GRAE-3DMOT](docs/GRAE_3DMOT.md)：正式 Tracker、几何/推理/关联/轨迹管理、公共接口示例及连续帧诊断。GRAE 构建与资产命令见该文档，暂未验证 Orin。
- [检测器 + GRAE 完整链路](docs/DETECTION_TRACKING.md)：CenterPointVoxel / BEVFusionDet 的真实传感器序列、公共 API 连续跟踪和 JSONL 输出，明确记录位姿来源。
- [全部工具导航](tools/README.md)：部署、开发诊断、参考验证和数据集专用入口及依赖。
- [TensorRT 离线工具](docs/TENSORRT_TOOLS.md)：在目标 GPU 构建、检查和验证 Engine。
- [Profiling / Benchmark](docs/BENCHMARK.md)：测量完整 `Infer`，生成 JSON/CSV 报告。

业务应用通过 `find_package(Perception 0.3.0 EXACT CONFIG REQUIRED COMPONENTS CenterPointVoxel)` 、`COMPONENTS BEVFusionDet` 或 `COMPONENTS GRAE3DMOT` 选择真实后端，并链接 `Perception::perception`。示例见 `examples/minimal_centerpoint/` 、`examples/bevfusion_det/` 和 `examples/grae_3dmot/`。

## 开发与验证

| 文档 | 内容 |
|---|---|
| [开发约束](AGENTS.md) | 后续修改的简洁边界与验证要求 |
| [架构](docs/ARCHITECTURE.md) | 公共层、算法层及内部 CUDA 基础设施边界 |
| [API](docs/API_SPEC.md) / [数据](docs/DATA_SPEC.md) | 生命周期、错误、坐标和内存约定 |
| [验证状态](docs/VALIDATION.md) | 已验证范围和正式发布前必须完成的检查 |
| [第三方来源](third_party/README.md) | libspconv 和改编代码的来源与许可注意事项 |

仓库内包含少量 Xtreme1 文件用于功能烟测；可视化正常不代表 mAP 或生产精度通过。**正式公开发布前必须确认项目整体许可证、内置 libspconv 二进制以及测试数据的再分发权限。** 仓库内尚未给出能替代这些授权确认的许可声明。
