# Perception SDK

原生 C++17 感知 SDK，面向 Ubuntu 22.04、x86_64 NVIDIA GPU 与 Jetson Orin（ARM64 / JetPack 6.2）。

当前版本：**0.2.0**。CenterPoint-Voxel 和 BEVFusionDet 已实现真实推理；前者已在 x86_64 / Orin 实测，后者已在 x86_64 SM89 和 Orin SM87 完成真实两帧推理及性能测量。源码安装、DEB 打包及验证范围见下方文档。生产精度与长期稳定性仍待验收，见 [验证记录](docs/VALIDATION.md)。

| 算法 | 输入 → 输出 | 状态 |
|---|---|---|
| CenterPoint-Voxel | Ego 点云 → Detection | 真实后端 |
| BEVFusionDet | 点云 + 五路图像 → Detection | 真实后端（Orin 两帧烟测通过；生产精度待验收） |
| BEVFusion | 点云 + 图像 → Detection + Occupancy | 仅 Mock |
| GRAE-3DMOT | Detection + FrameContext → Tracking | 仅 Mock |

未实现的正式工厂返回 `NotSupported`，不会回退到 Mock。

## 安装

已准备匹配的 CUDA、TensorRT 和系统依赖后，在仓库根目录执行对应平台的命令：

~~~bash
# x86_64 / RTX 4090
bash install_x86_64.sh --check-only
bash install_x86_64.sh

# Jetson Orin
bash install_orin.sh --check-only
bash install_orin.sh
~~~

x86_64 和 Orin 安装脚本均默认启用两个真实检测后端。仅需 CenterPoint 时设置 `PERCEPTION_ENABLE_BEVFUSION_DET=OFF`；仅需 BEVFusionDet 时设置 `PERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF`。Profiling 随库安装，运行时默认关闭。

普通安装默认位于 `~/.local/perception-sdk`，执行 `source ~/.local/perception-sdk/env.sh` 配置运行环境。libspconv 已纳入仓库，默认不需另外复制。完整环境及参数见 [构建与安装](docs/BUILD_AND_RUN.md)。

如需 DEB，改用：

~~~bash
# 仅执行对应平台的一条
bash install_x86_64.sh --package
bash install_orin.sh --package
~~~

输出至 `dist/`，各设备生成自身架构的安装包。DEB 安装及版本查询：

~~~bash
sudo apt install "./dist/perception-sdk_0.2.0-1_$(dpkg --print-architecture).deb"
/usr/bin/perception-sdk-version --version
~~~

DEB 支持选择任一真实后端或两者，包含 SDK 和匹配的 libspconv，不包含 CUDA、TensorRT、驱动或模型。详见 [DEB 打包、安装与版本](docs/PACKAGING.md)。普通安装后 source 对应 env.sh，再执行 `perception-sdk-version --version`。

## 使用 CenterPoint-Voxel

1. 按 [模型准备](docs/BUILD_AND_RUN.md#3-模型包) 生成独立模型包。
2. 按 [使用指南](docs/usage/CENTERPOINT_VOXEL.md) 运行 PCD/BIN 或接入实时点云。
3. 参考 [最小 C++ 示例](examples/minimal_centerpoint/README.md) 构建独立应用。

业务工程使用已安装的公共 C++ API：

~~~cmake
find_package(Perception 0.2.0 EXACT CONFIG REQUIRED COMPONENTS CenterPointVoxel)
target_link_libraries(your_app PRIVATE Perception::perception)
~~~

公共版本接口位于 `<perception/version.hpp>`，可查询进程实际加载的 SDK：`perception::GetVersion()` / `perception::GetBuildInfo()`。

运行时不依赖 Python、ROS 或其他感知 SDK。输入坐标、字段、时间戳必须符合 [数据标准](docs/DATA_SPEC.md)。

## 文档

| 文档 | 内容 |
|---|---|
| [构建与安装](docs/BUILD_AND_RUN.md) | 平台依赖、安装、模型准备、测试 |
| [DEB 打包与版本](docs/PACKAGING.md) | 打包、安装、版本查询、发布检查 |
| [CenterPoint 使用指南](docs/usage/CENTERPOINT_VOXEL.md) | C++ 接入、点云与结果 |
| [BEVFusionDet](docs/BEVFUSION_DET.md) | 五路图像与点云输入、运行环境、C++ 接入 |
| [Profiling / Benchmark](docs/BENCHMARK.md) | 阶段计时、性能工具、JSON/CSV 报告 |
| [Benchmark 验证](docs/BENCHMARK_VALIDATION.md) | 真实数据、性能开销、一致性与安装验证 |
| [最小 C++ 示例](examples/minimal_centerpoint/README.md) | 独立 CMake 工程 |
| [需求](docs/REQUIREMENTS.md) / [架构](docs/ARCHITECTURE.md) | 职责、范围、工程设计 |
| [数据标准](docs/DATA_SPEC.md) / [API 规范](docs/API_SPEC.md) | 公共数据和接口契约 |
| [CenterPoint 模型契约](docs/algorithms/CENTERPOINT_VOXEL.md) | manifest、模型张量、预处理、后处理及诊断 |
| [验证记录](docs/VALIDATION.md) / [路线图](docs/ROADMAP.md) | 实测结果、限制和待验收事项 |

CPU Mock/no-backend 测试方法见构建指南；它们不能用于真实感知。

## 来源与许可

改编源码及 libspconv 来源见 [第三方说明](third_party/README.md)。项目整体许可证尚未确定；模型与第三方二进制再分发授权需独立确认。
