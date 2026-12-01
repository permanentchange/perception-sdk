# Perception SDK

原生 C++ 环境感知 SDK，目标为 Ubuntu 22.04 x86_64 NVIDIA GPU 与 ARM64 Jetson Orin / JetPack 6.2。

**当前版本：0.2.0 源码候选，不是经过 GPU 验收的生产发布。** 已增加 CenterPoint-Voxel 公共接口、真实 CUDA/libspconv/TensorRT 实现源码、CPU 契约测试、Mock、硬件验证工具。用户x86_64 RTX 4090环境（CUDA 12.8 / TRT 10.3）已通过真实后端构建、GPU合成测试及v8.0真实模型烟测（非空输出）；独立精度、批量性能与双平台验收仍待完成。验证事实见 [VALIDATION.md](docs/VALIDATION.md)。

## 能力与边界

| 算法 | 输入与输出 | 当前实现 |
|---|---|---|
| CenterPoint-Voxel | 一份 Ego 点云 → Detection | x86 GPU构建、合成测试及真实模型烟测通过，待完整验收 |
| BEVFusion | 点云 + 图像 → 固定 Detection + OCC | 仅 Mock；正式工厂返回 NotSupported |
| GRAE-3DMOT | Detection + FrameContext → Tracking | 仅 Mock；正式工厂返回 NotSupported |

长期支持 Detection、Tracking、Prediction、Segmentation、Occupancy、Free Space 和在线地图感知。首版优先 CenterPoint-Voxel、BEVFusion 联合感知及 GRAE。上游负责采集、同步、点云拼接、去畸变、运动补偿与定位；SDK 不实现 ROS、Python API、规划或控制。

**统一数据表达，不统一算法决策。** 架构保持独立设计；CenterPoint 选择性改编 `lidar-inference-tool` 的计算实现，不链接旧 `libinference.so`。不引入通用计算图、插件注册或全局调度器。

## CPU Mock：上下游并行开发

Mock 只产生人工数据，禁止用于实际感知、规划或控制。不需要 CUDA 或 TensorRT。

```sh
cmake -S . -B build-mock -DPERCEPTION_BUILD_MOCK=ON \
  -DPERCEPTION_STRICT_WARNINGS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-mock -j
(cd build-mock && ctest --output-on-failure)
./build-mock/mock_demo
cmake --install build-mock --prefix "$PWD/install-mock"
cmake -S examples/consumer -B build-consumer \
  -DCMAKE_PREFIX_PATH="$PWD/install-mock" -DPERCEPTION_ACCEPT_MOCK=ON
cmake --build build-consumer -j
./build-consumer/consumer
```

最低 CMake 3.22、C++17。安装 yaml-cpp 开发包后可额外执行 YAML 配置测试；依赖缺失时 CMake 明确报告该测试未构建。Mock 与正式后端必须使用独立构建/安装目录，不能混合启用或静默回退。

## 真实 CenterPoint 构建候选

依赖：CUDA、TensorRT 8.5+、yaml-cpp、匹配的 Protobuf/protoc，以及包含 `include/`、`parser/`、`lib/` 的配套 libspconv 分发目录。二进制、头文件与解析器必须来自匹配的分发版本；不自动下载依赖或模型。

```sh
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DSPCONV_ROOT=/absolute/path/to/libspconv
cmake --build build-gpu -j
(cd build-gpu && ctest --output-on-failure)
```

`87` 是 Orin 示例，x86 GPU 必须按实际硬件指定。TensorRT 非系统路径可设置 `TENSORRT_ROOT` 或显式 include/library 路径。用户提供的 libspconv 分发规则：CUDA 11.x 选择 `<arch>_cuda11.4`，CUDA 12.x 选择 `<arch>_cuda12.8`；允许 `SPCONV_LIBRARY` 显式覆盖，不要求单独 CUDA 12.6 文件。

准备经过核验的模型与配置后：

```sh
./build-gpu/centerpoint_voxel_demo deployment.yaml points.bin \
  x,y,z,intensity,has_intensity --verify-inputs
./build-gpu/centerpoint_voxel_demo deployment.yaml points.bin \
  x,y,z,intensity,has_intensity --device-input
```

BIN 必须是显式指定字段的连续 Float32 Ego 点云，不能根据文件长度猜字段。样例配置位于 [models/centerpoint_voxel](models/centerpoint_voxel)，**没有附带模型文件，也不是已验证的训练契约**。样例速度标为 unavailable；确认其为模型参考系的物理速度后才能启用 `physical_model_xy`。

正式产物为 `libperception.so`，Mock 为 `libperception_mock.so`；CMake 消费目标均为 `Perception::perception`，包版本 EXACT 0.2.0。第三方 GPU 库须独立安装并可被动态链接器找到，安装不复制这些二进制。

没有 GPU 依赖时，可用 `-DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF` 构建正式工厂隔离测试。这是 **no-backend 测试构建**，所有真实工厂返回 NotSupported，不能作为可用感知版本发布。

## 文档

| 文档 | 权威范围 |
|---|---|
| [REQUIREMENTS](docs/REQUIREMENTS.md) | 需求与职责 |
| [ARCHITECTURE](docs/ARCHITECTURE.md) | 架构与工程边界 |
| [DATA_SPEC](docs/DATA_SPEC.md) | 数据语义 |
| [API_SPEC](docs/API_SPEC.md) | 接口、资源和错误行为 |
| [ROADMAP](docs/ROADMAP.md) | 阶段及未完成条件 |
| [CENTERPOINT_VOXEL](docs/algorithms/CENTERPOINT_VOXEL.md) | 模型、配置、迁移差异及硬件检查 |
| [VALIDATION](docs/VALIDATION.md) | 本次实际执行和未执行的验证 |

## 来源与许可证

新项目整体许可证尚未确定。改编源码保留来源与许可，详见 [third_party/README.md](third_party/README.md) 和 `third_party/licenses/`。模型、稀疏卷积二进制及其他依赖的许可独立确认。公开仓库不等于所有材料均可任意再分发。
