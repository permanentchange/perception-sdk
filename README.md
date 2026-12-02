# Perception SDK

原生 C++ 环境感知 SDK，目标为 Ubuntu 22.04 x86_64 NVIDIA GPU 与 ARM64 Jetson Orin / JetPack 6.2。

**当前版本：0.2.0 源码集成候选，CenterPoint-Voxel 已在 x86_64 RTX 4090（CUDA 12.8 / TRT 10.3）与 Jetson Orin NX Super（CUDA 12.6 / TRT 10.3）真实运行。** x86 100 帧及 Orin 3 帧原生 PCD 烟测通过；Orin 同资产稳态 Host P50 较旧部署增加约 2.53%（三个样本 P50 均值）。已解释 test1 的 NMS 排序差异，严格重复推理仍有微小 Yaw 超限。此状态可用于源码集成和进一步验证，不是完成独立精度、长期稳定性及生产发布验收的版本。完整证据见 [VALIDATION.md](docs/VALIDATION.md)。

## 第一次使用 CenterPoint-Voxel

直接从 [CenterPoint-Voxel 使用指南](docs/usage/CENTERPOINT_VOXEL.md) 开始：准备模型、运行一帧、接入 C++、解释输出与处理错误。完整可编译程序见 [最小 C++ 示例](examples/minimal_centerpoint/README.md)，只使用已安装的 SDK 公共接口。尚未编译 SDK 时先读 [构建与安装指南](docs/BUILD_AND_RUN.md)。

## 能力与边界

| 算法 | 输入与输出 | 当前实现 |
|---|---|---|
| CenterPoint-Voxel | 一份 Ego 点云 → Detection | x86 / Orin 真实构建及模型烟测通过；已可源码集成，完整生产验收待完成 |
| BEVFusion | 点云 + 图像 → 固定 Detection + OCC | 仅 Mock；正式工厂返回 NotSupported |
| GRAE-3DMOT | Detection + FrameContext → Tracking | 仅 Mock；正式工厂返回 NotSupported |

长期支持 Detection、Tracking、Prediction、Segmentation、Occupancy、Free Space 和在线地图感知。首版优先 CenterPoint-Voxel、BEVFusion 联合感知及 GRAE。上游负责采集、同步、点云拼接、去畸变、运动补偿与定位；SDK 不实现 ROS、Python API、规划或控制。

**统一数据表达，不统一算法决策。** SDK 独立构建、运行和部署，无需任何其他感知 SDK 仓库。不引入通用计算图、插件注册或全局调度器。源码历史与许可见第三方声明。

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

## 真实 CenterPoint 构建与运行

需要生成 DEB 时，在对应平台执行 `bash install_x86_64.sh --package` 或 `bash install_orin.sh --package`（默认输出至 dist/）。安装后使用 `perception-sdk-version --version` 或 C++ `perception::GetVersion()` / `GetBuildInfo()` 查看构建版本。详细打包、依赖、修订号和验证命令见 [DEB 打包与版本查询](docs/PACKAGING.md)。此功能不自动发布或验证 GPU 安装包。

推荐使用根目录的两个安装脚本。先执行只读环境检查，再按需正常安装：

```bash
# x86_64 / RTX 4090
bash install_x86_64.sh --check-only
bash install_x86_64.sh

# aarch64 / Jetson Orin
bash install_orin.sh --check-only
bash install_orin.sh
```

只执行对应平台的一组命令。参数可用环境变量覆盖；安装后默认执行 `source "$HOME/.local/perception-sdk/env.sh"` 使用对应依赖。脚本不自动安装系统包、不运行 CTest 或 GPU 验收。完整参数、手动构建方式和检查边界见 [BUILD_AND_RUN](docs/BUILD_AND_RUN.md)。

依赖：CUDA、TensorRT 8.5+、yaml-cpp、匹配的 Protobuf/protoc，以及包含 `include/`、`parser/`、`lib/` 的配套 libspconv 分发目录。二进制、头文件与解析器必须来自匹配的分发版本；不自动下载依赖或模型。

```sh
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DSPCONV_ROOT="$PWD/third_party/libspconv"
cmake --build build-gpu -j
(cd build-gpu && ctest --output-on-failure)
```

`87` 是 Orin 示例，x86 GPU 必须按实际硬件指定。TensorRT 非系统路径可设置 `TENSORRT_ROOT` 或显式 include/library 路径。用户提供的 libspconv 分发规则：CUDA 11.x 选择 `<arch>_cuda11.4`，CUDA 12.x 选择 `<arch>_cuda12.8`；允许 `SPCONV_LIBRARY` 显式覆盖，不要求单独 CUDA 12.6 文件。

完整双平台构建、Protobuf 隔离、v8.0 模型准备及安装验证见 [BUILD_AND_RUN](docs/BUILD_AND_RUN.md)。

### 一次性导入 v8.0 模型包

已有 `lidar_perception_config` 目录时，在目标设备直接执行（需要 Python 3 / PyYAML 和本机 TensorRT trtexec，仅用于离线转换）：

```bash
python3 tools/convert_centerpoint_model.py \
  "$HOME/lidar_perception_config" "$HOME/perception_models/centerpoint_v8" \
  --assume-ego
```

`--assume-ego` 表示确认模型坐标已经是 Ego；否则传入显式 `--model-to-ego X Y Z YAW`。工具读取原模型参数，复制两个 ONNX，在本机重建 Head Engine，生成独立的 model.yaml、deployment.yaml 和 SHA256SUMS。不复制原 Engine/end2end 文件，不覆盖源目录，不引用源模型或其他 SDK 仓库。生成成功不等于实际推理验收。SDK 构建时从独立 libspconv 分发目录提供头文件/parser/二进制，运行时只需模型包及系统/GPU 依赖，不依赖 Python 或原模型目录。

准备经过核验的模型与配置后：

```sh
./build-gpu/centerpoint_voxel_demo deployment.yaml points.bin \
  x,y,z,intensity,has_intensity --warmup 3 --iterations 1
./build-gpu/centerpoint_voxel_demo deployment.yaml points.bin \
  x,y,z,intensity,has_intensity --device-input
./build-gpu/centerpoint_pcd_batch deployment.yaml pcd_directory \
  --assume-ego --warmup 3 > results.jsonl 2> metrics.log
```

BIN 必须是显式指定字段的连续 Float32 Ego 点云，不能根据文件长度猜字段。样例配置位于 [models/centerpoint_voxel](models/centerpoint_voxel)。`model.v8.example.yaml` 固化实测 v8.0 参数及语义 Tensor 名；`model.example.yaml` 保留旧导出示例，不可混用。**没有附带模型文件，也不是已经核验的训练契约。** 样例速度标为 unavailable；确认其为模型参考系的物理速度后才能启用 `physical_model_xy`。`--verify-inputs` 严格比较可能因已记录的 Yaw 波动失败，诊断失败不会被当作通过。

正式产物为 `libperception.so`，Mock 为 `libperception_mock.so`；CMake 消费目标均为 `Perception::perception`，包版本 EXACT 0.2.0。生产消费者应显式要求 `find_package(Perception 0.2.0 EXACT CONFIG REQUIRED COMPONENTS CenterPointVoxel)`，避免误用 Mock 或 no-backend 包。第三方 GPU 库须独立安装并可被动态链接器找到，安装不复制这些二进制。

没有 GPU 依赖时，可用 `-DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF` 构建正式工厂隔离测试。这是 **no-backend 测试构建**，所有真实工厂返回 NotSupported，不能作为可用感知版本发布。

离线版本回归：`python3 tools/compare_detections.py baseline.jsonl results.jsonl --expected-frames 100 > comparison.json`。仅比较已保存的检测文件，无需其他 SDK。按同类旋转 BEV IoU 和中心距离一对一关联，输出未匹配目标及几何/分数差异；这不是精度验收或速度语义对照。

## 文档

| 文档 | 权威范围 |
|---|---|
| [CenterPoint 使用指南](docs/usage/CENTERPOINT_VOXEL.md) | 首次运行、C++ 接入、输入输出与常见错误 |
| [最小 C++ 示例](examples/minimal_centerpoint/README.md) | 独立 CMake 工程与完整调用代码 |
| [REQUIREMENTS](docs/REQUIREMENTS.md) | 需求与职责 |
| [ARCHITECTURE](docs/ARCHITECTURE.md) | 架构与工程边界 |
| [DATA_SPEC](docs/DATA_SPEC.md) | 数据语义 |
| [API_SPEC](docs/API_SPEC.md) | 接口、资源和错误行为 |
| [ROADMAP](docs/ROADMAP.md) | 阶段及未完成条件 |
| [CENTERPOINT_VOXEL](docs/algorithms/CENTERPOINT_VOXEL.md) | 模型、配置、迁移差异及硬件检查 |
| [BUILD_AND_RUN](docs/BUILD_AND_RUN.md) | 实机环境、模型准备、安装消费与回归命令 |
| [VALIDATION](docs/VALIDATION.md) | 本次实际执行和未执行的验证 |

## 来源与许可证

新项目整体许可证尚未确定。改编源码保留来源与许可，详见 [third_party/README.md](third_party/README.md) 和 `third_party/licenses/`。模型、稀疏卷积二进制及其他依赖的许可独立确认。公开仓库不等于所有材料均可任意再分发。
