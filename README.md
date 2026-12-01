# Perception SDK

面向智能车辆、移动机器人等场景的原生 C++ 环境感知算法库。通过任务级数据契约与多任务联合推理 API 提供感知能力，内部复用模型推理、CPU/CUDA 计算及基础数据组件。

**项目状态：接口基线修正阶段（M3.1，v0.1.1）。** 已完成公共数据/API 契约修正、CPU Mock 及扩展契约测试，本地构建、安装及独立消费者验证通过。真实模型契约仍需参考数据验证，接口尚未正式冻结；真实算法、正式 SDK 和目标平台验证尚未完成。

## 第一版目标

| 能力 | 计划 | 状态 |
| --- | --- | --- |
| 多传感器 3D 目标检测 | BEVFusion Detection Head | P0，计划实现 |
| 三维语义占用估计（OCC） | 同一个 BEVFusion 模型的 OCC Head，类似 FlashOCC 的输出形式 | P0，计划实现 |
| 在线 3D 多目标跟踪 | GRAE-3DMOT | P0，计划实现 |

BEVFusion 每次联合推理固定输出 Detection + OCC，共享特征计算；GRAE-3DMOT 独立调用，可接收满足其公共数据契约及算法输入要求的第三方检测结果，不依赖 OCC。三个结果可独立消费。上游提交一份已完成拼接、去畸变和运动补偿的 Ego 点云及多路图像。

长期规划还包括 Prediction、Segmentation、Free Space、Online Mapping 等任务。独立未来轨迹预测不属于当前 P0 范围。

## 目标环境

- Ubuntu 22.04：x86_64 + NVIDIA GPU、ARM64 Jetson Orin（JetPack 6.2）。
- C/C++/CUDA，工程基线采用 C++17 和 CMake；优先 TensorRT 推理。
- 对外仅提供 C++ API，计划交付单个 SDK 共享库 `libperception.so`，模型单独交付。
- 不依赖 ROS2 或 Python 运行环境；传感器采集、同步、定位和自车运动补偿由外部系统负责。

具体 CUDA/TensorRT、稀疏卷积依赖兼容性和模型部署性能需在目标硬件上验证。

## 开发原则

API First：先确定公共数据语义、调用接口和行为契约，提供可编译头文件与 Mock SDK，再推动上下游、算法及测试团队并行开发。全新设计，不迁移现有仓库。保持内部模块化，避免没有实际需求的框架。统一数据表达，不统一算法决策。

## 设计文档

| 文档 | 职责 |
| --- | --- |
| [需求与功能边界](docs/REQUIREMENTS.md) | 产品目标、首版范围、职责和非目标 |
| [总体架构](docs/ARCHITECTURE.md) | 已确认的架构约束与工程原则 |
| [开发路线](docs/ROADMAP.md) | 接口优先的交付顺序与验收门槛 |
| [公共数据标准](docs/DATA_SPEC.md)（评审初稿） | 时间、坐标、内存、传感器及三个感知结果的契约 |
| [公共 API 规范](docs/API_SPEC.md)（评审初稿） | C++ 调用、配置、所有权、错误、状态与线程行为 |

公共头文件位于 [include/perception/](include/perception)。

## Mock SDK 快速开始（仅供测试）

**禁止在车辆、机器人或生产环境中将 Mock 输出用于感知、规划或控制。** Mock 不读取传感器数据推断环境，只产生确定性的人工测试结果。使用 CMake 3.16+ 与 C++17 编译器即可，无需 CUDA、TensorRT、真实模型或 YAML 解析库。

```sh
cmake -S . -B build -DPERCEPTION_BUILD_MOCK=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
(cd build && ctest --output-on-failure)
./build/mock_demo
```

示例运行三个模拟帧，前两帧产生一个检测目标和相同模拟 track ID，第三帧为空检测；每帧 OCC 为 2×3×4 的固定 24 字节非对称测试栅格，XYZ 分辨率分别为 0.5、1、0.25 m。这不是 BEVFusion 或 GRAE-3DMOT 的真实输出。

安装到独立测试目录，并验证外部项目链接：

```sh
cmake --install build --prefix "$PWD/install-mock"
cmake -S examples/consumer -B build-consumer \
    -DCMAKE_PREFIX_PATH="$PWD/install-mock" -DPERCEPTION_ACCEPT_MOCK=ON
cmake --build build-consumer
./build-consumer/mock_consumer
```

CMake 导出目标为 `Perception::perception`，包版本为 0.1.1（示例使用 EXACT 匹配），实际库名为 `libperception_mock.so`，不冒充正式 `libperception.so`。构建和安装后的包消费均要求显式接受 Mock，工厂仅接受 `mock://bevfusion` / `mock://grae_3dmot` 测试标识。

- [mock_demo.cpp](examples/mock_demo.cpp)：完整调用流程。
- [mock_fixture.hpp](examples/mock_fixture.hpp)：模拟强类型配置、类别绑定及传感器数据。
- [mock_contract.cpp](tests/mock_contract.cpp)：正常/错误输入、点云字段、非对称 OCC 索引与物理坐标、类别映射、结果生命期、错误后继续跟踪和 Reset 测试。
- Mock 仅支持 Host/HostPinned 输入、RGB8/BGR8 图像及 Host OCC 输出；不实现 GPU、NV12、真实 YAML 配置加载或实际模型计算。完整限制见 [API_SPEC](docs/API_SPEC.md#9-当前-mock-实现与验证)。

可恢复的 Tracking Update 错误保留上次成功状态和输出；只有 InvalidState 才要求 Reset 或重建，真正的定位/时钟不连续仍由调用者主动 Reset。详细行为及真实模型接入门槛见 [API_SPEC](docs/API_SPEC.md)。

## 技术参考

- [BEVFusion](https://github.com/mit-han-lab/bevfusion)
- [NVIDIA CUDA-BEVFusion](https://github.com/NVIDIA-AI-IOT/Lidar_AI_Solution/tree/master/CUDA-BEVFusion)
- [GRAE-3DMOT](https://github.com/permanentchange/GRAE-3DMOT)
- [lidar-inference-tool](https://github.com/permanentchange/lidar-inference-tool)

上述仓库仅用于技术研究与验证，不代表直接迁移、依赖或授权使用其代码和模型。

## 许可证

项目许可证尚未确定。公开仓库不等同于已授予开源许可；第三方代码、模型权重及测试数据的许可需分别确认。
