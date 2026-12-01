# Perception SDK

面向智能车辆、移动机器人等场景的原生 C++ 环境感知算法库。通过独立的任务级 API 提供感知能力，内部复用模型推理、CPU/CUDA 计算及基础数据组件，同时支持未来的多任务联合感知模型。

**项目状态：架构设计阶段。** 当前仓库首先建立文档基线；算法、公共头文件、可编译 SDK 和性能数据尚未交付。

## 第一版目标

| 能力 | 计划 | 状态 |
| --- | --- | --- |
| 多传感器 3D 目标检测 | BEVFusion（LiDAR + 多路 Camera） | 计划实现 |
| 在线 3D 多目标跟踪 | GRAE-3DMOT | 计划实现 |
| 独立未来轨迹预测 | 长期目标，是否纳入第一版待确认 | 待定 |

检测与跟踪可以独立调用，也可以由外部应用组合；跟踪器可接收满足公共数据契约的第三方检测结果。GRAE-3DMOT 的跟踪运动估计不等同于独立的未来轨迹预测。

长期规划还包括 Prediction、Segmentation、Occupancy、Free Space、Online Mapping，以及多任务联合感知接口。

## 目标环境

- Ubuntu 22.04：x86_64 + NVIDIA GPU、ARM64 Jetson Orin（JetPack 6.2）。
- C/C++/CUDA，工程基线采用 C++17 和 CMake；优先 TensorRT 推理。
- 对外仅提供 C++ API，计划交付单个 SDK 共享库 `libperception.so`，模型单独交付。
- 不依赖 ROS2 或 Python 运行环境；传感器采集、同步、定位和自车运动补偿由外部系统负责。

具体 CUDA/TensorRT、稀疏卷积依赖兼容性和模型部署性能需在目标硬件上验证。

## 开发原则

API First：先确定公共数据语义、调用接口和行为契约，提供可编译头文件与 Mock SDK，再推动上下游、算法及测试团队并行开发。全新设计，不迁移现有仓库。保持内部模块化，避免没有实际需求的框架。

## 设计文档

| 文档 | 职责 |
| --- | --- |
| [需求与功能边界](docs/REQUIREMENTS.md) | 产品目标、首版范围、职责和非目标 |
| [总体架构](docs/ARCHITECTURE.md) | 已确认的架构约束与工程原则 |
| [开发路线](docs/ROADMAP.md) | 接口优先的交付顺序与验收门槛 |
| `docs/DATA_SPEC.md`（待编写） | 公共数据语义及结构 |
| `docs/API_SPEC.md`（待编写） | 公共 C++ API 及行为契约 |

## 技术参考

- [BEVFusion](https://github.com/mit-han-lab/bevfusion)
- [NVIDIA CUDA-BEVFusion](https://github.com/NVIDIA-AI-IOT/Lidar_AI_Solution/tree/master/CUDA-BEVFusion)
- [GRAE-3DMOT](https://github.com/permanentchange/GRAE-3DMOT)
- [lidar-inference-tool](https://github.com/permanentchange/lidar-inference-tool)

上述仓库仅用于技术研究与验证，不代表直接迁移、依赖或授权使用其代码和模型。

## 许可证

项目许可证尚未确定。公开仓库不等同于已授予开源许可；第三方代码、模型权重及测试数据的许可需分别确认。
