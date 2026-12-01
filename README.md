# Perception SDK

面向智能车辆、移动机器人等场景的原生 C++ 环境感知算法库。通过任务级数据契约与多任务联合推理 API 提供感知能力，内部复用模型推理、CPU/CUDA 计算及基础数据组件。

**项目状态：接口设计阶段。** 已建立总体设计、公共数据/API 规范初稿及 C++17 公共头文件，并完成本地头文件语法检查，待上下游及算法开发者评审；可链接 SDK、真实算法及性能数据尚未交付。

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

公共头文件位于 [include/perception/](include/perception)，编译检查示例见 [tests/api_headers_compile.cpp](tests/api_headers_compile.cpp)。当前无可链接库，下一阶段实现 Mock SDK。

## 技术参考

- [BEVFusion](https://github.com/mit-han-lab/bevfusion)
- [NVIDIA CUDA-BEVFusion](https://github.com/NVIDIA-AI-IOT/Lidar_AI_Solution/tree/master/CUDA-BEVFusion)
- [GRAE-3DMOT](https://github.com/permanentchange/GRAE-3DMOT)
- [lidar-inference-tool](https://github.com/permanentchange/lidar-inference-tool)

上述仓库仅用于技术研究与验证，不代表直接迁移、依赖或授权使用其代码和模型。

## 许可证

项目许可证尚未确定。公开仓库不等同于已授予开源许可；第三方代码、模型权重及测试数据的许可需分别确认。
