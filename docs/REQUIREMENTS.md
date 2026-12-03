# 需求与功能边界

## 范围

原生 C++17 感知 SDK，目标平台为 Ubuntu 22.04 x86_64 NVIDIA GPU 和 Jetson Orin / JetPack 6.2。

| 任务 | 算法或方向 |
|---|---|
| Detection | CenterPoint-Voxel、BEVFusionDet（Detection-only）、未来的 BEVFusion 联合模型 |
| Occupancy | BEVFusion 的联合 OCC Head |
| Tracking | GRAE-3DMOT |
| Prediction、Segmentation、Free Space、Online Mapping | 后续扩展 |

实际实现状态见 [README](../README.md) 和 [路线图](ROADMAP.md)。现有 BEVFusionDet 只提供 Detection；未来的 IBEVFusion 联合感知接口才要求每次同时返回 Detection 与 OCC。外部选择检测来源。检测类别与跟踪模型特征必须兼容，不能仅凭接口类型连接。

## 职责

| 模块 | 负责 |
|---|---|
| 上游 | 驱动、同步、标定、点云拼接/去畸变/运动补偿、位姿；提供参考时刻 Ego 点云和真实图像曝光时间 |
| SDK | 输入验证、模型预处理、推理、后处理、结果表达、实例资源管理 |
| 下游 | 结果消费、业务降级、规划与控制 |

SDK 不提供 ROS、Python 运行时、全局调度器、通用计算图、自动检测源切换或重复检测融合。NMS、跟踪关联与生命周期等决策属于具体算法。

## 工程要求

- C++17 公共接口，内部可用 C/CUDA。同步调用，同实例串行，输入借用、结果持有。
- 明确拒绝不支持的格式、设备和配置；区分失败与合法空结果。正式库不得回退 Mock。
- 各算法保持私有计算规则，共用资源管理仅放在内部 common 层；不跨算法包含私有头文件。模型、外部 GPU 栈与 SDK 分别交付；DEB 包含匹配的 libspconv。模型转换只在离线阶段执行。源码及 DEB 构建不依赖其他感知 SDK。
- 独立验证真实模型、训练/导出契约、标注或参考输出、目标硬件及运行质量。不以单测或烟测代替生产精度、性能和稳定性验收。

数据和错误行为见 [数据标准](DATA_SPEC.md)、[API 规范](API_SPEC.md)；验收缺口见 [验证记录](VALIDATION.md)。
