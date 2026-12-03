# 总体架构

**统一数据表达，不统一算法决策。** 每个算法通过独立 C++ 接口提供，不创建万能输入、输出或共同算法基类。

~~~text
外部应用
    │ 公共 C++ API / 数据类型（include/perception/）
    ├── ILidarDetector  → CenterPointVoxel → Detection
    ├── IBEVFusionDet   → BEVFusionDet     → Detection
    ├── IBEVFusion      → BEVFusion        → Detection + Occupancy（未实现真实后端）
    └── ITracker        → GRAE-3DMOT       → Tracking（未实现真实后端）
                │
       算法私有运行时与 CUDA 算子
                │
        src/common/cuda.hpp
       （私有 CUDA 错误 / 设备 / 内存 RAII）
~~~

CenterPointVoxel 和 BEVFusionDet 均已实现真实后端；正式 BEVFusion（包含 OCC）及 GRAE-3DMOT 工厂仍返回 `NotSupported`。BEVFusionDet 不伪造 OCC，也不替代独立的 `IBEVFusion`。Mock 仅用于接口测试。

## 分层和算法独立性

- **公共层**：`include/perception/` 仅暴露 C++17 接口、同步调用、输入 View、结果及错误码；不暴露 CUDA/TensorRT/yaml-cpp。
- **算法层**：`src/algorithms/centerpoint_voxel/` 和 `src/algorithms/bevfusion_det/` 各自定义模型契约、图外算子、Engine 接线、解码与错误处理。算法不得包含另一个算法的私有头文件。
- **私有共用基础层**：`src/common/cuda.hpp` 只实现通用 CUDA 资源与错误封装，不包含点云采样、图像变换或模型调度规则。CenterPoint 保留内部兼容别名。
- **工具层**：`tools/` 和 `examples/` 负责离线转换、数据准备、诊断、可视化与性能统计，不成为核心推理运行时依赖。

BEVFusionDet 内部 `engine.cpp` 负责固定 TensorRT Tensor I/O 契约，`runtime.cpp` 负责实例生命周期和 Infer 编排，`branch_schedule.hpp` 负责该实例双 Stream 和 Event 依赖。独立模块探针由 `module_probe.cpp` 编译到诊断程序，而不是正式共享库。**不将这些私有实现提升为通用推理图框架。**

## 实例和数据

每个算法对象持有模型、CUDA Stream、ExecutionContext 和工作区，以 RAII 管理。BEVFusionDet 当前每实例拥有主/相机两个非阻塞 Stream 和一个融合 Event，先提交相机分支再提交 LiDAR 分支，融合前汇合；这不是全局调度器，也没有跨帧并发。调用者串行访问同一实例；跨实例并发仍需独立验证。无全局会话管理器或 `cudaDeviceReset`。

输入为只读借用 View，由生产者在调用前同步。成功或可恢复返回后不再借用输入；输出拥有存储，失败不覆盖上次结果。设备级致命错误由宿主决定恢复，不能保证 GPU 正常清理。完整约定见 [API](API_SPEC.md) 与 [数据](DATA_SPEC.md)。

## 模型与配置

部署 YAML 加载为强类型配置，模型 manifest 明确字段、张量、类别、预处理和后处理。未知字段和不支持格式明确拒绝；模型固有属性与部署参数分离。离线工具生成模型包，运行时不加载训练库或其他感知 SDK。

CenterPoint 链路为字段整理 → CUDA Voxelization → libspconv SparseEncoder → TensorRT Head → GPU 解码 → CPU NMS，见 [模型契约](algorithms/CENTERPOINT_VOXEL.md)。

BEVFusionDet 为五路图像与点云的 Detection-only 固定图：GPU 图像 Bicubic/Normalize；GPU 点云过滤、Voxelization/VFE 和 Sparse Depth；Camera 与 LiDAR Encoder；BEV Pooling / BEV Features；CPU Query Selection；Query Decoder 与检测解码。当前仅固定模型图，不支持任意 BEVFusion 网络或 OCC。见 [BEVFusionDet](BEVFUSION_DET.md)。

## 构建与交付

正式共享库为 `libperception.so`，公共符号显式导出，其余隐藏；CMake 消费目标为 `Perception::perception`。真实、Mock 和 no-backend 隔离。两种真实后端可分别或一起启用；DEB 可打包任一真实后端，统一复用私有 libspconv 导入目标及 ELF 检查。Protobuf/parser 在构建目录生成。DEB 含目标架构的 libspconv 和相对 RUNPATH，不包含驱动、TensorRT、CUDA 系统环境或模型资产。

SDK 版本、构建来源与依赖信息可由 CLI 或 C++ 版本接口查询。参见 [构建](BUILD_AND_RUN.md)、[打包](PACKAGING.md)。

## 验证层次

CPU 接口契约、GPU 合成算子、真实网络模块对照、真实模型烟测、独立安装消费、训练参考/标注精度、性能及长期运行分别验收，不能互相替代。Orin 上已有 BEVFusionDet 两帧功能与性能测试；严格数值一致性、生产精度、长期稳定性、独立 BEVFusionDet-only DEB 仍需另行验证。见 [验证记录](VALIDATION.md)。
