# 架构与分层

**统一数据表达，不统一算法决策。** SDK 不提供全局 GPU 调度器、通用计算图或检测源自动切换。

~~~text
应用程序
    └── include/perception/           公共 C++17 API / View / 结果 / Status
        ├── CenterPointVoxel          点云 → Detection
        ├── BEVFusionDet              点云 + 图像 → Detection
        ├── BEVFusion                Detection + Occupancy（预留）
        └── GRAE-3DMOT               Detection + Context → Tracking（ITracker）
            └── src/algorithms/       各算法私有运行时、模型契约和算子
                  └── src/common/     私有、无模型语义的 CUDA RAII / 错误工具
~~~

## 模块边界

- `include/perception/` 公开工厂、纯 C++ 数据类型和同步接口。CUDA/TensorRT 不进入公共头文件或 ABI。
- `src/algorithms/centerpoint_voxel/` 与 `src/algorithms/bevfusion_det/` 相互独立，不包含对方的私有头文件。体素采样、图像预处理、模型连接及后处理属于具体算法。
- `src/algorithms/grae_3dmot/` 独立实现模型配置、CPU Geometry/Features/Assignment/Association/Track Manager、TensorRT Engine 契约和私有连续帧编排，复用公共 CUDA RAII，不依赖任何检测器。几何、关联和状态模块不依赖 CUDA、TensorRT、YAML 或第三方数学库，可单独运行 CPU 测试；Engine/Runtime 不包含跟踪业务逻辑。`pipeline.cpp` 持有创建时唯一的只读类别映射，一次转换 DetectionResult 为 GeometryFrame，直接交给 CPU 事务和 Features，不重建 DetectionResult。它串行组织 CPU 事务与真实 Runtime。`tracker.cpp` 实现公共 `ITracker`，缓存业务类别表、调用 Pipeline 并用原 `GeometryToEgo` 转换输出。TrackManager 在提交前调用私有候选结果校验回调；公共 Header、Ego Box 和速度转换全部成功后，才以无异常移动提交轨迹、时间、ID 和公共结果。倾斜 upright 转换失败不消耗状态或时间步。Runtime 与 Pipeline 不暴露 SDK 公共类型之外的新 API。
- `src/common/cuda.hpp` 仅提供设备作用域、设备/页锁定内存和 CUDA 错误封装，不提供算法框架。
- `src/ops/cuda/` 提供**仅限内部**的通用 CUDA 机制：CUB InclusiveScan 与基于 keep flag/prefix 的稳定 Compact 输出索引。其 CUDA Object Library 仅在需要的后端内部链接，不导出 SDK ABI；点云、深度的 payload Scatter、过滤和模型数值规则仍归算法所有。
- BEVFusionDet 的 `engine.cpp` 负责 TensorRT 固定端口约束，`runtime.cpp` 负责 Detector 生命周期与 Infer 编排；`branch_schedule.hpp` 管理实例私有双 Stream 和融合 Event；`module_probe.cpp` 仅构建诊断工具。
- `tools/` 与 `examples/` 负责离线准备、测量、参考对照和接入演示，不是运行时依赖。`centerpoint_grae` / `bevfusion_det_grae` 仅通过公共 Infer、DetectionResult、FrameContext 和 ITracker::Update 组合；序列/位姿读取和 JSONL 在示例 helper 中，不进入算法层。检测器不持有 Tracker，不新增公共流水线 API；两个程序的模型和轨迹状态独立，序列边界显式 Reset。

## 生命周期与契约

每个真实检测器/Tracker 实例管理自己的 GPU Stream、Engine、Context 和工作区。**同实例只能串行调用**；跨实例并行和第三方库的并发能力需要额外验证。无全局 GPU Reset。

输入 `View` 不拥有数据；上游应在 `Infer` 前使输入就绪，在返回前保持不变。成功返回同步完成并提交拥有存储的输出；失败保留调用方的旧结果。输入校验错误可按契约重试，执行状态损坏要求重建实例，DeviceLost 由宿主处理。

CenterPoint 使用 CUDA 体素化、FP16 libspconv、TensorRT Head 和算法专属 NMS。BEVFusionDet 使用 GPU 图像 Bicubic、点云体素化与 Sparse Depth，Camera/LiDAR 编码、BEV 融合、CPU Query 选择和 Detection Decode。静态相机几何/Pooling 索引按实例缓存；相机数、类别数、Query 数和 TensorRT 端口由私有 V2 模型规格验证；模型参数不进入公开运行配置。完整输入约束见 [API](API_SPEC.md)、[数据](DATA_SPEC.md) 和对应算法文档。

## 构建与交付

真实、Mock、no-backend 构建隔离；禁用真实算法返回 `NotSupported`，不会自动回退 Mock。三个真实后端可以单独编译，也可以一起编译；GRAE-only 只需 CUDA Runtime、TensorRT 和 YAML，不依赖检测器专用组件。DEB 打包目标机架构对应的 libspconv，CUDA、TensorRT、模型与 Engine 由部署环境提供。

生产构建关闭测试和示例时不构建 probe/reference、测试程序或无使用方的算法 core；公共 CPU 测试集中在 `tests/CMakeLists.txt`，算法 GPU 目标仍由各后端模块声明。测试所编译的禁用算法不链接进 SDK。示例共享已有 prepared reader 和轻量 `result_json.hpp`；Benchmark 只管理计时/Profiling，工具分类见 [tools](../tools/README.md)。

公共 API、模型契约、合成 GPU 算子、真实输入、安装消费者、精度和长期稳定性应分别验证。请以 [验证状态](VALIDATION.md) 判断发布范围，不能用烟测替代生产验收。
