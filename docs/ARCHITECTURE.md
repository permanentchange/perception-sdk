# 总体架构

状态：架构决策基线，已同步首版 Detection + OCC + Tracking 范围。数据与 API 规范及公共头文件已完成 M3.1 修正（v0.1.1）；真实模型适配、公共契约冻结、内部实现和 ABI 尚未完成。

## 1. 原则

API First、面向感知任务、保持简单。优先稳定上下游的数据语义和行为契约；只有出现真实复用需求才抽象内部组件。长期规划不意味着提前创建空接口。**统一数据表达，不统一算法决策。** 公共层规定格式、单位、生命周期、错误和调用行为；检测阈值、NMS、OCC 分类、跟踪关联、建轨、有效性判断、遮挡保留、轨迹删除及输出筛选均由具体算法决定。

## 2. 分层

```mermaid
flowchart TD
    A["External C++ Application"] --> B["Public API + Data Types"]
    B --> C["Algorithm Implementations"]
    C --> D["Common Infrastructure"]
    D --> E["CPU / CUDA / TensorRT"]
```

公共层提供独立任务级强类型接口与独立的多任务联合感知接口；具体算法自由组织计算。内部基础设施包含按需复用的几何数学、内存、配置、错误处理、CPU/CUDA 算子和 TensorRT 执行封装。传统算法不强制经过神经网络后端。端到端算法一次执行可返回多个任务结果，避免重复推理和状态更新。

首版 BEVFusion 输入一份已由上游拼接并补偿到参考时刻 Ego 的点云及多路图像，固定标定在创建时提供。一个多任务模型共享 BEV 特征计算，每次调用同时返回 DetectionResult 与 OccupancyResult（稠密语义体素）。联合结果只支持整体成功或失败，不支持部分成功或任务选择。GRAE-3DMOT 独立消费检测和必要时序上下文，输出 TrackingResult，不依赖 OCC；可使用符合输入要求的第三方检测。调用顺序由应用决定，框架不暴露 BEV 中间特征。

```mermaid
flowchart LR
    A["FrameBundle"] --> B["BEVFusion"]
    B --> C["DetectionResult"]
    B --> D["OccupancyResult"]
    C --> E["GRAE-3DMOT"]
    F["FrameContext"] --> E
    E --> G["TrackingResult"]
```

## 3. 数据体系

公共 API 采用强类型数据与可扩展布局描述，不暴露 OpenCV、PCL、Eigen、TensorRT 或 PyTorch 类型。点云与图像通过 View 描述内存、格式和布局；算法声明并验证实际支持的输入。FrameBundle 适用于传感器输入任务，不强制用于只消费感知结果的任务。

默认三维感知输出使用 Ego 坐标系，支持 Sensor、Odom、Map 等参考系。空间数据须具有坐标标识和时间锚点。外部提供标定、连续自车位姿或必要变换；算法自行选择内部计算坐标系。SDK 不负责定位和运动估计。跨帧计算不得把不同时间的移动 Ego 坐标系误当成同一个静止参考系。

时间单位、坐标轴、变换方向、旋转、速度语义、类别、OCC 体素布局和具体数据结构见 [DATA_SPEC.md](DATA_SPEC.md) 评审初稿。三维位姿转换遵循完整中心变换与明确的 Yaw/二维速度投影约定，非平面运动适用性必须验证，不假定无损；未提供的速度不得默认为真实零值，Unknown 不等于 Free。Detection 与 Tracking 共用类别语义，OCC 独立类别表。类别映射由具体算法负责，初始化后保持稳定。

## 4. 内存与行为

| 项目 | 基线 |
| --- | --- |
| 输入 | 支持 Host、Pinned Host、CUDA Device；非拥有式 View，不修改或释放调用方内存 |
| 输出 | 拥有式结果，RAII 管理；不因下一次调用失效 |
| 输出位置 | CPU 默认；大规模数据按算法能力支持 GPU |
| 工作资源 | 实例内部管理，按需预分配、复用 |
| 同步 | 公共调用同步完成，内部允许 CUDA 异步执行 |
| 生命周期 | 调用者保证输入就绪且在调用期间有效；返回后可复用 |
| 时序数据 | 算法自行保存必要历史，不偷偷持有输入指针 |

零拷贝仅在格式、设备及同步条件兼容时成立。Managed、DMA-BUF、NvBufSurface、外部内存池与异步互操作留待实际需求；Jetson 共享物理内存不意味着所有缓冲区可无条件互访。

## 5. 算法抽象和运行机制

外部通过 C++ 代码选择具体算法，配置不承担算法选择。相同任务共享调用契约；不同算法可有各自强类型配置和输入约束。无需 Registry、动态插件或通用计算图。

一个算法对象即独立运行实例，负责模型、工作资源与时序状态。生命周期为创建、重复调用、按需 Reset、RAII 释放。Reset 清除时序状态而不重新加载模型。同一实例（含 Reset 等操作）由调用者串行访问，不同实例允许并发。外部管理调度，SDK 管理 CPU/GPU 计算和必要 CUDA Stream、TensorRT Context。初期不建设全局资源池或模型共享机制，后续根据实测优化。

## 6. 模型管理

模型文件独立交付；算法实现与兼容模型分离。使用 YAML 加载为经过校验的强类型 C++ 配置，允许调用方直接构造或覆盖受支持的运行参数。区分模型 manifest 的固有参数（训练/导出、输入输出、类别及网格定义）与部署可调参数（设备、标定、输出内存和算法支持的阈值）。只按实际需求增加具体强类型运行字段。模型转换与 Engine 构建在 SDK 外部完成；创建实例时加载。平台相关 Engine 分别构建，不假定跨平台兼容。

## 7. 工程组织

单 Git 仓库、单 SDK 共享库 libperception.so，内部模块化。C++17/CMake/CUDA，优先 TensorRT；Eigen、yaml-cpp、OpenCV、PCL、稀疏卷积等按实际需求引入，尽量避免公共头文件传递第三方依赖。

计划目录（按实际开发逐步创建）：

| 目录 | 职责 |
| --- | --- |
| include/perception/ | 公共头文件 |
| src/algorithms/ | 具体算法 |
| src/common/ | 公共内部工具 |
| src/runtime/ | 推理执行 |
| src/operators/ | 可复用计算算子 |
| models/ | 模型配置与说明，模型文件独立交付 |
| examples/、tests/、tools/ | 示例、测试和调试工具 |
| cmake/、docs/ | 构建配置与文档 |

同源代码分别原生编译 x86_64 和 ARM64 版本，计划提供共享库、头文件、CMake Package Config 与 DEB 安装包。公共 API 初期稳定目标为源代码契约；不承诺任意编译器、标准库或版本之间二进制 ABI 兼容。

## 8. 质量体系

统一 Status 错误处理，失败不得伪装为有效空结果。可恢复的 Update 错误必须保留上次成功状态、时间戳和输出；无法保证状态一致时明确返回 InvalidState 并要求 Reset 或重建。实际定位/时钟不连续仍由调用者主动 Reset。基础日志与可选外部回调；默认不进行逐帧文件输出或详细 Profiling。使用单元测试、参考输出对比、回归、独立 Benchmark 及双平台实机验证。允许有依据的数值容差，不要求 FP16/FP32 跨设备逐位一致。

## 9. 接口冻结边界

[DATA_SPEC.md](DATA_SPEC.md) 与 [API_SPEC.md](API_SPEC.md) 已形成数据及行为契约初稿；[公共头文件](../include/perception) 已建立，并与规范共同评审。先冻结对外契约，内部 Tensor、算子、具体模型版本与优化方案保持灵活。现阶段已建立 CPU-only、显式启用的测试 Mock 库 libperception_mock.so，M3.1 本地 C++17 构建、扩展契约测试、Sanitizer 及安装后独立消费验证通过。Mock 不属于正式 SDK，也不改变单个正式动态库 libperception.so 的交付目标；真实推理、GPU 和目标平台验证尚未进行。接口冻结前须完成 [真实模型接入契约与冻结条件](API_SPEC.md#10-真实模型接入契约与冻结条件) 的检查；真实 GRAE 几何/速度特征与联合 BEVFusion 模型的具体输出规格仍待实测。

需求见 [REQUIREMENTS.md](REQUIREMENTS.md)，里程碑见 [ROADMAP.md](ROADMAP.md)。
