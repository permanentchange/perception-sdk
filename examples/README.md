# Examples：SDK 公共 API 与示例辅助代码的边界

**阅读任何示例前请先区分：** 安装后的 SDK 只承诺 `include/perception/` 中声明的公共接口；`examples/` 内的文件读取器、输入适配器、日志打印、Benchmark 工具和模拟数据均为**示例代码**，不是 SDK 的公共 API，也不应被当作稳定 ABI 依赖。

## 源码标注约定

| 标记 | 含义 | 具体例子 |
|---|---|---|
| `[SDK API]` | 已安装 SDK 头文件声明的类型、函数或接口方法；外部可直接依赖 | `perception::BEVFusionDetConfig`、`perception::LoadBEVFusionDetConfig`、`perception::CreateBEVFusionDet`、`perception::CreateCenterPointVoxel`、`IBEVFusionDet::Infer`、`FrameBundle`、`DetectionResult`、`Status` |
| `[EXAMPLE ONLY]` | 仓库示例定义的函数、结构体或测试策略；**不**属于 SDK | `bevfusion_example::OwnedFrame`、`LoadPreparedFrame`、`OwnedFrame::View`、`Require`、`PrintDetections`、`perception::example::ReadPcd`、`RunBenchmark` |
| `[APP INTEGRATION]` | 外部业务通常需要替换或实现的部分 | 同步的传感器输入、点云坐标转换、RGB 数据源、ROS/网络发布、进程监管及背压策略 |

`<perception/...>` 是安装后的 SDK 公共头文件；`"prepared_frame.hpp"`、`"pcd_reader.hpp"`、`"../benchmark.hpp"` 是本仓库示例私有头文件。即使示例工具用了 `perception::example` 命名空间，**它也不是公共 API**。标准 C++ 类型（如 `std::unique_ptr`）属于 C++ 标准库，不是 SDK 自定义接口。

**示例工具不等于算法：** `LoadPreparedFrame` 只读 YAML/BIN/JPEG，`OwnedFrame::View` 只构造借用式 `FrameBundle`，`Require` 只检查 `Status`，`PrintDetections` 只写控制台；真正的 BEVFusionDet 推理由 `detector->Infer(frame, result)` 完成。

## 示例导航

| 示例或辅助文件 | 用途 | 适合什么场景 |
|---|---|---|
| [minimal_bevfusion_det](minimal_bevfusion_det/README.md) | 已安装真实 SDK：一帧 LiDAR+Camera，创建检测器并调用一次 `Infer` | 第一次集成 BEVFusionDet，先看这里 |
| [streaming_bevfusion_det](streaming_bevfusion_det/README.md) | 复用实例，轮转 prepared 帧，演示循环、错误和停止 | 理解持续推理生命周期；不是真正的传感器驱动 |
| [bevfusion_det_support](bevfusion_det_support/README.md) | 示例自定义 `OwnedFrame` / `View` / YAML、JPEG、BIN 读取、输出打印 | 阅读 View/内存所有权；不复制进 SDK |
| [minimal_centerpoint](minimal_centerpoint/README.md) | 已安装真实 SDK：单帧点云输入与 Detection 输出 | 第一次集成 CenterPointVoxel |
| [bevfusion_det](bevfusion_det/main.cpp) | 原有真实模型离线 batch/benchmark/单帧 Demo | 离线测试、性能测量，不是最小应用 API |
| [centerpoint_voxel](centerpoint_voxel/main.cpp) | 原有真实模型输入验证、PCD batch、benchmark | 离线诊断、性能测量 |
| [grae_3dmot](grae_3dmot/README.md) | 正式公共 ITracker、连续帧 Update、Ego 输出与 Reset；真实 TensorRT | 第一次集成 GRAE，构造输入仅用于演示 |
| [centerpoint_grae](../docs/DETECTION_TRACKING.md) | 真实 PCD 序列 → CenterPoint → 正式 GRAETracker → JSONL | 公共接口组合；位姿缺失时必须显式启用静止模式 |
| [bevfusion_det_grae](../docs/DETECTION_TRACKING.md) | 复用 prepared 点云、图像、jobs，真实 Infer → Update | LiDAR+Camera 连续跟踪；不直接调用私有 Pipeline |
| [consumer](consumer/CMakeLists.txt) | 安装包/Mock/no-backend 合约检测，按已安装包的 GRAE 能力选择工厂断言 | CMake 包验证，不是传感器接入样例 |
| [mock_demo.cpp](mock_demo.cpp) / [mock_fixture.hpp](mock_fixture.hpp) | **测试专用 Mock**；输出合成结果 | 不能作为真实 BEVFusionDet 或 OCC/Tracker 后端例证 |
| [result_json.hpp](result_json.hpp) | 轻量 Quote / Detection JSON 输出；不依赖 Profiling/CUDA | Benchmark、Batch、组合示例共用 |
| [benchmark.hpp](benchmark.hpp) | Examples 计时、报告辅助逻辑 | 不属于 SDK `Infer` 接口 |

旧 `bevfusion_det_demo` 的单帧、Batch、Benchmark 现在也复用同一个 prepared reader。它保留各自 CLI 和报告格式；Batch 的 phase/warmup/repeat/summary 仍由 Batch 管理。每个模式在同步 Infer 期间保留 OwnedFrame 存储；Benchmark 的输入 View 在计时循环前构造。各目标构建条件见 [BUILD_AND_RUN](../docs/BUILD_AND_RUN.md#生产与开发目标)。

## 怎样读两个 BEVFusionDet 示例？

~~~cpp
// [SDK API] SDK 公共配置、工厂、检测器和输出
perception::BEVFusionDetConfig config;
auto status = perception::LoadBEVFusionDetConfig("runtime.yaml", config);

std::unique_ptr<perception::IBEVFusionDet> detector;
if (status.ok())
    status = perception::CreateBEVFusionDet(config, detector);

// [EXAMPLE ONLY] 从 prepared 测试文件读取数据，真实接入时替换
auto owned = bevfusion_example::LoadPreparedFrame("frame.frame.yaml", config);

// [EXAMPLE ONLY] 辅助方法构造 [SDK API] FrameBundle；不复制点云/图像
perception::FrameBundle frame = owned.View(config, 0);

// [SDK API] 真正的同步推理与拥有式输出
perception::DetectionResult result;
if (status.ok())
    status = detector->Infer(frame, result);

// [APP INTEGRATION] 只有成功才能消费结果；生产系统在这里发布数据
if (status.ok())
    bevfusion_example::PrintDetections("frame", result); // [EXAMPLE ONLY]
~~~

此片段解释**调用边界**，不是可独立编译的程序；实际代码请使用上述示例文件。外部程序不需要 `OwnedFrame`，只要正确创建公共 `FrameBundle` 即可。

### SDK 契约与应用责任

- **SDK 保证：** 接口接收 `PointCloudView` / `FrameBundle`、返回 `Status`，仅成功时提交 `DetectionResult`；成功返回同步完成，结果拥有自己的检测数据。
- **应用负责：** 相机与雷达采集、时间同步、去畸变、点云坐标变换、真实标定、缓冲区存活期、下游发布，以及遇到不可恢复设备错误时的进程恢复。
- **实例生命周期：** 启动时加载配置并创建一次检测器；同一实例逐帧串行 `Infer`，输入在调用期间保持有效且不可变。失败不允许发布本次结果；`InvalidState` 需重新创建实例，`DeviceLost` 交由宿主恢复。

SDK 公开类型的准确声明见 [API_SPEC](../docs/API_SPEC.md) 和 [DATA_SPEC](../docs/DATA_SPEC.md)。模型输入差异请分别参看 [BEVFusionDet](../docs/BEVFUSION_DET.md) 与 [CenterPointVoxel](../docs/CENTERPOINT_VOXEL.md)。
