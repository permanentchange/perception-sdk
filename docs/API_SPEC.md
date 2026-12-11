# 公共 C++ API 与行为

源码项目版本为 0.3.0；发布版本以实际 Tag/包版本为准。以 `include/perception/` 的声明为准；数据含义见 [数据标准](DATA_SPEC.md)。真实 Detection-only 的 BEVFusionDet 已接入，GRAE 提供正式 ITracker；联合 Detection+OCC 的 BEVFusion 仍为预留接口。

## 1. 独立执行边界

```cpp
Status ILidarDetector::Infer(const PointCloudView&, DetectionResult&);
Status IBEVFusionDet::Infer(const FrameBundle&, DetectionResult&);
Status IBEVFusion::Infer(const FrameBundle&, BEVFusionResult&);
Status ITracker::Update(const DetectionResult&, const FrameContext&, TrackingResult&);
Status ITracker::Reset();
```

不强制纯LiDAR和联合感知共享输入或基类。实例通过具体工厂创建：
- CreateCenterPointVoxel(CenterPointVoxelConfig, unique_ptr<ILidarDetector>&)
- CreateBEVFusionDet(BEVFusionDetConfig, unique_ptr<IBEVFusionDet>&)
- CreateBEVFusion(BEVFusionConfig, unique_ptr<IBEVFusion>&)
- CreateGRAETracker(GRAETrackerConfig, unique_ptr<ITracker>&)

实际签名均为const配置引用。创建失败保留原有指针，成功后实例可执行；RAII销毁。公共头文件仅依赖标准库。普通查询和调用也由调用方串行，同实例不支持并发调用/销毁。

## 2. 配置与元数据

各算法 Load*Config 接口把 YAML 加载为各自强类型配置，失败不覆盖原配置。CenterPoint、BEVFusionDet 与 GRAE 有真实加载器，正式 BEVFusion 加载器返回 NotSupported；Mock 加载器不解析 YAML。

CenterPointVoxelConfig公开model_config_path、device_id、ego_frame_id、optional score_threshold。路径指向算法manifest，部署YAML中的相对路径相对于部署YAML，直接构造相对路径相对于进程工作目录；manifest资产相对于manifest目录。score_threshold仅覆盖最终分数阈值，不覆盖解码和逐类阈值。不支持的旧manifest需显式转换，不能猜字段。

BEVFusionDetConfig 持有 model_frame_id、ego_frame_id、模型所需相机的静态标定（普通 pinhole 或原生 Float32 矩阵二选一）、禁用相机 ID、max_time_delta_ns、score_threshold（默认 0.3，仅最终输出过滤；模型自身阈值仍生效）与可选诊断目录。它只输出 Detection，接受 Host/HostPinned 的 RGB8 单平面图像和 Float32 点云字段，不支持隐式同步或时序配准。其 V2 model manifest 定义相机槽、类别、Query 和图外参数；Engine 张量端口由私有运行时验证。公开 API/ABI 保持原样。

BEVFusionConfig另有固定cameras与occupancy_memory_type；GRAETrackerConfig有绑定的Object类别表。模型固有输入输出、权重、预处理、网格、类别映射在模型manifest；设备、安装标定、输出位置、已明确支持的阈值属于部署参数。按真实需求增加强类型字段，不设计动态配置字典。

各执行接口提供object_classes()。BEVFusionDet 另提供 required_camera_ids()，BEVFusion 另提供 occupancy_classes()/required_camera_ids()，Tracker 提供 supported_class_ids()。const引用在实例生命期内稳定；销毁后需要使用则自行拷贝。相机按ID匹配，不按输入vector位置猜槽位。

## 3. 成功与失败发布

Infer/Update仅在完整成功后提交输出；失败保留调用前结果，调用者必须检查本次Status。不能把保留的旧结果当成当前帧。合法空检测和执行失败不同。

CenterPoint单帧推理不要求位姿，不保留跨帧目标状态；空点云可返回空检测。输入错误可修正后重试，实例执行状态不可信时返回InvalidState并要求重建，无额外Reset接口。

BEVFusionDet 每次仅提交 DetectionResult，不伪造 OCC 或 velocity。输入校验失败可重试；已提交 GPU 工作后执行失败使该实例进入 InvalidState，DeviceLost 交由宿主恢复。相机和 LiDAR 的两个私有 Stream 在融合前通过 Event 汇合，成功返回已同步完成；不引入跨帧工作。

BEVFusion每次固定Detection+OCC，全部有效才成功。当前按单帧联合模型设计，真实模型是否含时序状态仍待验证，不隐式引入缓存。

Tracker成功才提交时刻、历史和ID；可恢复输入错误不消耗时间步，允许修正后重试同一合法时刻或跳过失败帧。非Ok、非InvalidState、非DeviceLost的Update错误必须保留上次成功状态或已经安全回滚。无法保证状态一致则返回InvalidState，后续持续拒绝直到成功Reset/重建。真实定位跳变、回放跳转、时钟切换、数据流变化仍由调用者主动Reset。Reset保留模型配置和工作资源；失败则重建。

这些约束不规定算法的轨迹保留、匹配或输出筛选。GRAE 要求每帧有效 EgoPose、匹配的 Ego 输入 Header 和严格递增的时间；未知速度保留 nullopt。参考系改变需 Reset。公开输出回到当前 Ego，无法表示为 upright yaw 的倾斜预测框返回 UnsupportedFormat，并保留状态和旧结果；修正后可重试同一时刻。Reset 后 ID 从 1 开始，健康 Runtime 无需重载；不可恢复 Runtime 错误需重新创建。真实数据跟踪精度仍待验证。

## 4. 错误码

| Code | 含义/恢复 |
|---|---|
| Ok | 本次成功 |
| InvalidArgument | 输入描述、内容或时序违反契约 |
| InvalidConfig | 配置/标定/模型语义不合法 |
| UnsupportedFormat | 算法不支持该数据格式或内存路径 |
| ModelLoadFailed | 模型读取、形状、反序列化或初始化失败 |
| OutOfMemory | 资源不足；公共输出不被覆盖 |
| CudaError | 可报告的CUDA操作错误；不能据此推断所有GPU故障可恢复 |
| InferenceFailed | 计算/解码失败 |
| InvalidState | 当前实例状态不可信，需Reset（若支持）或重建 |
| InternalError | 其他内部错误 |
| NotSupported | 该构建未提供所请求算法/操作；绝不回退Mock |
| DeviceLost | CUDA设备/上下文可能已不可恢复；停止使用实例，由宿主决定进程级恢复 |

message供诊断，程序不解析文本。具体执行中发生致命设备错误时，即使重新创建实例也可能失败，SDK不调用全局cudaDeviceReset、不主动终止进程。外部二进制库内部错误行为需实机核验。C++非法指针、数据竞争、第三方进程终止和极端内存耗尽不属于“所有错误都能转换Status”的保证。

## 5. 同步、所有权与线程

外部输入必须在调用前就绪，期间不可修改/释放。正常或可恢复返回前相关工作已完成，不遗留对借用输入的访问。设备级致命故障不承诺正常GPU读写/清理，不消费失败输出。

实例管理自己的设备、一个或多个 Stream、Event、Context 和缓冲区，作用域结束尽力恢复调用线程原设备。不同实例可独立运行，但第三方依赖并发能力需要验证；没有全局GPU调度器。

结果拥有数据，下一次调用/Reset/实例销毁不使旧结果失效。Buffer复制共享不可变存储，移动后源view为空；View不持有存储。异步下游消费保持结果直到其完成，并保持SDK动态库和GPU运行环境有效。

## 6. 构建隔离与当前可用性

Mock与真实后端互斥，安装目录分离。Mock需显式PERCEPTION_BUILD_MOCK和消费者PERCEPTION_ACCEPT_MOCK；生产工厂没有自动Mockfallback。真实 CenterPoint 消费者使用 `find_package(Perception 0.3.0 EXACT CONFIG REQUIRED COMPONENTS CenterPointVoxel)`；BEVFusionDet 使用 `COMPONENTS BEVFusionDet`；GRAE 使用 `COMPONENTS GRAE3DMOT`。真实组件请求拒绝 Mock/no-backend 包。该组件是构建能力声明，不替代动态依赖及模型加载检查。

CenterPointVoxel、BEVFusionDet 和 GRAE 均为真实后端，可选择单独或共同编译；Orin 已完成 BEVFusionDet 两帧真实推理烟测。独立的仅 BEVFusionDet DEB 路径需要目标机再验证。正式 BEVFusion 工厂继续返回 NotSupported。GRAE 默认关闭，关闭时其工厂返回 NotSupported。只有同时关闭 CenterPoint、BEVFusionDet 与 GRAE 才属于 no-backend 构建，不提供 CPU 检测算法。严格数值/标注精度和长期质量验收仍见 [验证记录](VALIDATION.md)。

MockCenterPoint接受mock://centerpoint_voxel，非空XYZ点云返回固定car；MockFusion固定输出人工Detection+2×3×4 OCC；MockTracker仅按同类同中心生成测试ID。测试类别不是正式模型类别，不验证模型精度或实际自车坐标转换。

## 7. 最小使用方式

```cpp
std::unique_ptr<perception::ILidarDetector> detector;
auto status = perception::CreateCenterPointVoxel(config, detector);
if (!status.ok()) return status;

perception::DetectionResult detections;
status = detector->Infer(cloud, detections);
if (!status.ok()) return status;

```

数据输入由上游准备，不需要暴露 CUDA/TensorRT 头文件给调用者。BEVFusionDet 以 `CreateBEVFusionDet(config, detector)` 创建，`Infer(FrameBundle, DetectionResult)` 返回，接受 V2 模型声明的相机槽、标定与数据布局。完整调用见 [BEVFusionDet](BEVFUSION_DET.md)、[BEVFusionDet 最小示例](../examples/minimal_bevfusion_det/README.md)、[BEVFusionDet 持续推理示例](../examples/streaming_bevfusion_det/README.md)、[CenterPoint 使用指南](CENTERPOINT_VOXEL.md) 与 [最小 C++ 示例](../examples/minimal_centerpoint/README.md)。

## 8. 版本查询

~~~cpp
#include <perception/version.hpp>

const char* version = perception::GetVersion();
const char* build = perception::GetBuildInfo();
~~~

两个接口均为 noexcept，返回实际加载共享库中的只读字符串，有效至该库卸载。GetVersion 返回 SDK 版本（如 0.3.0），GetBuildInfo 返回构建时元数据。字段与命令行查询见 [DEB 打包与版本](PACKAGING.md)。

真实算法的模型契约及使用方法见 [CenterPoint](CENTERPOINT_VOXEL.md) 与 [BEVFusionDet](BEVFUSION_DET.md)。发布范围见 [验证状态](VALIDATION.md)。
