# 公共 C++ API 与行为

版本：0.2.0。声明以 `include/perception/` 为准；数据含义见 [数据标准](DATA_SPEC.md)。BEVFusion 和 GRAE 的真实模型适配尚未完成。

## 1. 三个执行边界

```cpp
Status ILidarDetector::Infer(const PointCloudView&, DetectionResult&);
Status IBEVFusion::Infer(const FrameBundle&, BEVFusionResult&);
Status ITracker::Update(const DetectionResult&, const FrameContext&, TrackingResult&);
Status ITracker::Reset();
```

不强制纯LiDAR和联合感知共享输入或基类。实例通过具体工厂创建：
- CreateCenterPointVoxel(CenterPointVoxelConfig, unique_ptr<ILidarDetector>&)
- CreateBEVFusion(BEVFusionConfig, unique_ptr<IBEVFusion>&)
- CreateGRAETracker(GRAETrackerConfig, unique_ptr<ITracker>&)

实际签名均为const配置引用。创建失败保留原有指针，成功后实例可执行；RAII销毁。公共头文件仅依赖标准库。普通查询和调用也由调用方串行，同实例不支持并发调用/销毁。

## 2. 配置与元数据

三个Load*Config接口把YAML加载为各自强类型配置，失败不覆盖原配置。正式版本目前只实现CenterPoint loader，BEVFusion/GRAE返回NotSupported；Mock loader不解析YAML。

CenterPointVoxelConfig公开model_config_path、device_id、ego_frame_id、optional score_threshold。路径指向算法manifest，部署YAML中的相对路径相对于部署YAML，直接构造相对路径相对于进程工作目录；manifest资产相对于manifest目录。score_threshold仅覆盖最终分数阈值，不覆盖解码和逐类阈值。不支持的旧manifest需显式转换，不能猜字段。

BEVFusionConfig另有固定cameras与occupancy_memory_type；GRAETrackerConfig有绑定的Object类别表。模型固有输入输出、权重、预处理、网格、类别映射在模型manifest；设备、安装标定、输出位置、已明确支持的阈值属于部署参数。按真实需求增加强类型字段，不设计动态配置字典。

各执行接口提供object_classes()。BEVFusion还提供occupancy_classes()/required_camera_ids()，Tracker提供supported_class_ids()。const引用在实例生命期内稳定；销毁后需要使用则自行拷贝。相机按ID匹配，不按输入vector位置猜槽位。

## 3. 成功与失败发布

Infer/Update仅在完整成功后提交输出；失败保留调用前结果，调用者必须检查本次Status。不能把保留的旧结果当成当前帧。合法空检测和执行失败不同。

CenterPoint单帧推理不要求位姿，不保留跨帧目标状态；空点云可返回空检测。输入错误可修正后重试，实例执行状态不可信时返回InvalidState并要求重建，无额外Reset接口。

BEVFusion每次固定Detection+OCC，全部有效才成功。当前按单帧联合模型设计，真实模型是否含时序状态仍待验证，不隐式引入缓存。

Tracker成功才提交时刻、历史和ID；可恢复输入错误不消耗时间步，允许修正后重试同一合法时刻或跳过失败帧。非Ok、非InvalidState、非DeviceLost的Update错误必须保留上次成功状态或已经安全回滚。无法保证状态一致则返回InvalidState，后续持续拒绝直到成功Reset/重建。真实定位跳变、回放跳转、时钟切换、数据流变化仍由调用者主动Reset。Reset保留模型配置和工作资源；失败则重建。

这些约束不规定算法的轨迹保留、匹配或输出筛选。当前GRAE模型适配要求有效速度/位姿仍待真实数据验证，不能用零速度冒充缺失。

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

实例管理自己的设备、Stream、Context和缓冲区，作用域结束尽力恢复调用线程原设备。不同实例可独立运行，但第三方依赖并发能力需要验证；没有全局GPU调度器。

结果拥有数据，下一次调用/Reset/实例销毁不使旧结果失效。Buffer复制共享不可变存储，移动后源view为空；View不持有存储。异步下游消费保持结果直到其完成，并保持SDK动态库和GPU运行环境有效。

## 6. 构建隔离与当前可用性

Mock与真实后端互斥，安装目录分离。Mock需显式PERCEPTION_BUILD_MOCK和消费者PERCEPTION_ACCEPT_MOCK；生产工厂没有自动Mockfallback。真实CenterPoint消费者使用 `find_package(Perception 0.2.0 EXACT CONFIG REQUIRED COMPONENTS CenterPointVoxel)`；即使显式允许Mock，该组件请求仍拒绝Mock及no-backend包。该组件是构建能力声明，不替代动态依赖及模型加载检查。

CenterPoint 为真实后端。双平台源码安装、DEB 安装和基础接口测试已通过；真实模型与生产质量验收范围见 [验证记录](VALIDATION.md)。正式 BEVFusion/GRAE 工厂当前返回 NotSupported。`PERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF` 为 no-backend 工厂隔离测试，不提供 CPU 检测算法。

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

数据输入由上游准备，不需要暴露CUDA/TensorRT头文件给调用者。完整调用见 [CenterPoint 使用指南](usage/CENTERPOINT_VOXEL.md) 与 [最小 C++ 示例](../examples/minimal_centerpoint/README.md)。

## 8. 版本查询

~~~cpp
#include <perception/version.hpp>

const char* version = perception::GetVersion();
const char* build = perception::GetBuildInfo();
~~~

两个接口均为 noexcept，返回实际加载共享库中的只读字符串，有效至该库卸载。GetVersion 返回 SDK 版本（如 0.2.0），GetBuildInfo 返回构建时元数据。字段与命令行查询见 [DEB 打包与版本](PACKAGING.md)。

真实算法接入门槛见 [路线图](ROADMAP.md)，CenterPoint 模型行为见 [模型契约](algorithms/CENTERPOINT_VOXEL.md)。
