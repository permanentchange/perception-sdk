# 公共 C++ API 与行为

以 `include/perception/` 的声明为准；数据含义见 [数据标准](DATA_SPEC.md)。真实后端为 CenterPointVoxel、BEVFusionDet（仅 Detection）、GRAE-3DMOT、GRAEKFTracker 与 CPU CVPredictor；联合 Detection+Occupancy 的 IBEVFusion 为预留接口。

## 1. 执行接口

```cpp
Status ILidarDetector::Infer(const PointCloudView&, DetectionResult&);
Status IBEVFusionDet::Infer(const FrameBundle&, DetectionResult&);
Status IBEVFusion::Infer(const FrameBundle&, BEVFusionResult&);
Status ITracker::Update(const DetectionResult&, const FrameContext&, TrackingResult&);
Status ITracker::Reset();
// IGRAEKFTracker : ITracker，沿用 Update/Reset、类别查询及 TrackingResult。
Status ICVPredictor::Predict(const TrackingResult&, PredictionResult&);
Status ICVPredictor::PrepareOutput(const FrameHeader&, size_t max_objects, PredictionResult&);
Status ICenterPointGRAETrackerCVPredictor::Infer(const PointCloudView&, const FrameContext&, DetectionTrackingPredictionResult&);
Status IBEVFusionDetGRAETrackerCVPredictor::Infer(const FrameBundle&, DetectionTrackingPredictionResult&);
Status ICenterPointGRAETrackerCVPredictor::Reset();
Status IBEVFusionDetGRAETrackerCVPredictor::Reset();
Status ICenterPointGRAETracker::Infer(const PointCloudView&, const FrameContext&, DetectionTrackingResult&);
Status IBEVFusionDetGRAETracker::Infer(const FrameBundle&, DetectionTrackingResult&);
Status ICenterPointGRAETracker::Reset();
Status IBEVFusionDetGRAETracker::Reset();
```

各算法通过独立工厂创建，配置以 const 引用传入：

```cpp
Status CreateCenterPointVoxel(const CenterPointVoxelConfig&, std::unique_ptr<ILidarDetector>&);
Status CreateBEVFusionDet(const BEVFusionDetConfig&, std::unique_ptr<IBEVFusionDet>&);
Status CreateBEVFusion(const BEVFusionConfig&, std::unique_ptr<IBEVFusion>&);
Status CreateGRAETracker(const GRAETrackerConfig&, std::unique_ptr<ITracker>&);
Status LoadGRAEKFTrackerConfig(const std::string&, GRAEKFTrackerConfig&);
Status CreateGRAEKFTracker(const GRAEKFTrackerConfig&, std::unique_ptr<IGRAEKFTracker>&);
Status CreateCVPredictor(const CVPredictorConfig&, std::unique_ptr<ICVPredictor>&);
Status CreateCenterPointGRAETrackerCVPredictor(const CenterPointGRAETrackerCVPredictorConfig&, std::unique_ptr<ICenterPointGRAETrackerCVPredictor>&);
Status CreateBEVFusionDetGRAETrackerCVPredictor(const BEVFusionDetGRAETrackerCVPredictorConfig&, std::unique_ptr<IBEVFusionDetGRAETrackerCVPredictor>&);
Status CreateCenterPointGRAETracker(const CenterPointGRAETrackerConfig&, std::unique_ptr<ICenterPointGRAETracker>&);
Status CreateBEVFusionDetGRAETracker(const BEVFusionDetGRAETrackerConfig&, std::unique_ptr<IBEVFusionDetGRAETracker>&);
```

上述符号位于 `perception` 命名空间。创建失败保留原有指针，成功后实例可执行；用 unique_ptr 管理生命周期。公共头文件仅依赖标准库。普通查询和调用也由调用方串行，同实例不支持并发调用或销毁。

## 2. 配置与元数据

`Load*Config` 读取算法自己的部署 YAML，填充强类型配置；失败保留原配置。CenterPoint 与 BEVFusionDet 的模型 manifest 独立于部署配置。GRAE 使用单文件 YAML，model 节点直接包含 Engine 和模型契约，另含设备、坐标、业务类别及算法参数。

| 配置 | 部署 YAML 中的模型声明 | 部署参数 |
|---|---|---|
| `CenterPointVoxelConfig` | `model_config_path` | `device_id`、`ego_frame_id`、可选最终 `score_threshold` |
| `BEVFusionDetConfig` | `model_config` | 点云/Ego 坐标关系、每路相机 source/标定/preprocessing、禁用槽、时间容差、最终阈值与可选诊断目录 |
| `CVPredictorConfig` | 无模型 | `horizon_sec`、`rate_hz` |
| `GRAETrackerConfig` | 内嵌 `model` | `device_id`、`ego_frame_id`、必填 `object_classes`、可选 `class_mapping`、`history`、`association`、`lifecycle` |

CenterPoint 和 BEVFusionDet 的 C++ 模型路径成员为 `model_config_path`；GRAE 使用 `GRAEModelConfig model`，不再提供 model_config_path 或旧 YAML model_config 引用。其两个 Engine 路径成员为 spatial_engine_path、temporal_engine_path，n/m 为 GRAEOptimizationProfile（min/opt/max），另含固定 feature_dimension=128 与 classes 声明；默认 N={1,64,128}、M={1,48,256}，创建时核对实际 Engine。

YAML 相对路径以所属 YAML 目录解析；直接构造 C++ 配置中的相对路径以进程工作目录解析，检测器模型资产相对 manifest 目录解析。GRAE 顶层须为 schema_version=1、kind=grae_3dmot，全部模型声明放在 model 内。

GRAE 的 history、association、lifecycle 分别为 GRAEHistoryConfig、GRAEAssociationConfig、GRAELifecycleConfig。历史窗口默认 6 秒，关联/保留规则采用算法默认值，速度直接使用原算法输出。修改参数需要重建实例，Reset 保留配置；参数、范围及默认值见 [GRAE 算法参数](GRAE_3DMOT.md#算法参数)。本次修改改变公共配置结构布局，旧二进制调用方需使用匹配的 SDK 头文件和共享库重新编译。

BEVFusionDet 的 `point_cloud_frame_id` 匹配点云 Header，`ego_frame_id` 匹配 Context 和输出 Header；名称不转换坐标。`T_ego_from_point_cloud` 表示输入点云到 Ego 的实际平移与 Yaw 变换，用于相机几何和检测输出，不预先变换模型输入。模型槽位、类别和几何由 V2 manifest 声明。完整配置见 [BEVFusionDet](BEVFUSION_DET.md#3-runtime-配置和输入)。

CenterPoint 的可选分数覆盖仅作用于 NMS 后的最终输出；BEVFusionDet 的 `score_threshold` 默认 0.3，也只作用于最终过滤。GRAE 输入类别表和显式映射见 [GRAE](GRAE_3DMOT.md#输入类别适配)。预留的 BEVFusion 配置另有固定 cameras 和 occupancy_memory_type，其正式加载器返回 NotSupported。

SDK 0.4.0 的共享库 SOVERSION 为 1。消费者必须使用匹配版本的公共头文件与共享库编译链接。

检测、跟踪及固定组合接口提供object_classes()；独立 ICVPredictor 不绑定类别表。BEVFusionDet 另提供 required_camera_ids()，BEVFusion 另提供 occupancy_classes()/required_camera_ids()，Tracker 提供 supported_class_ids()。const引用在实例生命期内稳定；销毁后需要使用则自行拷贝。相机按ID匹配，不按输入vector位置猜槽位。

两种固定组合分别在 `<perception/centerpoint_grae_tracker.hpp>`、`<perception/bevfusion_det_grae_tracker.hpp>` 声明。`CenterPointGRAETrackerConfig` 包含 `CenterPointVoxelConfig detector` 和 `GRAETrackerConfig tracker`；融合组合对应 `BEVFusionDetConfig detector` 和 `GRAETrackerConfig tracker`。继续使用现有两个 YAML 加载器，无组合 YAML 或新增加载器。独立 GRAE YAML 加载器仍要求有效 object_classes；直接构造组合的 C++ 配置时，tracker.object_classes 可留空。工厂始终在副本中用检测器实际类别表替换该成员，再校验 class_mapping、创建 Tracker；不修改调用方配置。双方 device_id、ego_frame_id 必须一致，否则返回 InvalidConfig。

组合接口提供 object_classes()/supported_class_ids()；融合组合另有 required_camera_ids()，引用生命期与上面的查询一致。两种组合不继承独立检测器或 Tracker 接口，一次 Infer 同时完成检测和跟踪。

独立 CV 接口位于 `<perception/cv_predictor.hpp>`，只使用当前跟踪目标、无跨帧状态；`LoadCVPredictorConfig` 加载 schema_version=1、kind=cv_predictor 的独立 YAML。horizon_sec 默认 6，rate_hz 默认 10。`Predict` 无需预调用 `PrepareOutput`；后者为有状态组合准备临时输出，检查时间戳范围并预留对象/采样容量，准备后的内容不是预测结果。匹配 Header 且有效目标数不超过预留上限时，Predict 成功路径不分配内存。非法输入检查在修改输出前完成。

新增组合分别位于 `<perception/centerpoint_grae_cv_predictor.hpp>` 和 `<perception/bevfusion_det_grae_cv_predictor.hpp>`，配置为平级 detector、tracker、predictor 三个强类型成员。一份实例在一次 Infer 内依次执行检测、GRAE 跟踪、CV 外推，输出 DetectionTrackingPredictionResult。元数据和 Reset 沿用对应检测跟踪组合。它们持有现有公共检测跟踪组合与独立 ICVPredictor，不访问子算法私有实现。使用方式见 [CV 预测](CV_PREDICTOR.md)。

GRAEKFTracker 在 `<perception/grae_kf.hpp>` 声明，复用公开 GRAE 模型、类别、历史、关联与生命周期配置类型，并增加 GRAEKalmanConfig kalman。独立 YAML 的 kind=grae_kf。Update 在连续固定参考系 XY 上先预测、用预测状态参与 GRAE 关联、再用原始匹配观测校正；KF、ID、Feature、时间和历史统一提交。原 GRAE 不增加 KF 行为。

四个新增组合为 ICenterPointGRAEKFTracker、IBEVFusionDetGRAEKFTracker 及各自的 CVPredictor 版本，配置/工厂和输入签名与对应原组合平行，tracker 成员改为 GRAEKFTrackerConfig。检测跟踪返回 DetectionTrackingResult，带预测的返回 DetectionTrackingPredictionResult；类别绑定、元数据、Reset、预分配和错误恢复沿用原组合。参数、头文件、构建组件及用法见 [GRAEKF](GRAE_KF.md)。

## 3. 成功与失败发布

Infer/Update/Predict仅在完整成功后提交输出；失败保留调用前结果，调用者必须检查本次Status。不能把保留的旧结果当成当前帧。合法空检测和执行失败不同。

CenterPoint单帧推理不要求位姿，不保留跨帧目标状态；空点云可返回空检测。输入错误可修正后重试，实例执行状态不可信时返回InvalidState并要求重建，无额外Reset接口。

BEVFusionDet 每次仅提交 DetectionResult，不伪造 OCC 或 velocity。输入校验失败可重试；稀疏容量超限返回 InferenceFailed，不提交网络；健康实例可重试。主机精确容量检查或网络前准备拒绝时须排空已提交的预处理工作。预处理/网络提交执行或排空失败会使实例失效，后续返回 InvalidState；DeviceLost 由宿主处理。成功返回已完成两条私有 Stream 的工作，不引入跨帧执行。

预留 IBEVFusion 契约要求 Detection 与 Occupancy 同时有效才成功；当前无真实实现，不承诺任何时序模型能力。

Tracker成功才提交时刻、历史和ID；可恢复输入错误不消耗时间步，允许修正后重试同一合法时刻或跳过失败帧。非Ok、非InvalidState、非DeviceLost的Update错误必须保留上次成功状态或已经安全回滚。无法保证状态一致则返回InvalidState，后续持续拒绝直到成功Reset/重建。真实定位跳变、回放跳转、时钟切换、数据流变化仍由调用者主动Reset。Reset保留模型配置和工作资源；失败则重建。

这些约束不规定算法的轨迹保留、匹配或输出筛选。GRAE 要求每帧有效 EgoPose、匹配的 Ego 输入 Header 和严格递增的时间；未知速度保留 nullopt。参考系改变需 Reset。公开输出回到当前 Ego，无法表示为 upright yaw 的倾斜预测框返回 UnsupportedFormat，并保留状态和旧结果；修正后可重试同一时刻。Reset 后 ID 从 1 开始，健康 Runtime 无需重载；不可恢复 Runtime 错误需重新创建。

固定组合返回 DetectionTrackingResult：detection 和 tracking 同时成功才提交。CenterPoint 点云 Header 须与 Context 完全一致；融合输入沿用 BEVFusionDet 点云/Context 契约。组合继承 GRAE 的有效 EgoPose、时序和参考系要求。检测失败不调用 Tracker；跟踪可恢复失败保留跟踪历史及整个旧输出，可修正后重试同一时刻。提交跟踪状态后只进行无异常移动和无分配 Profile 收尾。错误保留子算法错误码，message 标注阶段。已观察到检测器 InvalidState 或任一子调用 DeviceLost 后，组合持续拒绝执行及 Reset，要求重建或宿主设备恢复。其余 Reset 转交 GRAE，成功后开始新跟踪生命周期，不重载模型、不自动按断档重置，也不保证修复未被 Reset 支持的 Runtime 故障。

CV 组合在跟踪调用前按 GRAE 已验证的 M.max 预留预测结果；成功跟踪提交后只进行无分配的 CV 计算、无异常移动和 Profile 收尾。预留失败、检测失败及可恢复跟踪失败均保留整个旧输出和上次成功跟踪状态。若已提交后出现子算法契约违例，组合进入持续 InvalidState，成功 Reset 或重建后才能使用；不声称回滚已经推进的跟踪状态。检测器致命状态/DeviceLost 的恢复规则继续沿用原组合。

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

GPU 实例管理自己的设备、一个或多个 Stream、Event、Context 和缓冲区，作用域结束尽力恢复调用线程原设备。不同实例可独立运行，但第三方依赖并发能力需要验证；没有全局GPU调度器。

结果拥有数据，下一次调用/Reset/实例销毁不使旧结果失效。Buffer复制共享不可变存储，移动后源view为空；View不持有存储。异步下游消费保持结果直到其完成，并保持SDK动态库和GPU运行环境有效。

## 6. 构建隔离与当前可用性

Mock与真实后端互斥，安装目录分离。Mock需显式PERCEPTION_BUILD_MOCK和消费者PERCEPTION_ACCEPT_MOCK；生产工厂没有自动Mockfallback。真实消费者按 [构建指南](BUILD_AND_RUN.md) 请求对应组件（CenterPointVoxel、BEVFusionDet、GRAE3DMOT、CenterPointGRAETracker 或 BEVFusionDetGRAETracker）。组合组件要求对应检测器和 GRAE 同时启用，没有独立开关；Mock/no-backend 及缺少任一所需后端时，组合工厂返回 NotSupported。组件是构建能力声明，不替代动态依赖及模型加载检查。

五个真实算法可单独或组合构建；未启用的工厂返回 NotSupported。非 Mock 新构建默认全部启用，Mock 默认全部关闭；五个开关均关闭才是 no-backend。CVPredictor 是实际 CPU 预测算法，单独构建无需 GPU 依赖。新增安装组件 CVPredictor、CenterPointGRAETrackerCVPredictor、BEVFusionDetGRAETrackerCVPredictor；预测组合要求对应检测器、GRAE3DMOT、CVPredictor 同时启用，无独立组合开关。GRAEKF 的独立开关 PERCEPTION_ENABLE_GRAE_KF 默认随非 Mock 构建开启；组件 GRAEKFTracker 及其组合只要求自身算法依赖，不要求原 GRAE 启用。平台、精度和安装验收见 [验证记录](VALIDATION.md)。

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

数据输入由上游准备，不需要暴露 CUDA/TensorRT 头文件给调用者。PCD/JPEG/PNG 文件读取、`--nus-root`、输入清单、Benchmark 和可视化属于源码应用工具。两种固定检测跟踪组合属于 SDK 接口，创建、逐帧执行和 Reset 见 [检测跟踪组合](DETECTION_TRACKING.md#公共-c-组合接口)。独立 BEVFusionDet 以 `CreateBEVFusionDet(config, detector)` 创建，`Infer(FrameBundle, DetectionResult)` 返回，接受模型声明的相机槽、标定与数据布局。完整调用见 [BEVFusionDet](BEVFUSION_DET.md)、[BEVFusionDet 最小示例](../examples/minimal_bevfusion_det/README.md)、[BEVFusionDet 持续推理示例](../examples/streaming_bevfusion_det/README.md)、[CenterPoint 使用指南](CENTERPOINT_VOXEL.md) 与 [最小 C++ 示例](../examples/minimal_centerpoint/README.md)。

## 8. 版本查询

~~~cpp
#include <perception/version.hpp>

const char* version = perception::GetVersion();
const char* build = perception::GetBuildInfo();
~~~

两个接口均为 noexcept，返回实际加载共享库中的只读字符串，有效至该库卸载。GetVersion 返回 SDK 版本（如 0.4.0），GetBuildInfo 返回构建时元数据。命令行可使用安装包中的 `perception-sdk-version --version`，输出源码提交、工作树状态、平台、后端和构建依赖等；查询已安装库时应核对实际加载路径。

真实算法的模型契约见 [CenterPoint](CENTERPOINT_VOXEL.md)、[BEVFusionDet](BEVFUSION_DET.md) 与 [GRAE](GRAE_3DMOT.md)。发布范围见 [验证状态](VALIDATION.md)。
