# 架构设计

**统一数据表达，不统一算法决策。** Perception SDK 是 C++17 原生推理库，不是训练框架、通用计算图执行器或应用调度框架。

## 分层与依赖

~~~text
应用：采集 / 同步 / 坐标准备 / 算法组合 / 发布 / 故障恢复
    ↓ 公共 API（include/perception/）
libperception.so
    ├── CenterPointVoxel   ILidarDetector : PointCloudView → DetectionResult
    ├── BEVFusionDet       IBEVFusionDet : FrameBundle → DetectionResult
    ├── GRAE-3DMOT         ITracker : DetectionResult + FrameContext → TrackingResult
    ├── GRAEKFTracker      IGRAEKFTracker : GRAE 关联 + XY Kalman，独立状态
    ├── CVPredictor        ICVPredictor : TrackingResult → PredictionResult（CPU）
    ├── CenterPointGRAETrackerCVPredictor / BEVFusionDetGRAETrackerCVPredictor
    │                     → DetectionTrackingPredictionResult
    ├── CenterPointGRAETracker : PointCloudView + FrameContext → DetectionTrackingResult
    ├── BEVFusionDetGRAETracker : FrameBundle → DetectionTrackingResult
    └── BEVFusion          IBEVFusion : Detection + Occupancy（未实现真实后端）
              ↓ 各算法独立的私有实现
    src/common/             CUDA 资源与错误处理
    src/ops/cuda/           通用 Scan / 稳定 Compact 索引
    src/ops/camera/         相机矫正几何
              ↓
    CUDA / TensorRT / libspconv（按后端选用）
~~~

| 层 | 职责与约束 |
|---|---|
| 公共 API | 工厂、强类型配置、输入 View、拥有式结果、Status、Profiling；不暴露 GPU 厂商头文件或内部模型类型 |
| `src/algorithms/` | 模型契约、资源生命周期、预处理、推理、后处理及状态管理；算法间禁止引用私有实现 |
| `src/composition/` | 固定检测跟踪组合及其 CV 预测组合，通过公共工厂和接口持有子实例、提交联合结果；不引用后端私有实现 |
| `src/models/grae/` | 经明确授权的 GRAE 家族模型契约、几何、特征、运行时与求解机制；不持有 Tracker 状态或关联策略 |
| 私有基础设施 | `src/common/cuda.hpp` 管理设备作用域、缓冲区和错误；`src/ops/` 复用无模型语义的 CUDA 操作与相机几何，不导出 ABI |
| `tools/` | 按算法分目录的离线 Engine 构建、输入准备和参考验证；共享工具保留在根目录 |
| `examples/` | 通过公共 API 接入、组合和测量；文件读取、序列组织及 JSON 输出不属于 SDK |
| `tests/` | 公共契约、CPU 模块、GPU 算子、安装消费者与真实链路验证；不是生产运行依赖 |

不为假设中的模型新增公共引擎、配置字典、全局调度器或自动算法切换。复用必须有实际使用方，且不得混合算法语义。

## 模型资产边界

~~~text
训练环境：训练配置 + checkpoint
    → 模型专用导出：ONNX / 模型契约 / 可选参考数据
    → 目标平台离线工具：TensorRT Engine + 稀疏 ONNX + 完整算法配置
    → 创建实例：加载模型、核对端口和布局、准备资源
    → Infer / Update：仅执行已加载的模型
~~~

模型固有参数与部署/调参字段按算法契约分组保存在同一份 schema-2 配置中。独立算法使用 model/runtime 及自身参数模块；固定组合直接内嵌 detector/tracker/predictor，不引用其他配置文件。Engine 需要匹配目标 GPU、CUDA 和 TensorRT。运行库不下载、导出、转换或重建模型，不依赖 Python 或训练仓库。

- CenterPointVoxel：schema-2 单文件的 model/runtime/postprocess，稀疏 ONNX + Head Engine。
- BEVFusionDet：只接受 schema-2、kind=bevfusion_det 配置，其 model 声明 deployment_format_version=2；源 `export.yaml` 由离线工具构建部署资产，`model_spec` 声明相机、类别、网格、采样轴、容量、Query 和解码语义。只支持已实现的算法族，不是任意 BEVFusion 模型执行器。
- GRAE-3DMOT：单文件部署配置的 model 声明固定类别/维度及 Spatial/Temporal Engine Profile，其他分组声明设备、业务类别映射和输出历史/关联/生命周期参数。

公共模型配置为算法专属的标准库值类型；组合配置加载通过公共子模块加载器，不引用后端私有实现。配置及迁移见 [CONFIGURATION](CONFIGURATION.md)。

资产准备入口和兼容性见 [CenterPoint](CENTERPOINT_VOXEL.md)、[BEVFusionDet](BEVFUSION_DET.md)、[GRAE](GRAE_3DMOT.md) 与 [离线工具](TENSORRT_TOOLS.md)。

## 算法内部

| 后端 | 数据流与实现边界 |
|---|---|
| CenterPointVoxel | CUDA 体素化/VFE → libspconv FP16 → TensorRT Head → GPU Decode/Top-K → CPU 分组 NMS/映射 → Ego |
| BEVFusionDet | CUDA VFE/稀疏容量检查；融合图像预处理与 Sparse Depth → Camera/BEV Pooling 和 LiDAR SparseEncoder 双分支 → TensorRT BEV Features → CPU Top-Q → TensorRT Query Decoder → CPU Decode |
| CVPredictor | CPU 固定当前 Ego 基准下的 XY 恒速外推；无模型、无跨帧状态 |
| GRAE-3DMOT | Geometry → Features → Spatial/Temporal TensorRT → Association/Assignment → TrackManager 候选状态 → Ego 输出与事务提交 |
| GRAEKFTracker | Geometry → KF 先验 → GRAE Features/Spatial/Temporal → 独立关联 → KF 后验 → Ego 输出与事务提交 |

BEVFusionDet 按模型拓扑静态推导稀疏占用上界；动态容量走 GPU 精确检查（直接 VFE lineage）或完整 CPU 精确传播（复杂拓扑/超预算）。图像预处理、Camera/LiDAR 分支与融合使用实例私有 Stream/Event；静态几何、最终融合采样与 Pooling 计划按实例缓存。执行细节见 [BEVFusionDet](BEVFUSION_DET.md#6-执行路径与容量)。

GRAE 的 Geometry/Features/Association/TrackManager 与 GPU Runtime 分离。Pipeline 持有只读类别映射，组织一次几何转换、推理和候选状态；Tracker 通过公共接口发布结果。完成容量、姿态及公共输出检查后才提交时间、历史、ID。独立检测器不持有 Tracker；固定组合实例独占检测器和 Tracker，并以检测器实际类别表绑定跟踪配置。

CVPredictor 独立实现于 src/algorithms/cv_predictor，通过自己的配置、工厂、构建和安装组件交付。预测组合持有现有检测跟踪公共组合及 ICVPredictor；跟踪前预留未来输出，提交后无分配计算并一次发布。完整历史是公共输出快照缓存，真实/Mock 共用无算法决策的拥有式缓存机制，不改变匹配或删除策略。应用仍负责输入、序列、保存和可视化，不新增通用调度框架。

GRAEKF 是独立 Tracker，借鉴 kalman-cpp 源码并在 SDK 内维护固定尺寸 XY/速度 KF。每帧先预测再关联，匹配后校正；状态与协方差、Feature、ID 和完整历史一并提交。原 GRAE 与 GRAEKF 独立维护关联与生命周期，通过经授权的模型家族层共享固定模型组件，不互相包含私有实现。四种检测/GRAEKF/可选 CV 固定组合仍只跨公共接口调用。来源、参数与行为见 [GRAEKF](GRAE_KF.md)。

## 生命周期与数据

- GPU 实例独立持有设备、Stream、Context 和工作区；CVPredictor 仅使用 CPU。同一实例串行调用，跨实例并行须验证第三方库行为；不使用全局 GPU Reset。
- 输入只借用，调用前就绪且返回前保持有效、不可变。成功返回同步完成，结果拥有存储；失败保留旧输出，调用者不得发布为当前帧。
- Tracker 状态仅在成功时推进；Reset 开始新生命周期。不可恢复执行状态要求重建，DeviceLost 由宿主处理。
- Recording 工具可直接索引原始 PCD/JPEG/PNG 并保存轻量输入描述；C++ 应用负责文件解码与 View 存活期，SDK 不读取数据集。
- 上游负责标定、时间同步和运动补偿；BEVFusionDet 可按部署配置对原始鱼眼图像执行输入去畸变，其他算法不隐式依赖相机处理。SDK 提供 CenterPoint + GRAE、BEVFusionDet + GRAE 及其各自带 CV 预测的固定组合；应用负责输入、序列边界和调度，也可继续分别使用独立接口。固定组合不提供通用计算图或自动算法选择。

完整行为和数据契约见 [API](API_SPEC.md) 与 [DATA](DATA_SPEC.md)。

## 构建与验证

真实后端地位平等，按需独立或组合构建、普通安装和 DEB 打包；Mock/no-backend 与真实执行隔离，缺失后端返回 NotSupported。依赖随启用的算法选择：GRAEKF-only 需要 Eigen3、CUDA Runtime、TensorRT 和 yaml-cpp，不需要检测器；GRAE-only 不需要 NVCC、libspconv/Protobuf 或 nvinfer_plugin；CV-only 仅需 C++ 和 yaml-cpp，不发现或链接 CUDA/TensorRT。生产构建关闭测试和示例，不构建 probe/reference 或未使用的算法 core。安装包仅交付公共头文件、库、CMake 配置、版本查询及实际所需第三方运行资产。

[构建](BUILD_AND_RUN.md) 定义依赖与选项，[打包](PACKAGING.md) 定义交付方式，[验证状态](VALIDATION.md) 记录实测范围。编译、模块正确性、真实输入、安装、标注精度、性能及长时稳定性分别验收。
