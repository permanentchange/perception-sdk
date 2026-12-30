# 公共数据标准

声明见 `include/perception/types/`。本文定义公共数据表达，不保证每种算法支持所有格式；实际模型约束见各算法文档。Occupancy 及 Detection+Occupancy 为预留接口，当前没有真实 OCC 后端。

## 1. 时间、参考系与基础几何

`FrameHeader`：`int64_t timestamp_ns`（ns）、`uint64_t sequence_id`（关联/调试，不用于时间差）、`string frame_id`（空间标识）。时钟域由上游统一，不强制 Unix，零时刻合法。不同数据流不得混用时序实例。帧间隔以实际成功时间戳计算；坏帧不自动消耗时间步。

Ego 为右手 FLU，X前/Y左/Z上，原点由上游定义且配置期间不变。Camera optical 为 X右/Y下/Z前。Odom 为连续局部固定参考系；Map 为可选全局参考系。相同 Ego 标识在不同时刻不是同一个固定参考位置。

位置/尺寸 m，速度 m/s，角度 rad。位姿双精度、四元数字段 wxyz 且单位范数；目标和点云一般 Float32。变换命名 `T_target_from_source`，含义 `p_target=R*p_source+t`，平移在 target 系表达。静态外参不等于帧间运动。

`Box3D` 为几何中心、length/width/height、yaw 的直立框。尺寸为正；局部 X为长度朝向轴；yaw 从参考系+X绕+Z右手旋转，范围[-π,π)。跨系中心做完整三维变换，朝向 `(cos(yaw),sin(yaw),0)` 旋转后投影到目标XY，用 atan2 求 yaw。退化投影不得伪造零朝向。若两系Z不平行，保留局部尺寸的直立框是近似，不是完整旋转框或其包络框；算法须明确适用性并用真实数据验证。

Detection/Tracking 的可选 `Vector2f velocity` 是相对连续固定参考系的物理速度在结果XY轴上的分量，不是移动Ego位置的导数。转换物理速度只旋转，不加平移。缺少三维速度时，`(vx,vy,0)` 仅可在算法明确接受源平面运动假设时使用；它不是已测得的垂向零速度。信息不足时保留缺失或拒绝需要速度的输入。CenterPoint 本后端只接受模型到Ego的静态平移+Yaw，不近似处理安装Roll/Pitch。

## 2. 内存

`BufferView` 包含只读地址、字节数、MemoryType 和 device_id。Host/HostPinned 使用 device_id=-1；CudaDevice 必须对应实际 GPU。未知内存类型、跨设备或不支持布局明确拒绝。地址与分配的真实性由调用方负责，SDK 验证描述和可检查的设备信息，不可能验证任意 C++ 指针。

输入只借用，调用前生产端必须同步，期间不得修改、释放或复用。正常/可恢复返回后不再访问。设备级致命故障不保证正常 GPU 访问和清理，应停止消费本次输出并按 API_SPEC 恢复。

`Buffer` 用 shared_ptr 持有不可变结果存储，复制共享字节；view 不延长生命期。Detection/Tracking vector 为值语义。输出不因后续调用/Reset/实例销毁失效。GPU 结果和 SDK 动态库需保持至消费者全部完成；异步消费方负责持有结果。默认构造结果不代表有效结果。

## 3. 点云

上游负责点云拼接、去畸变与运动补偿。CenterPointVoxel 使用 Ego(t0) 点云；BEVFusionDet 的点云须位于配置的 `point_cloud_frame_id`（默认 lidar），其 Context 位于 `ego_frame_id`。`PointCloudView` 包含 BufferView、point_count、point_stride、fields、FrameHeader。连续交错 AoS、允许填充和字段重排。字段为 name/scalar_type/offset_bytes；ASCII小写标识符 `[a-z][a-z0-9_]*`，名称唯一，字节区间不重叠。

BEVFusionDet 的两个 frame ID 是非空坐标标识，不固定为 lidar/ego；修改名称不转换数值。输入 XYZ 必须符合模型训练坐标约定；`T_ego_from_point_cloud` 描述输入点云坐标到 Ego 的平移与 Yaw，用于相机几何及检测输出转换，不会预先作用于模型输入点云。点云已在 Ego 时，填写相同名称和单位变换。

XYZ 必需且为 Float32/m。Intensity、Time、Ring、has_intensity 等由模型明确要求，不根据通道数猜测。若使用 time，表示相对 t0 的秒偏移，不触发再次补偿。不同模型的强度范围及预处理约定必须单独确认。

stride>0，字段不越界；即使点数为0也提供有效布局。非空缓冲区至少覆盖 `point_count*point_stride`，乘法检查溢出。超出模型接受点数默认拒绝，不能静默截断。非有限值如何处理属于算法明确的预处理策略。

CenterPoint 根据 manifest 的模型字段顺序打包，只有显式声明 default 的缺失非XYZ字段才允许补值。连续 Float32且无需坐标转换时使用直接路径；其他支持布局在CPU/GPU各自重排。原始文件读取和PCD/BIN整理属于应用工具，不属于核心API；直接读取 Recording 不改变 SDK 的字段、坐标、同步和缓冲区要求。

## 4. 图像、标定与上下文

ImageView：camera_id、实际采集 timestamp_ns、width/height、pixel_format、planes、可选 yuv_color。每个 ImagePlane 是 BufferView+row_stride_bytes。RGB8/BGR8 为三通道单平面；NV12 为Y和UV两个平面、偶数宽高。容量覆盖最后一行有效字节，不假定紧密排列。

NV12 必须明确 BT601/BT709 和 Limited/Full；YuvColorInfo 默认 Unspecified，不作为有效颜色描述。是否支持由具体算法决定，Mock 仅支持 RGB8/BGR8。

CameraCalibration 在创建使用该数据类型的融合检测器时提供：camera_id、校准图像尺寸、fx/fy/cx/cy、T_ego_from_camera。标定描述矫正针孔几何，内参与矫正图像尺寸必须一致。BEVFusionDet 使用专属每相机配置，原始 OpenCV fisheye K/D 与实际尺寸在 source 中指定，逻辑矫正（显式 K′ 或 balance/fov_scale）、Crop、Resize、Normalize 在 preprocessing 中指定，SDK 直接融合采样。其他畸变格式不静默当作针孔。标定改变须重新创建实例。

FrameContext 包含 FrameHeader、可选 EgoPose、camera_alignments。EgoPose 为参考时刻的 T_reference_from_ego 与 reference_frame_id；缺失不用单位变换冒充静止。CameraAlignment 按 camera_id 提供 T_ego_ref_from_camera（图像曝光时的光学坐标 → Context 参考时刻 Ego）。BEVFusionDet 当前拒绝非空 camera_alignments，必须在上游准备处于容差内的同步输入及静态标定。上游负责同步/插值/定位，SDK不提供位姿服务。

FrameBundle 由 Context、一份点云和多路图像构成；Context 和点云 Header 使用各自真实 frame_id 与 timestamp_ns；图像以 camera_id 标识并保留实际曝光 timestamp_ns。允许点云模型参考系不同于输出 Ego，具体限制由算法配置定义。CenterPoint 的 ILidarDetector 只接受 PointCloudView，不要求构造FrameBundle。

## 5. 类别

Object Classes 用完整有符号 int32_t ID（包括负数），Detection与绑定该类别表的Tracker保持语义一致；ID不必连续，不能直接作为网络one-hot索引。OCC独立类别表，用uint8_t标签。实际表从实例查询、初始化后不变，不逐帧重复传输；保存结果时保存对应配置/类别表身份。不同表中的相同ID不保证同义。

OCC：0=Free，255=Unknown，1..254=占用语义类别。Unknown不是Free；栅格外无数据不代表Free；语义占用也不直接等于不可通行。模型不具有可见性/未知估计能力时不得伪造此能力。

CenterPoint 内部分清 Task-local→模型global→公共ID。NMS分组、逐类阈值按模型ID定义，之后才映射到公共ID；映射null表示不对外输出。被过滤的模型类仍可能按配置参与前面的NMS，不能擅自移动处理顺序。BEVFusionDet 输出 manifest 中模型类别索引；GRAE 按已绑定输入业务类别映射到模型索引，输出保留业务 ID。

## 6. Detection、Occupancy、Tracking

Detection 为 Box3D、class_id、score、optional<Vector2f> velocity；score在[0,1]但不是校准概率。DetectionResult 为header+objects，不包含跨帧ID。空对象数组是合法成功结果，失败仍须看Status。

OccupancyResult 为header、origin、voxel_size、size_x/y/z、拥有式Buffer labels。稠密uint8、XYZ轴对齐、Z最快、无行填充，字节数恰为X*Y*Z。origin是最小边界，不是首体素中心：
```
index = (ix * size_y + iy) * size_z + iz
center = origin + (index_xyz + 0.5) * voxel_size
```
各轴范围为 `[origin, origin+size*voxel_size)`，尺寸与分辨率为正且有限。范围由模型确定。公共类型不包含 logits、置信度、flow 或实例 ID。

TrackedObject 为track_id、Box3D、class_id、score、可选velocity。ID作用域为单实例一次创建/Reset之后的连续运行段，同段内不复用给不同轨迹、不在同帧重复；不保证跨Reset/设备唯一。score由算法定义且有限，不统一解释为概率。输出哪些轨迹、保留/删除/关联完全由算法决定。公共类型不暴露 observed、内部 age 或滤波状态。

TrackingResult 包含当前 header、objects 和按时间递增的 history。每个 TrackingSnapshot 保存其原始 FrameHeader、EgoPose 和完整 TrackedObject 数组，没有递归 history。GRAE/GRAEKF 的 history.duration_sec 默认 6；时刻 t 的窗口为 `[t-duration,t)`，当前帧位于 objects。使用真实成功时间戳，不插值、不补帧；成功空帧也留存，已消失 ID 的旧快照在窗口内保留。每个快照属于它自己的 Ego(t_i)，使用其 EgoPose 转换后才能和当前帧叠加。此输出缓存独立于关联历史容量、轨迹删除及漏检规则；失败不推进，成功 Reset 清空。

GRAEKF 沿用 TrackingResult，发布 KF 后验中心 XY 和物理速度；Z/朝向/尺寸为最近匹配观测。默认新轨迹速度未知，第二次真实匹配校正后才发布估计；可选原始检测速度观测允许首帧初始化。历史保存当时发布的滤波结果，不回写旧快照。内部 KF 协方差不进入公共数据类型，详见 [GRAEKF](GRAE_KF.md)。

## 7. 联合输出

`DetectionTrackingResult` 包含 `detection`（DetectionResult）和 `tracking`（TrackingResult），用于 CenterPointGRAETracker、BEVFusionDetGRAETracker。两个 Header 均等于当前 FrameContext Header，结果位于当前 Ego；检测保留检测器全部输出类别，跟踪只输出 GRAE 支持类别，二者对象数量和分数不要求一致。任一阶段失败均保留调用前的整个结果，不能单独发布本次检测作为联合成功。历史、速度、ID 和空帧行为沿用 GRAE。

`PredictionResult` 包含当前基准 FrameHeader 和 ObjectPrediction 数组；每项为 track_id 与 TrajectoryPoint 数组，采样点为绝对 timestamp_ns 和双精度 Vector3d position。预测坐标统一固定在基准帧 Ego(t)，不表示未来自车坐标，也不预测自车运动。CV 仅接受源平面运动假设：XY 为 p0+v*dt，Z 保持当前值。使用当前原生跟踪速度，未知速度保留该 ID、points 为空；已知零速度生成静止采样点。当前 history 不作为 CV 输入，不含 t0 点。时间步 round(1e9/rate_hz) 纳秒、时域 round(horizon_sec*1e9) 纳秒，取不超过时域的完整步数；默认 +0.1 至 +6 秒共 60 点。horizon_sec=0 关闭未来采样；非有限值、非正频率、零纳秒步长、正时域无采样或时间溢出明确拒绝。

`DetectionTrackingPredictionResult` 包含 detection、tracking、prediction，三个基准 Header 相同；只在整条链路成功时发布。旧 DetectionTrackingResult 只含检测和带历史的跟踪，不隐式计算未来。

BEVFusionResult 包含 DetectionResult 和 OccupancyResult。两项header与FrameBundle参考时刻/序列号/Ego标识一致。每次固定同时输出，任一失败整次不可用，不能发布部分成功。空Detection不代表OCC失败。

CenterPoint 输出 Header 等于点云 Header；BEVFusionDet 输出 Header 等于 Context Header；GRAE 输入 Detection 与 Context Header 须一致，输出位于当前 Ego。Tracking 不依赖 OCC；SDK 不自动切换检测器。更换类别绑定或真正改变参考系时按API重建/Reset。

具体约束见 [CenterPoint](CENTERPOINT_VOXEL.md)、[BEVFusionDet](BEVFUSION_DET.md)、[GRAE](GRAE_3DMOT.md)，实测范围见 [验证记录](VALIDATION.md)。
