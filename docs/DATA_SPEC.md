# 公共数据标准（DATA_SPEC）

状态：v0.1.1 评审初稿（M3.1 修正）。适用于第一版 Detection、Occupancy（OCC）和 Tracking。本文定义数据语义和逻辑结构，具体 C++ 类型签名和行为见 [API_SPEC.md](API_SPEC.md) 及 [公共头文件](../include/perception) 初稿；ABI 尚未冻结。本文不声明 SDK 已实现或已通过实机验证。

关联文档：[需求](REQUIREMENTS.md) · [架构](ARCHITECTURE.md) · [路线](ROADMAP.md)。

## 1. 设计范围

- 一个 BEVFusion 多任务模型，每次推理固定返回 Detection + OCC；不提供任务开关或对外 BEV 特征。
- 独立 GRAE-3DMOT 跟踪算法，消费检测与必要帧上下文；不依赖 OCC，可使用兼容的第三方检测。
- 上游负责传感器采集、时间同步、点云拼接、去畸变、运动补偿与定位。SDK 负责模型相关预处理及感知计算。
- **统一数据表达，不统一算法决策。** 框架约束数据契约，不规定检测阈值、OCC 分类规则、轨迹有效性、关联、遮挡保留或输出筛选。
- 仅定义当前需要的强类型数据，不引入通用 Tensor 字典、消息序列化、坐标树、同步服务或通用属性系统。

```mermaid
flowchart LR
    A["Prepared point cloud + cameras"] --> B["FrameBundle"]
    B --> C["BEVFusion"]
    C --> D["DetectionResult"]
    C --> O["OccupancyResult"]
    D --> T["GRAE-3DMOT"]
    X["FrameContext"] --> T
    T --> R["TrackingResult"]
```

## 2. 基础语义

### 2.1 时间与帧标识

| 字段 | 类型（逻辑） | 约定 |
| --- | --- | --- |
| timestamp_ns | int64_t | 纳秒；外部统一时钟域，不强制 Unix epoch |
| sequence_id | uint64_t | 帧序列标识，供关联与调试，不用于计算时间间隔 |
| frame_id | string | 空间坐标系标识，不是序列号 |

上述三项构成逻辑 FrameHeader。调用者选择感知参考时刻 t0；FrameBundle 中已补偿点云及联合输出均锚定 t0。每路图像保留实际采集时间戳，不能将其无条件改写为 t0。时间差由时间戳计算，进入运动计算时以秒表达。时间戳 0 可以是合法时刻，不作为缺失标记。

同一时序实例的成功输入参考时刻必须严格递增；重复、逆序输入应拒绝且保留上次成功状态。可恢复错误不消耗时间步，允许修正后重试相同参考时刻（仍需晚于上次成功时刻），或跳过失败帧处理后续合法输入；时间间隔由实际成功时刻计算。时钟域切换或真实参考系不连续由调用者显式 Reset。不同数据流各自维护状态。重启、回放跳转或参考系不连续时，由调用方 Reset 后重新开始；不能把不连续时刻视为正常连续运动。具体同步容差由实际模型及系统要求确定。

### 2.2 坐标系

| 坐标系 | 约定 |
| --- | --- |
| Ego | 自车右手 FLU：X 前、Y 左、Z 上；原点由上游定义且同一配置期间保持一致 |
| Sensor | 传感器自身参考系，使用明确标定 |
| Camera optical | 相机光学右手系：X 右、Y 下、Z 前 |
| Odom | 连续局部固定参考系，用于跨帧计算；不需要 GPS |
| Map | 可选地图参考系，第一版不提供定位或地图服务 |

首版 BEVFusion 点云输入及 Detection、OCC、Tracking 默认在 Ego(t0) 表达。相同 frame_id 在不同时间可能代表不同空间位置；Ego(t1) 与 Ego(t2) 不能直接比较。算法可选择 Odom 或其他符合需求的内部参考系，但公共输出必须按约定转换。第三方检测如使用不同坐标约定，应先适配到约定或算法明确支持的参考系。

### 2.3 单位、基础类型与变换

位置/尺寸：m；速度：m/s；加速度：m/s²；角度：rad；角速度：rad/s；时间戳：ns；计算时间间隔：s。

位姿与刚体变换使用双精度向量和单位四元数（字段按 w, x, y, z 表达）；点云和目标几何通常用 float32。逻辑数学类型为 Vector2f、Vector3f、Vector3d、Quaterniond、RigidTransform（translation + rotation）。不公开 Eigen 类型，不自行设计数学框架。

变换命名统一为 T_target_from_source，表示 p_target = R * p_source + t。平移在 target 系表达；旋转是 source 到 target 的主动坐标映射。四元数需有限且满足单位范数（容差由实现规定），不得默默接受无效旋转。

例：T_odom_from_ego 将当前 Ego 坐标点转换至 Odom；T_ego_from_camera 将相机光学坐标点转换至同一时刻 Ego。动态变换需明确源、目标时刻；静态外参不等于跨帧运动变换。

## 3. 内存与所有权

逻辑 BufferView 包含 data（只读地址）、size_bytes、memory_type、device_id；Buffer 为持有有效存储的 RAII 结果对象。device_id 在 CUDA Device 时必须有效；Host 与 Pinned Host 的 device_id 固定为 -1。实际持有句柄及复制/移动细节见 [API_SPEC.md](API_SPEC.md)。

| MemoryType | 约定 |
| --- | --- |
| Host | 普通 CPU 内存 |
| HostPinned | CUDA 可用的页锁定 Host 内存 |
| CudaDevice | 指定 GPU 设备的内存，CPU 不直接解引用 |

- 输入是非拥有式只读 View。调用者确保地址、布局、容量正确，并在调用前完成相关 CPU/GPU 写入与同步；调用期间不得复用、修改或释放。
- 公共调用同步完成；返回后输入可安全复用，不依赖整个设备全局同步。时序算法需要保留数据时，自行管理必要副本或特征。
- 输出持有自身数据，不因下一次调用或工作区复用失效。大规模 OCC 默认 CPU，按算法支持允许选择 GPU；Detection、Tracking 默认 CPU 容器。
- 所有连续缓冲区的尺寸、偏移、步长及索引计算均须检查边界与整数溢出。不支持的内存类型、设备或布局应明确报错，不假定可访问。
- 零拷贝仅在数据兼容且同步、设备及生命周期满足时成立。暂不引入 DMA-BUF、NvBufSurface、Managed、外部内存池或公共异步接口。

## 4. 传感器输入

### 4.1 PointCloudView

首版每个 FrameBundle 只包含一份点云。多 LiDAR 的拼接、去畸变和运动补偿由上游完成；点坐标已经转换到 Ego(t0)。SDK 不再次执行点云拼接或自车运动补偿。模型若使用另一内部参考系，算法自行转换。

| 字段 | 逻辑类型 / 说明 |
| --- | --- |
| buffer | BufferView |
| point_count | size_t，点数 |
| point_stride | size_t，单点字节跨度 |
| fields | PointField 列表（name、scalar_type、offset_bytes） |
| header | FrameHeader，锚定 Ego(t0) |

第一版使用连续交错（AoS）记录，允许记录内填充。x、y、z 为必需字段，首版约定为 float32、单位 m；intensity、time、ring 等按实际模型需要。字段名采用 ASCII 小写标识符（[a-z][a-z0-9_]*），不能重复；允许任意字段顺序与记录内填充，不支持字段别名或重叠字节区间。其他字段的标量类型与偏移必须显式声明。SDK 不根据点数或 stride 猜测字段。若使用 time 字段，约定为相对 t0 的秒偏移；它只提供模型需要的时间特征，不触发再次去畸变。强度数值范围及其他可选字段语义由模型配置明确。

布局本身必须有效（point_stride > 0、必需 XYZ 字段存在、所有字段的 offset + 标量字节数不超过 point_stride，且字节区间不重叠）；对于 N > 0，缓冲区须覆盖全部 N 条记录（至少 N * point_stride 字节）。N = 0 为可表达的空点云，仍携带有效布局描述，是否可推理由算法输入要求决定。非有限点坐标的拒绝或过滤由具体算法明确，不默默当成原点。

### 4.2 ImageView

| 字段 | 逻辑类型 / 说明 |
| --- | --- |
| camera_id | string，对应标定和模型相机槽位 |
| timestamp_ns | int64_t，实际采集时刻 |
| width, height | uint32_t，像素 |
| pixel_format | 明确格式标识 |
| planes | 一个或多个 ImagePlane（BufferView + row_stride_bytes） |

相机数量及必需 ID 由模型配置决定；不依赖 vector 的排列顺序，ID 不得重复。第一版目标优先支持 RGB8、BGR8、NV12，实际格式支持情况以算法能力为准。

RGB8/BGR8 为单平面、每像素 3 个 uint8 通道；row_stride_bytes 至少为 width * 3。NV12 为 Y 平面与交错 UV 平面（UV 顺序），宽高为偶数，两平面分别给出步长和足够的缓冲区容量；若支持 NV12，ImageView.yuv_color 必须明确颜色矩阵和量化范围（首版表达 BT601/BT709、Limited/Full）。YuvColorInfo 默认初始化为 Unspecified；缺少 yuv_color 或任一属性为 Unspecified 均不能作为有效 NV12 描述，禁止猜测颜色空间。每个平面至少覆盖最后一行的有效像素；不能假定紧密行排列。

上游负责采集和同步。SDK 负责模型输入的尺寸调整、裁剪、填充、格式转换、归一化等，并同步处理模型使用的内参。第一版评审建议采用已校正的针孔图像及其对应内参；若需要直接传入畸变图像，应先明确支持的畸变模型与校正责任，不能把未校正图像按针孔几何直接使用。

### 4.3 固定标定

在创建 BEVFusion 实例时提供各相机的 Calibration，初始化后保持稳定。

| 字段 | 约定 |
| --- | --- |
| camera_id | 与 ImageView 一致 |
| image_width, image_height | 标定对应图像尺寸 |
| fx, fy, cx, cy | 针孔内参，像素单位 |
| T_ego_from_camera | 从相机光学坐标系到同一时刻 Ego 的刚体外参 |

内参必须与实际传入的图像几何一致；不能以未经调整的标定描述缩放或裁剪过的图像。上游已提供 Ego 点云，首版不要求再次提供各 LiDAR 外参。标定或安装配置改变时重新创建算法实例，不提供在线标定更新服务。

多相机的实际曝光时刻可以不同。上游应保证同步误差满足模型要求；若需要精确时序几何对齐，可提供每路图像从曝光时刻 Camera 到 Ego(t0) 的有效变换 T_ego_ref_from_camera（按 camera_id 对应）。没有该变换时，仅在满足同步容差并且算法允许使用静态外参的条件下推理；不可隐式假定车辆始终静止。允许容差及是否必须提供此变换在算法配置/能力说明中确定。

### 4.4 EgoPose 与 FrameContext

EgoPose 的逻辑字段：timestamp_ns、reference_frame_id、T_reference_from_ego。reference_frame_id 识别连续 Odom 等局部固定参考系。位姿时间必须对应感知参考时刻 t0（若外部使用高频位姿，外部先完成必要插值）。无有效位姿时用 optional 缺失表达，不使用单位变换冒充静止。

FrameContext 包含 FrameHeader、可选 EgoPose，以及按需提供的 camera_alignments（CameraAlignment 列表，按 camera_id 匹配）。BEVFusion 单帧模型不无条件依赖定位。以 Ego 检测输入进行跨帧跟踪时，若算法需要连续位姿，调用者必须提供；缺失时返回明确错误，不假设自车不动。预先对齐至稳定参考系的第三方输入须符合算法声明的输入约束。定位跳变或参考系重置由上游通知并 Reset 时序实例。

### 4.5 FrameBundle

```cpp
// 逻辑结构示意，非冻结头文件
struct FrameBundle {
    FrameContext context;
    PointCloudView point_cloud;
    std::vector<ImageView> images;
};
```

context.header 给出 t0、sequence_id 和 Ego 标识；point_cloud.header 与其保持一致。每张图像保留原始时间。固定标定不逐帧传入。缺少模型必需相机或输入不匹配应返回错误，不静默补造数据。

## 5. 类别体系

Detection 与 Tracking 使用同一 Object Classes 表，class_id 为 int32_t。OCC 使用独立 Occupancy Classes 表，标签为 uint8_t。实际类别 ID 与名称由模型配置提供，创建实例时校验，初始化后不可变；公共 API 支持查询，避免逐帧重复传输。

模型原始 ID 由算法内部映射到当前公共类别表。Detection 与 Tracking 的 ID 含义必须一致；跟踪算法可仅支持其中的子集，并明确其要求。相同 ID 在不同配置或不同类别表中不保证同义；调用者负责绑定正确的类别表，记录结果时应保留相应表或配置标识。

OCC 固定保留 0 = Free，255 = Unknown，1 至 254 = 占用语义类别。Free 是模型判断的空闲体素；Unknown 是未知或无有效语义的体素，两者不得混用。占用语义类别不等同于下游障碍物或通行决策；例如道路体素具有语义，并不自动表示不可通行。模型未提供未知空间估计时，不凭空生成可见性结论。

实际类别清单尚未确定，不在公共头文件写死 nuScenes 类别或其他数据集枚举。

## 6. 三维检测结果

### 6.1 Box3D

```cpp
struct Box3D {
    Vector3f center;
    float length;
    float width;
    float height;
    float yaw;
};
```

- 直立三维包围框，center 为几何中心而非底面中心；尺寸为正，单位 m。
- 局部 X 为长度/朝向轴，Y 为宽度轴，Z 为高度轴。yaw = 0 对应结果系 +X，绕 +Z 右手正向旋转，范围 [-pi, pi)。
- 第一版不提供目标 roll/pitch；算法负责将模型自己的中心、尺寸顺序及旋转定义转换为公共表达。位置、尺寸、yaw 应有限。

**跨参考系的几何语义（M3.1）：** 给定 source → target 的刚体变换 R、t（包含可能的 roll/pitch），中心采用完整三维变换 c_target = R * c_source + t；朝向取 h_source = (cos(yaw), sin(yaw), 0)，计算 h_target = R * h_source，再以 atan2(h_target.y, h_target.x) 得到 target XY 平面上的 yaw，归一化到 [-pi, pi)。若投影退化（XY 模长接近零，容差由具体算法说明）则此二维朝向不可表达，不允许默认为 0。

长度、宽度、高度是目标局部尺寸，不因刚体变换重新排序或缩放。若两坐标系的 +Z 不平行，则投影后保留尺寸的直立框仅是近似表达，不等于完整旋转后的框或其包络框；若要求精确三维旋转，算法应内部保存完整朝向，在最终公共输出边界才投影。平面近似是否适合模型与任务必须以真实数据验证，无法满足算法输入要求时明确拒绝，不悄悄改变几何意义。暂不为此新增公共四元数目标框或坐标树。

### 6.2 Detection 与 DetectionResult

```cpp
struct Detection {
    Box3D box;
    int32_t class_id;
    float score;
    std::optional<Vector2f> velocity;
};

struct DetectionResult {
    FrameHeader header;
    std::vector<Detection> objects;
};
```

score 为模型给出的 [0, 1] 检测分数，不保证为校准概率。velocity 表示目标相对于连续固定参考系的物理速度在当前结果坐标系 XY 轴上的分量，单位 m/s；不是目标相对自车的速度，也不是对移动 Ego 坐标直接求导。模型若只提供相对速度，必须有足够自车运动信息完成转换才可填充。缺失用 optional 表达，不填造零速度。

坐标变换只旋转物理速度向量，不加平移量或自车速度：若完整三维速度已知，先计算 v_target = R * v_source，再提取目标参考系 XY 分量。若只知道公共 Vector2f，不能在任意含 roll/pitch 的变换下无损恢复速度；在算法明确接受源 XY 平面运动假设时，才可将 (vx, vy, 0) 作为近似向量旋转后投影。此处 z=0 是近似计算假设，不代表观测到了零垂向速度。若假设不成立且无法补足信息，应保留缺失或拒绝需要该速度的输入，不能伪造零速度。尽量避免多次投影造成的信息损失。

示例：R 为绕 +Z 旋转 +pi/2，源中心 (2,1,0)、t=(10,0,0) 时目标中心为 (9,2,0)；源 yaw=0 转为 +pi/2；物理速度 (3,0) 转为 (0,3) m/s，与 t 无关。对于存在 roll/pitch 的参考系，须按前述投影与适用性约束处理。

Detection 不包含跨帧目标 ID。空 objects 是合法成功结果，不代表推理失败。阈值、NMS、目标数量及筛选由算法决定。

## 7. OccupancyResult

第一版提供类似 FlashOCC 输出形式的**稠密三维语义体素标签栅格**，不要求使用其完整网络结构。内部 tensor、logits、概率和 BEV 特征不是公共结果。

```cpp
struct OccupancyResult {
    FrameHeader header;
    Vector3f origin;
    Vector3f voxel_size;
    uint32_t size_x;
    uint32_t size_y;
    uint32_t size_z;
    Buffer labels;
};
```

| 属性 | 约定 |
| --- | --- |
| 参考系 | Ego(t0)，与 XYZ 轴对齐，不额外旋转 |
| origin | 栅格 XYZ 最小边界角点（不是首个体素中心） |
| voxel_size | XYZ 各轴体素尺寸，m，有限且大于零 |
| size_x/y/z | 各轴体素数，正整数 |
| labels | 连续 uint8_t 标签，每体素 1 字节，无额外行填充 |
| 线性布局 | [X,Y,Z]，Z 最快变化 |
| 语义 | 0 Free；1–254 占用类别；255 Unknown |

各轴索引从 0 开始且小于该轴 size。线性偏移与体素中心：

```text
index = (ix * size_y + iy) * size_z + iz
center_x = origin.x + (ix + 0.5) * voxel_size.x
center_y = origin.y + (iy + 0.5) * voxel_size.y
center_z = origin.z + (iz + 0.5) * voxel_size.z
```

偏移计算使用足够宽的无符号整数并检查溢出。栅格空间范围为各轴 [origin, origin + size * voxel_size)；栅格外没有标签，不能按 Free 处理。labels 的有效字节数必须等于 size_x * size_y * size_z。实际栅格范围、分辨率与形状由模型配置决定，通过结果描述，不在 API 写死。

示例（非模型配置）：size = (200, 200, 16)、voxel_size = (0.4, 0.4, 0.4) m，则覆盖 80 × 80 × 6.4 m，共 640000 个体素，标签占 640000 字节；index(1, 2, 3) = 3235。

首版不输出每体素置信度、完整类别概率、实例 ID、Voxel Flow 或稀疏表示。模型原始轴顺序和标签编码由算法适配。Unknown 不表示模型已经可靠识别所有不可见体素；无法判断的区域不得被调用方无条件当作已确认空闲。

## 8. 跟踪结果

```cpp
struct TrackedObject {
    uint64_t track_id;
    Box3D box;
    int32_t class_id;
    float score;
    std::optional<Vector2f> velocity;
};

struct TrackingResult {
    FrameHeader header;
    std::vector<TrackedObject> objects;
};
```

Box3D、类别与速度语义与 Detection 一致。track_id 是不透明身份标识，作用域为一个算法实例的连续运行段（创建/Reset 至下一次 Reset 或销毁）；同一运行段内不得把已终止的 ID 重新分配给不同轨迹，当前结果内不得出现重复 ID。ID 不承诺跨实例、跨 Reset 或跨设备全局唯一，也不表示真实目标的物理唯一性。score 是算法定义的跟踪分数，须为有限数值，不统一解释为存在概率或关联概率。

跟踪算法自行决定建轨、匹配、估计、遮挡保留、删除和输出哪些轨迹。当前帧没有检测时，仍可作为合法时间步交给跟踪器；具体算法决定输出为空或包含估计目标。公共结果不增加 observed、TrackAge、TrackState、is_valid 或历史轨迹字段，除非后续出现明确消费需求。算法内部运动预测不属于独立未来轨迹预测。

GRAE-3DMOT 参考实现直接使用速度、四元数、检测分数及七类编码；公共字段可选不表示每个算法都接受缺失。当前 GRAE 接入基线要求参与关联的检测具备有效速度和连续位姿；类别及四元数适配、实际模型特征等价性尚待真实权重和参考数据验证，不以伪造零速度填补。ID 分配及状态边界须满足公共身份语义，而非规定算法输出筛选策略。源码核对与验证条件见 [API_SPEC.md 第 10 节](API_SPEC.md#10-真实模型接入契约与冻结条件)。

## 9. 联合结果和调用边界

```cpp
struct BEVFusionResult {
    DetectionResult detection;
    OccupancyResult occupancy;
};
```

联合推理固定同时返回两个结果；二者的 header 与输入 FrameBundle 的参考时刻、序列号、Ego 坐标标识一致。每个结果持有自身数据，可以独立消费。成功表示两项数据均符合契约；Detection 可以为空，OCC 仍须具有合法栅格。任一项失败则本次联合输出整体不可用，不提供部分成功。调用者不得把失败当成无目标或 Free 空间，也不得把之前成功的结果误认为本次结果。

GRAE-3DMOT 消费 DetectionResult 和对应 FrameContext，输出同一参考时刻的 TrackingResult。检测与上下文的时间、坐标和类别契约必须匹配；OCC 不作为当前跟踪输入。算法可以拒绝不满足实际输入要求的第三方检测。具体错误处理、重置、返回值与配置函数见 [API_SPEC.md](API_SPEC.md)。

## 10. 评审与待验证

本稿已覆盖当前 P0 数据契约，可用于上下游接口评审，不代表冻结 ABI。仍需验证：

| 项目 | 待确定或验证内容 |
| --- | --- |
| 输入 | 实际相机 ID、尺寸、像素格式、校正责任、时钟域、同步容差、点云可选字段和强度编码 |
| 标定/位姿 | Ego 原点、上游提供的参考系标识、动态变换与定位重置机制 |
| 类别 | 实际 Object/OCC 类别表及两算法的映射、GRAE 支持子集 |
| OCC | 模型实际范围、分辨率、轴排列、标签映射及 Unknown 能力 |
| 算法 | BEVFusion 与 GRAE 模型输入约束、速度语义、坐标转换、ID 生命周期 |
| 工程 | C++ 类型、Buffer 生命周期、Status、线程约定、编译及双平台契约测试 |

M3.1 CPU Mock 已验证正常帧、空检测、点云字段边界、非对称 OCC 全体素索引及物理中心、类别映射、可恢复错误与重试、Reset、Buffer 生命期等基础契约。实际坐标变换、四元数/速度特征等价性、真实模型、GPU、真实语义类别及双平台运行尚未验证。Mock 限制与模型接入门槛见 [API_SPEC.md](API_SPEC.md)，不预先建设通用框架。
