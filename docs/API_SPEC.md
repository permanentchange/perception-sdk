# 公共 C++ API（API_SPEC）

状态：v0.1.1 评审初稿（M3.1）。公共函数签名保持不变，YUV 枚举增加显式未指定值，修正 Tracking 错误恢复；仅供测试的 CPU Mock 已通过本地构建、扩展测试和独立消费者验证。第 1–8 节为目标接口契约，第 9 节说明 Mock 限制，第 10 节说明真实模型接入门槛；真实算法、YAML 加载、GPU 或双平台验证尚未完成，公共接口尚未正式冻结。

相关：[DATA_SPEC.md](DATA_SPEC.md) 定义数据语义；[ARCHITECTURE.md](ARCHITECTURE.md) 定义总体架构；[ROADMAP.md](ROADMAP.md) 定义交付流程。

## 1. 接口范围与依赖

首版仅提供两个执行入口：BEVFusion 固定联合输出 Detection + OCC，GRAE-3DMOT 独立输出 Tracking。外部负责调度；三个任务结果独立消费。统一数据表达，不统一算法决策。暂不创建独立 Detector/OCC 执行接口、万能 PerceptionResult、通用算法基类、Registry 或动态插件。

C++17，命名空间 perception。所有公共头文件仅依赖 C++ 标准库和 SDK 自身头文件，不要求包含 CUDA、TensorRT、OpenCV、Eigen 等头文件。

| 头文件（include/perception/） | 职责 |
| --- | --- |
| status.hpp | Status 与 ErrorCode |
| types/geometry.hpp | 几何、帧标识、位姿、Box3D |
| types/buffer.hpp | BufferView 与 Buffer |
| types/sensor.hpp | 传感器、标定、FrameContext、FrameBundle |
| types/results.hpp | 类别表、三类结果和 BEVFusionResult |
| bevfusion.hpp | BEVFusion 配置、创建与联合推理 |
| tracker.hpp | 通用跟踪任务接口 |
| grae_3dmot.hpp | GRAE-3DMOT 配置与创建 |

公共签名以 [include/perception](../include/perception) 为准，数据含义以 DATA_SPEC 为准，行为约束以本文为准。修改应同步更新三者。当前为源代码评审基线，不承诺跨工具链或版本 ABI 兼容。

## 2. 创建与配置

```cpp
Status LoadBEVFusionConfig(const std::string& yaml_path,
                           BEVFusionConfig& config);
Status CreateBEVFusion(const BEVFusionConfig& config,
                       std::unique_ptr<IBEVFusion>& instance);

Status LoadGRAETrackerConfig(const std::string& yaml_path,
                             GRAETrackerConfig& config);
Status CreateGRAETracker(const GRAETrackerConfig& config,
                         std::unique_ptr<ITracker>& instance);
```

外部通过调用具体创建函数选择算法，不通过 YAML 字符串选择算法。创建返回成功后 instance 非空且已可执行；配置加载/创建失败时保留原输出参数不变。调用者持有 unique_ptr，释放即销毁实例；无额外 Init/Start/Stop/Release 状态机。

### 2.1 强类型配置

| 配置 | 字段 | 说明 |
| --- | --- | --- |
| 两者 | model_config_path | 所需模型包 manifest（YAML）路径，必填 |
| 两者 | device_id | CUDA 设备，默认 0 |
| 两者 | ego_frame_id | Ego 坐标标识，默认 ego，不得为空 |
| BEVFusion | occupancy_memory_type | 默认 Host，按实现能力支持其他已定义内存类型 |
| BEVFusion | cameras | 创建时提供固定相机标定 |
| GRAE | object_classes | 当前检测数据使用的完整类别表，创建前由调用者明确绑定 |

Load*Config 读取部署 YAML 为强类型配置；也允许调用者直接构造配置，不需要额外部署 YAML。模型包 manifest 独立描述模型文件、训练/导出绑定参数及算法特定参数；不将尚未确定的网络参数或阈值提前写进公共结构，也不开发通用配置对象。模型包格式待真实算法确定。配置文件中的相对 model_config_path 以部署 YAML 所在目录解析；直接构造时相对路径以进程工作目录解析。manifest 引用的模型文件相对于 manifest 所在目录解析。

**模型固有属性与部署参数分离。** 模型包 manifest 是模型文件、版本/校验标识、输入输出 tensor 规格、训练绑定预处理、类别映射、OCC 网格定义等固有属性的来源；不能通过运行参数任意修改这些属性。设备 ID、输出内存位置、安装标定及算法明确支持的阈值（如检测 score/NMS、跟踪参数）属于部署运行参数。现阶段只公开表中已确认的强类型字段；模型包可提供算法默认值，实际需要外部覆盖的参数再经评审加入具体配置。禁止用任意键值字典或通用反射机制代替强类型配置，也不预先规定尚未得到真实模型验证的 manifest schema。

创建时验证标定、类别映射、模型与设备兼容性等；不支持请求的输出内存类型时返回错误，不静默降级。初始化完成后实例配置不再由调用者修改。模型和标定变化重新创建实例。GRAE 可以从 BEVFusion 的 object_classes() 拷贝类别表，也可使用第三方检测类别表；表与算法模型映射必须兼容。

## 3. 推理与跟踪

### 3.1 BEVFusion

```cpp
Status IBEVFusion::Infer(const FrameBundle& frame,
                         BEVFusionResult& result);
```

一次调用固定产生两个有效结果，二者使用输入感知参考时刻及 Ego 坐标系。Detection 允许为空，OCC 必须是符合 DATA_SPEC 的完整稠密栅格。任一项失败，返回错误，result 保留调用前的值；不返回部分成功。外部必须检查本次 Status，不能把保留的旧结果用于本帧。无任务开关，也不返回中间 BEV 特征。

首版接口按单帧联合模型设计，未提供 BEVFusion 的 Reset；后续若确认模型需要跨帧状态，再评审相应生命周期，不提前设计。常规失败后可按错误原因修正输入并重试；InvalidState 表示应销毁并重新创建实例。

### 3.2 独立 Tracking

```cpp
Status ITracker::Update(const DetectionResult& detections,
                        const FrameContext& context,
                        TrackingResult& result);
Status ITracker::Reset();
```

Update 消费当前帧检测与对应上下文，不依赖 OCC 或 BEVFusion 对象。当前 GRAE 创建配置以 Ego 检测为首版输入；要求有效、连续的自车位姿以支持跨帧坐标对齐。第三方检测需满足相同数据及算法输入要求，不强制来源于 BEVFusion。其他跟踪器可声明不同输入要求，不将 GRAE 特定要求写成统一算法策略。

- 检测 header 与 context.header 必须匹配；同一连续运行段内成功接受的时间戳严格递增，参考系保持连续。
- 空检测数组是正常时间步，不应跳过 Update。输出哪些轨迹、输出是否为空、分数、轨迹状态和关联规则全部由具体算法决定。
- 成功后提交该帧状态与 result；任何失败保留调用前的 result。输入校验失败（如 header 不匹配、缺少位姿、重复/逆序时刻、未知类别）返回 InvalidArgument 或适当的格式错误，必须保留最近成功的跟踪状态、时间戳及 ID 分配状态，不进入下一时间步。
- Update 返回非 Ok 且非 InvalidState 的错误表示实例仍可继续使用（内部状态必须保持最近一次成功状态或已安全回滚，未消耗失败时间步）。调用者可修正后重试同一合法时刻，或跳过失败帧后处理更晚的输入；算法自行根据实际时间差处理间隔。若计算失败后无法确保状态一致，必须返回 InvalidState，并在 message 中保留根因信息；实例后续 Update 持续返回 InvalidState，直到成功 Reset 或重建。框架不强制算法采用某种回滚实现。
- 参考系 ID 不匹配的输入可以拒绝并保留历史；真实的定位跳变、时间源切换或数据流重启不是普通坏帧，调用方必须先 Reset。
- Reset 清除时序历史、关联状态和 ID 作用域，保留模型、配置、类别表、工作资源。定位跳变、时钟回放跳转、数据流切换均由调用者显式 Reset。Reset 失败时销毁并重新创建实例。
- 同一连续运行段内 track_id 不复用给不同轨迹；不同实例、Reset 后不保证 ID 唯一。该身份契约不干涉算法轨迹有效性或保留规则。

## 4. 初始化后的元数据查询

| 方法 | 说明 |
| --- | --- |
| IBEVFusion::object_classes() | 完整 Detection 类别表 |
| IBEVFusion::occupancy_classes() | OCC 类别表，含保留 Free=0、Unknown=255 |
| IBEVFusion::required_camera_ids() | 模型要求的相机 ID，按模型输入槽位顺序 |
| ITracker::object_classes() | 与创建时绑定的 Detection 类别表一致 |
| ITracker::supported_class_ids() | 该跟踪算法支持的 Object 类别 ID 子集 |

返回 const 引用，实例有效期间元数据不可变；若需要在销毁实例后使用，调用者应拷贝。相机输入按 ID 匹配，不要求 FrameBundle.images 与槽位顺序相同。类别表 ID 和名称应唯一且名称非空；Object ID 为 int32_t，可非连续、不可直接作为网络 one-hot 下标。模型映射按明确配置的语义绑定而非依赖 ID 数值或表顺序；OCC 仅允许 uint8 范围 ID，保留类别语义不得重新定义。跟踪器不支持的合法类别不参与跟踪，未知类别 ID 或映射冲突属于输入/配置错误。

不设计通用 Capabilities 或反射系统。算法具体必需字段、格式与同步容差由模型包和实现说明明确；创建或推理时验证。

## 5. 数据输入及内存行为

数据布局、单位、语义与坐标遵循 DATA_SPEC。首版建议校正针孔图像；ImageView 的 NV12 输入必须明确 yuv_color（BT601/BT709、Limited/Full）；YuvColorInfo 默认 Unspecified（不可用于有效 NV12 描述），不得隐式猜测颜色空间。是否实际支持由算法决定。CameraAlignment 的源时刻取同一 camera_id 的 ImageView.timestamp_ns，目标时刻取 FrameContext.header.timestamp_ns，不需要另建变换服务。

BufferView 不持有数据；Host/HostPinned 的 device_id 固定 -1，CudaDevice 指向明确 GPU。调用者须保证 CPU/GPU 输入在调用前完成生产操作并就绪，调用过程中不修改、不复用、不释放；所有方法同步返回后可复用。即使执行失败也不得遗留对借用输入的访问。

Buffer 使用 std::shared_ptr<const void> 持有结果内存，view() 提供只读描述。构造非空 Buffer 的生产者须提供真实且足够大的拥有式存储和与分配匹配的释放机制，不能以无所有权指针冒充结果。复制 Buffer 共享不可变字节，不复制大块 OCC 数据；移动后源 Buffer.view() 为空。Detection/Tracking 的 vector 采用普通值语义。默认构造结果只是待填充对象，不代表有效结果。

```cpp
const BufferView view = result.occupancy.labels.view();
// 仅 Host/HostPinned 可以直接在 CPU 读取。
// CudaDevice 必须通过正确设备上的 CUDA 操作访问。
```

已成功发布的结果不会因后续调用、Reset 或算法实例销毁而失效。最后一个 Buffer 所有者释放时才回收内存；GPU 释放器必须处理正确设备。调用者须保持 CUDA 运行环境和 SDK 动态库有效，直到相关结果和实例全部释放。若另起 GPU 异步消费操作，消费者自行保持结果生命期直到该操作完成。公开的 View 不延长所有权。

## 6. 错误处理

| ErrorCode | 含义 |
| --- | --- |
| Ok | 操作成功 |
| InvalidArgument | 参数、时间戳、坐标、类别或输入内容不满足契约 |
| InvalidConfig | 配置、标定或模型参数不合法 |
| UnsupportedFormat | 当前算法不支持的布局、像素/内存格式等 |
| ModelLoadFailed | 模型文件读取、反序列化等失败 |
| OutOfMemory | 内存资源不足 |
| CudaError | CUDA 操作失败 |
| InferenceFailed | 算法计算或神经网络执行失败 |
| InvalidState | 实例无法保证后续执行状态，必须 Reset（支持时）或重建；Tracking 恢复要求见 §3.2 |
| InternalError | 其他内部错误 |

Status.code 用于程序判断；message 用于诊断，不作为机器可解析协议。所有可预期失败通过 Status 返回，不允许第三方异常直接跨 API；标准库极端资源耗尽等无法构造错误对象的情形不承诺无异常。接口调用方必须检查 Status。默认构造 Status 表示 Ok，不等同于默认构造结果有效。

推理/跟踪失败时保留调用前的输出，成功后才提交完整结果。调用者不得读取失败调用的输出作为当前帧。SDK 不负责下游降级或安全决策。

## 7. 生命周期、并发与同步

一个实例对应独立数据流和模型/计算资源。所有实例调用（含查询、Reset、销毁）由调用者串行；不同实例允许并发，外部负责线程调度。无需公开 CUDA Stream、执行上下文或 Session Manager。实例内部允许异步 CUDA 计算，但返回前本次输出必须可访问（GPU 输出须已完成生产），输入不再被引用。默认不向外部提供异步提交接口。

输出可跨线程只读消费，消费者自行管理结果对象的并发访问和缓冲区生命期。不能在另一个线程销毁仍在调用中的实例。

## 8. 最小调用示例

下例说明目标调用方式。配置、标定和 FrameBundle 由外部准备；可链接仅测试的 Mock 工厂，真实算法工厂尚未实现。完整示例见 [mock_demo.cpp](../examples/mock_demo.cpp)。

```cpp
#include <perception/bevfusion.hpp>
#include <perception/grae_3dmot.hpp>

using namespace perception;

Status RunOneFrame(IBEVFusion& fusion, ITracker& tracker,
                   const FrameBundle& frame,
                   BEVFusionResult& perception_result,
                   TrackingResult& tracks) {
    auto status = fusion.Infer(frame, perception_result);
    if (!status.ok()) return status;
    return tracker.Update(perception_result.detection, frame.context, tracks);
}
```

初始化时先 LoadBEVFusionConfig 或直接构造 BEVFusionConfig，再 CreateBEVFusion；随后将 fusion->object_classes() 拷贝到 GRAETrackerConfig.object_classes，再 CreateGRAETracker。正常运行时重复调用，不逐帧创建实例。若 Update 返回可恢复错误，调用者修正输入后重试或跳过失败帧；只有 InvalidState 要求 Reset 或重建。真正的时序/参考系不连续仍需主动 Reset，详见 §3.2。跟踪失败不影响之前已经成功产生的 Detection/OCC 数据。

## 9. 当前 Mock 实现与验证

已在本地 x86_64 环境使用 GCC 与 Clang 执行 C++17 语法检查：每个公共头文件可独立包含，且 [tests/api_headers_compile.cpp](../tests/api_headers_compile.cpp) 可编译通过（不链接）。复现：

```sh
g++ -std=c++17 -Wall -Wextra -Werror -pedantic -Iinclude \
    -fsyntax-only tests/api_headers_compile.cpp
```

M3 已实现 [CMake 构建与安装](../CMakeLists.txt)、[Mock 工厂](../src/mock/mock.cpp)、[调用示例](../examples/mock_demo.cpp) 和 [契约测试](../tests/mock_contract.cpp)。M3.1 扩展边界测试并修正实现；CMake 包版本由 0.1.0 更新为 0.1.1，原有公共函数签名保持不变。

**Mock 不是感知算法，不得用于生产环境。** 以下限制仅属于测试实现，不是正式 BEVFusion 或 GRAE-3DMOT 的算法策略，也不修改第 1–8 节目标契约：

| 项目 | 当前 Mock |
| --- | --- |
| 启用 | CMake 显式 PERCEPTION_BUILD_MOCK=ON；库名 libperception_mock.so；独立安装包消费显式 PERCEPTION_ACCEPT_MOCK=ON |
| 工厂 | 仅接受 model_config_path = mock://bevfusion 或 mock://grae_3dmot；不访问模型文件；device_id 仅作非负检查，不初始化 GPU |
| 配置 | 调用方直接构造强类型配置；两个 Load*Config 函数明确返回 UnsupportedFormat 且保留原配置，尚不解析 YAML |
| 内存 | Host / HostPinned 输入（只校验描述，不检查实际页锁定属性），Host OCC 输出；拒绝 CudaDevice |
| 图像 | RGB8、BGR8；拒绝 NV12；图像尺寸与标定一致，按相机 ID 匹配 |
| 时间对齐 | 图像时刻等于参考时刻，或有对应 camera_alignment；仅校验描述，不实际转换几何 |
| Detection | 非空点云返回一个固定人工 car 框；空点云返回空列表，不读取点坐标或图像像素推断目标 |
| OCC | 固定 2×3×4（24 字节）非对称栅格，origin=(-2,-3,-1) m，voxel_size=(0.5,1,0.25) m；人工 Free、Unknown、car、road 标签；不是场景估计，不能视作真实可通行性信息 |
| Tracking | 要求有效的 EgoPose、匹配 header、递增时刻及稳定 reference_frame_id；仅在连续帧中按相同类别和完全相同中心匹配模拟 ID；不执行实际跟踪、运动预测或位姿转换 |
| 类别 | Detection 模拟 car=1、pedestrian=2；OCC 独立模拟 car=1、road=2（以及 Free/Unknown），跟踪支持 car/pedestrian 语义与任意兼容 Object ID；不代表正式项目类别表 |

Mock 只验证数据交换、状态和基本错误路径。M3.1 增加字段命名、重叠区间、越界、缺失及重排/填充的合法点云测试；检查 YUV 默认未指定；使用非对称 OCC 验证全部 24 个索引和指定体素中心；检查任意非连续 Object ID、合法但不支持的类别、重复 ID/名称的配置、未知类别、错误输入后的重试与 ID 分配未被消耗、Reset 后更换参考系，以及 Buffer 跨调用及实例销毁生命期。Mock 在暂存结果构造完成后一次提交状态，可恢复错误不会进入失败状态；只有 ID 耗尽的不可继续分支要求 Reset（未注入该极端条件进行测试）。尚未覆盖真实执行状态损坏/回滚、所有输入错误、实际并发、GPU 或真实坐标变换。

M3.1 在 Debian 13 x86_64 容器使用 GCC 14.2（Release）、Clang 17（Debug，ASan/UBSan）、CMake 3.31.6 完成严格警告构建，两个构建各两项 CTest（mock_contract、mock_demo）均通过，Sanitizer 未报告错误。八个公共头文件独立包含检查通过；GCC 安装后独立 CMake 消费者构建和运行通过，默认构建及未显式接受 Mock 包均正确拒绝。README 改用进入 build 目录后执行 ctest 的方式兼容 CMake 3.16；未实际使用 3.16 执行测试。复现命令见 [README](../README.md#mock-sdk-快速开始仅供测试)。

尚未生成正式 libperception.so、DEB 包，不声称通过 Ubuntu 22.04、Jetson、CUDA 或真实模型验证。M4 可继续在 Mock 基线上开展上下游适配及真实模型验证，不提前扩展通用框架。

## 10. 真实模型接入契约与冻结条件

本节记录真实算法接入前必须核实的信息。公共语义已修正，但项目尚未提供最终的 Detection+OCC 联合模型、GRAE 部署权重/导出文件或对应的输入输出参考数据，以下不是已经验证的模型支持声明，也不冻结内部模型 schema。

### 10.1 BEVFusion 联合模型

已确定的外部约束：一份 Ego(t0) 点云、多路已标定相机图像；同一个融合模型共享特征计算，每次 Infer 固定给出 DetectionResult 和 OccupancyResult，两者同一时间与坐标。OCC 参考 FlashOCC 的稠密语义栅格输出形式，不意味着复制其网络结构、类别或默认网格。不要求内部只能使用一个 TensorRT Engine；若导出分成多个子网络，须验证共享编码/融合计算只执行一次，且两个 Head 使用同一帧特征。

| 必须核实 | 接入要求 |
| --- | --- |
| 模型来源 | 最终代码/版本、权重及导出文件、许可证、平台 Engine 版本、精度及插件依赖 |
| 输入与预处理 | 实际相机数和槽位、分辨率、格式、校正及同步容差、点云必需字段/强度/时间编码、坐标范围、归一化、图像变换后内参 |
| 共享推理 | 实际 Encoder/Fusion/Head 图及输入输出 tensor 名称、dtype、shape、动态维度；确认固定双输出、是否含跨帧状态 |
| Detection 解码 | 原始框中心/尺寸/朝向、score、类别映射、NMS、物理速度的参考系和可用性（特别是 GRAE 所需速度） |
| OCC 解码 | 实际 logits/标签 shape、轴顺序、空间边界与 voxel_size、标签编码、Free/Unknown 能力；按契约映射到 XYZ、Z 最快的 uint8 栅格 |
| 双平台可行性 | x86_64 与 Jetson 对应 TensorRT/CUDA、稀疏卷积及自定义算子兼容性、输出精度、延迟与内存 |

参考验证门槛：同一输入保存参考模型的实际 Detection/OCC 输出与必要中间张量，逐项检查坐标、类别、布局、速度和数值误差；在坡道及不同相机时间/安装变换场景验证几何语义。没有最终联合模型文件，不假定通用 BEVFusion 或 FlashOCC 已满足以上全部要求；若联合模型确有时序状态，需要先评审生命周期，而不是隐式引入状态。

### 10.2 GRAE-3DMOT 参考源码核对

核对基线：[GRAE-3DMOT 63def8b](https://github.com/permanentchange/GRAE-3DMOT/tree/63def8bde5e199a4e77fdf4fab76a4b3511fe132)。[predictor.py:140–236](https://github.com/permanentchange/GRAE-3DMOT/blob/63def8bde5e199a4e77fdf4fab76a4b3511fe132/trainer/predictor.py#L140-L236)、[models/main.py:28–50](https://github.com/permanentchange/GRAE-3DMOT/blob/63def8bde5e199a4e77fdf4fab76a4b3511fe132/models/main.py#L28-L50)、[dataset/nuscenes_dataset.py:122–171](https://github.com/permanentchange/GRAE-3DMOT/blob/63def8bde5e199a4e77fdf4fab76a4b3511fe132/dataset/nuscenes_dataset.py#L122-L171) 确认参考推理的数据来源与特征拼接方式。

| 输入/行为 | 参考实现 | SDK 适配要求 |
| --- | --- | --- |
| 几何特征 | 3 中心 + 4 rotation 四元数 + 3 size + 1 score + 7 one-hot，共 18 维；空间关系 19 维；时序关系 12 维 | 框中心、尺寸顺序及旋转按训练/权重实际约定适配；从公共 Yaw 构造平面旋转只在模型允许的近似下有效 |
| 旋转 | 四元数分量直接拼接并作差 | q 与 -q 几何等价，但对直接分量差特征不一定等价；须验证训练/数据转换使用的顺序、符号/连续性与归一化，不任意改变符号规则 |
| 类别 | 七类固定编码，顺序 car、pedestrian、bicycle、bus、motorcycle、trailer、truck | 公共 ID 由配置映射到实际模型编码，不能把任意 ID 直接传给 one_hot；合法但不支持的类不参与 GRAE，检测结果不变 |
| 速度 | velocity 直接用于 offset/运动估计 | 参与关联的检测要求有效物理速度；缺失不能默认零；非平坦坐标转换按 DATA_SPEC 的适用条件 |
| 时间 | 数据转换使用秒，初次建轨存在固定 0.5 s 偏移，后续部分逻辑使用 time_lag，age 按帧更新 | 由公共 ns 转换到秒，保留实际时间间隔；需核验非固定帧率、跳帧、空帧与初始/未匹配分支，不能直接认为固定 0.5 s 及 age=12 适用于目标频率 |
| 跨帧坐标 | converter 保留原始 nuScenes 检测 translation/rotation/velocity，同时生成首帧 LiDAR 参考特征；ValDataset 读取原始字段用于 predictor | 选定与训练/导出模型一致的连续参考表示，不能直接将逐帧移动的 Ego 输入拼作历史；必须以真实参考数据验证绝对位置特征与坐标转换 |
| 轨迹 ID / 输出 | 无历史轨迹重新建轨分支存在从 0 编号；部分未匹配轨迹可输出，完全空检测分支只更新内部历史 | C++ 实现保证同一连续段 ID 不复用；输出哪些轨迹和关联/生命周期仍由算法决定，不将参考评测策略规定为框架行为 |

更多参考：[convert_dataset.py:210–230](https://github.com/permanentchange/GRAE-3DMOT/blob/63def8bde5e199a4e77fdf4fab76a4b3511fe132/tools/convert_dataset.py#L210-L230)、[convert_dataset.py:311–400](https://github.com/permanentchange/GRAE-3DMOT/blob/63def8bde5e199a4e77fdf4fab76a4b3511fe132/tools/convert_dataset.py#L311-L400)、[predictor.py:342–395](https://github.com/permanentchange/GRAE-3DMOT/blob/63def8bde5e199a4e77fdf4fab76a4b3511fe132/trainer/predictor.py#L342-L395)。参考实现实际 size 字段使用原始 nuScenes 尺寸，转换中的 boxes_3d 对前两维交换，故须核实 W/L/H 到公共 L/W/H 的适配，而非假定同序。参考实现的关系距离还存在 norm 后再 sqrt 的处理，部署时需与已训练模型的特征一致性核对，不在公共契约中规定。

**仍待验证：** 最终 checkpoint/导出图及模型输入 shape（尤其检测数 N、轨迹数 M、空输入）、四元数特征与实际数据对齐、类别映射及缺失速度策略、模型 score/关联与轨迹输出参考、原始与连续局部坐标的数值影响、2D 平面近似在坡道场景的适用性、GPU/Jetson 推理可行性。需要至少一组真实序列，覆盖首帧、移动自车、变帧率、空帧和再建轨，比较输入特征及关联/输出；在真实数据证明不满足前，不新增公共 roll/pitch/四元数目标框或垂直速度。若证明现有公共信息不足，再针对实际缺口进行最小接口变更并评审。

### 10.3 接口冻结检查

- [x] M3.1 公共契约修正、CPU Mock 回归与可安装消费验证。
- [ ] 上下游实际输入/消费要求及校准责任评审。
- [ ] 提供并核对最终两种模型包、模型特征/输出与数据契约，完成参考数据对照（含坡道、速度、类别、OCC 轴布局）。
- [ ] 验证目标平台基本部署可行性，处理确有证据的公共接口缺口。
- [ ] 共同确认公共 API 源代码基线；不提前冻结内部模型执行方式或二进制 ABI。

这些是 M4 真实模型接入的检查条件，不阻塞无关的上下游 Mock 开发。
