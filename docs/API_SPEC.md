# 公共 C++ API（API_SPEC）

状态：v0.1 评审初稿（M3）。公共头文件保持不变，已建立仅供测试的 CPU Mock 实现并通过本地构建、测试和独立消费者验证。本文除第 9 节外定义目标接口契约，不宣称真实算法、YAML 加载、GPU 或双平台验证已实现。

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

- 检测 header 与 context.header 必须匹配；同一连续运行段中时间戳严格递增。
- 空检测数组是正常时间步，不应跳过 Update。输出哪些轨迹、输出是否为空、分数、轨迹状态和关联规则全部由具体算法决定。
- 成功后状态进入该帧，result 为该帧输出；失败时 result 保留调用前的值，算法内部状态不保证仍可继续使用。为避免不一致的时序状态，首版统一规定任何失败的 Update 后必须先成功 Reset，再执行下一次 Update。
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

返回 const 引用，实例有效期间元数据不可变；若需要在销毁实例后使用，调用者应拷贝。相机输入按 ID 匹配，不要求 FrameBundle.images 与槽位顺序相同。类别表 ID 和名称应唯一且名称非空；OCC 仅允许 uint8 范围 ID，保留类别语义不得重新定义。跟踪器不支持的合法类别不参与跟踪，未知类别 ID 或映射冲突属于输入/配置错误。

不设计通用 Capabilities 或反射系统。算法具体必需字段、格式与同步容差由模型包和实现说明明确；创建或推理时验证。

## 5. 数据输入及内存行为

数据布局、单位、语义与坐标遵循 DATA_SPEC。首版建议校正针孔图像；ImageView 的 NV12 输入必须明确 yuv_color（BT601/BT709、Limited/Full），是否实际支持由算法决定。CameraAlignment 的源时刻取同一 camera_id 的 ImageView.timestamp_ns，目标时刻取 FrameContext.header.timestamp_ns，不需要另建变换服务。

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
| InvalidState | 实例不能继续正常执行，需 Reset 或重建 |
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

初始化时先 LoadBEVFusionConfig 或直接构造 BEVFusionConfig，再 CreateBEVFusion；随后将 fusion->object_classes() 拷贝到 GRAETrackerConfig.object_classes，再 CreateGRAETracker。正常运行时重复调用，不逐帧创建实例。若 Update 返回失败，调用者按 §3.2 Reset 或重建。跟踪失败不影响之前已经成功产生的 Detection/OCC 数据。

## 9. 当前 Mock 实现与验证

已在本地 x86_64 环境使用 GCC 与 Clang 执行 C++17 语法检查：每个公共头文件可独立包含，且 [tests/api_headers_compile.cpp](../tests/api_headers_compile.cpp) 可编译通过（不链接）。复现：

```sh
g++ -std=c++17 -Wall -Wextra -Werror -pedantic -Iinclude \
    -fsyntax-only tests/api_headers_compile.cpp
```

M3 已实现 [CMake 构建与安装](../CMakeLists.txt)、[Mock 工厂](../src/mock/mock.cpp)、[调用示例](../examples/mock_demo.cpp) 和 [契约测试](../tests/mock_contract.cpp)，不改变现有公共头文件。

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
| OCC | 固定 2×2×2 栅格，人工 Free、Unknown、car 标签；不是场景估计，不能视作真实可通行性信息 |
| Tracking | 要求有效的 EgoPose、匹配 header、递增时刻及稳定 reference_frame_id；仅在连续帧中按相同类别和完全相同中心匹配模拟 ID；不执行实际跟踪、运动预测或位姿转换 |
| 类别 | 仅模拟 car / pedestrian，不代表正式模型或项目类别表 |

Mock 只验证数据交换、状态和基本错误路径。测试覆盖创建失败保留实例、类别与相机查询、联合输出、OCC 字节与索引、错误输入、空检测、重复时间戳、缺失位姿、Reset 后继续执行、ID 不复用、Buffer 跨调用及实例销毁的生命期。未覆盖所有可能的输入错误或实际并发/GPU 行为。

本次在 Debian 13 x86_64 容器使用 GCC 14.2、Clang 17、CMake 3.31 完成严格警告构建，两项 CTest（mock_contract、mock_demo）均通过；GCC 安装后独立 CMake 消费者构建和执行通过，默认构建及未显式接受 Mock 包均正确拒绝。复现命令见 [README](../README.md#mock-sdk-快速开始仅供测试)。

尚未生成正式 libperception.so、DEB 包，不声称通过 Ubuntu 22.04、Jetson、CUDA 或真实模型验证。M4 进入上下游与真实算法并行开发；优先核对各算法实际模型输入输出、类别映射与部署可行性，按真实需求实现配置和运行组件，不提前扩展通用框架。
