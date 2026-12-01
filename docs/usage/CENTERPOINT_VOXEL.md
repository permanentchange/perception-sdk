# CenterPoint-Voxel 使用指南

面向第一次接入的 C++ 开发者。本页只讲怎样运行和调用；不需要阅读迁移记录，也不需要其他感知 SDK 仓库。

CenterPoint-Voxel 接收一帧点云，输出三维检测框。它不是跟踪器，不输出轨迹 ID、预测轨迹或 OCC。运行时只有原生 C++/CUDA 及必要第三方库，不依赖 ROS、Python 或 PyTorch。

## 1. 准备什么

| 内容 | 要求 |
|---|---|
| SDK | 已启用真实 CenterPoint 后端的 `libperception.so`、公共头文件和 CMake 安装包 |
| 外部依赖 | 与构建匹配的 CUDA、TensorRT、libspconv、Protobuf、yaml-cpp；动态链接器能找到对应库 |
| 模型包 | `deployment.yaml`、`model.yaml` 和所引用的模型资产 |
| 点云 | 上游完成拼接、坐标转换、去畸变及运动补偿的一帧 Ego 点云 |

还没有构建/安装 SDK，先按 [构建与安装指南](../BUILD_AND_RUN.md) 操作。使用独立的 libspconv 分发目录；不引用其他应用仓库。x86 和 Orin 使用各自的构建与适配本机的 TensorRT Engine。

## 2. 准备独立模型包

已有本文支持的 v8.0 导出目录时，在目标部署设备的 SDK 仓库根目录执行：

```bash
python3 tools/convert_centerpoint_model.py \
  "$HOME/lidar_perception_config" \
  "$HOME/perception_models/centerpoint_v8" \
  --assume-ego
```

转换器只需要源目录中的 `model.yaml`、`centerpoint.scn.onnx` 和 `rpn_centerhead.onnx`。输出目录必须不存在；源目录不变。Python 3 / PyYAML 和本机 `trtexec` 只在这次离线转换中使用，之后 C++ 推理无需 Python。

`--assume-ego` 表示调用方已确认模型坐标就是 Ego，不是自动标定。模型有已核验的平移/Yaw 外参时，改用 `--model-to-ego X Y Z YAW`（米、弧度）。转换器的完整约束见 [模型准备](../BUILD_AND_RUN.md#3-一次性转换-v80-模型包)。

输出结构：

```text
centerpoint_v8/
├── deployment.yaml
├── model.yaml
├── assets/
│   ├── centerpoint.scn.onnx
│   ├── rpn_centerhead.onnx
│   └── rpn_centerhead.engine
├── SHA256SUMS
└── engine-build.log
```

**应用传入的是 `deployment.yaml`，不是 `model.yaml`。** 两者职责不同：

```yaml
# deployment.yaml
model_config_path: model.yaml
device_id: 0
ego_frame_id: ego
```

`LoadCenterPointVoxelConfig()` 读取部署 YAML；其 `model_config_path` 指向模型 manifest。相对路径以各自 YAML 所在目录为基准。直接构造 `CenterPointVoxelConfig` 时，`model_config_path` 应指向模型 manifest，而不是部署 YAML。`device_id` 是进程可见的逻辑设备编号。

## 3. 先用工具跑一帧 PCD

以下假设已按构建指南生成真实后端；将 `SDK_BUILD_DIR` 改成自己的构建目录：

```bash
SDK_BUILD_DIR="$PWD/build-gpu"
MODEL_DIR="$HOME/perception_models/centerpoint_v8"

"$SDK_BUILD_DIR/centerpoint_pcd_batch" \
  "$MODEL_DIR/deployment.yaml" \
  /absolute/path/to/cloud.pcd \
  --assume-ego --warmup 3
```

把 PCD 文件路径替换成目录，就会非递归处理其中的 `.pcd`：

```bash
"$SDK_BUILD_DIR/centerpoint_pcd_batch" \
  "$MODEL_DIR/deployment.yaml" \
  /absolute/path/to/pcd_directory \
  --assume-ego --warmup 3 \
  > detections.jsonl 2> metrics.log
```

该工具支持当前已声明的 ASCII / 非压缩 Binary PCD 字段，不支持任意 PCD 布局或 `binary_compressed`。XYZ 补 `intensity=0, has_intensity=0`；XYZI 补 `has_intensity=1`；已有两个特征时保留，不额外归一化。补值必须与实际模型语义兼容。

只有文件名确实是纳秒时间戳时才添加 `--timestamp-from-stem`。`--assume-ego` 不会转换点云坐标。文件读取只是工具功能，业务程序可以直接提供内存，不必经过 PCD/BIN。

## 4. 编译独立的最小 C++ 示例

完整代码在 [examples/minimal_centerpoint](../../examples/minimal_centerpoint)。它只链接已安装的 SDK 公共接口，不引用 SDK 内部源码，也不包含计时或调试张量逻辑。

先安装已经构建好的真实 SDK，再构建示例：

```bash
SDK_BUILD_DIR="$PWD/build-gpu"  # 替换为自己的真实后端构建目录
SDK_INSTALL_DIR="$HOME/perception-sdk-install"

cmake --install "$SDK_BUILD_DIR" --prefix "$SDK_INSTALL_DIR"
cmake -S examples/minimal_centerpoint -B build-minimal-centerpoint \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$SDK_INSTALL_DIR"
cmake --build build-minimal-centerpoint -j2

./build-minimal-centerpoint/minimal_centerpoint \
  "$HOME/perception_models/centerpoint_v8/deployment.yaml" \
  /absolute/path/to/points.xyzih.bin \
  1788072717489226559
```

最后的 `timestamp_ns` 可省略，省略时为 0。0 是合法时间值，但不表示工具知道采集时刻；接入业务时应填写真实帧时间戳。该示例只读一个文件，所以 `sequence_id=0`。

BIN 必须已知为小端、连续交错的五个 Float32：`[x, y, z, intensity, has_intensity]`，每点 20 字节。不是任意 `.bin` 文件都符合要求，长度能被 20 整除也不能证明字段语义正确。示例不读 PCD、不猜第五维，也不自动做坐标或强度变换。仅有 PCD 时，直接使用上一节工具。

业务工程的 CMake 只需：

```cmake
find_package(Perception 0.2.0 EXACT CONFIG REQUIRED COMPONENTS CenterPointVoxel)
target_link_libraries(your_app PRIVATE Perception::perception)
```

该组件请求会拒绝 Mock 和 no-backend 包。应用本身仅使用 C++17 公共头文件，无需包含 TensorRT/libspconv/CUDA 头文件；真实运行仍需要这些动态依赖。

## 5. C++ 调用流程

### 启动时初始化一次

```cpp
#include <perception/centerpoint_voxel.hpp>
#include <stdexcept>

perception::CenterPointVoxelConfig config;
auto status = perception::LoadCenterPointVoxelConfig(deployment_path, config);
if (!status.ok()) throw std::runtime_error(status.message);

std::unique_ptr<perception::ILidarDetector> detector;
status = perception::CreateCenterPointVoxel(config, detector);
if (!status.ok()) throw std::runtime_error(status.message);
```

这里 `deployment_path` 是业务提供的部署 YAML 路径。完整可编译入口见 [main.cpp](../../examples/minimal_centerpoint/main.cpp)。不要在每一帧重新加载模型。

### 每帧借用上游内存

以下片段使用上一步的 `detector`，`points` 是上游提供的 `std::vector<float>`：

```cpp
if (points.size() % 5 != 0)
    throw std::invalid_argument("Expected Float32 XYZIH records");

perception::PointCloudView cloud;
cloud.buffer = {points.data(), points.size() * sizeof(float),
                perception::MemoryType::Host, -1};
cloud.point_count = points.size() / 5;
cloud.point_stride = 5 * sizeof(float);
cloud.fields = {
    {"x", perception::ScalarType::Float32, 0},
    {"y", perception::ScalarType::Float32, 4},
    {"z", perception::ScalarType::Float32, 8},
    {"intensity", perception::ScalarType::Float32, 12},
    {"has_intensity", perception::ScalarType::Float32, 16}
};
cloud.header = {timestamp_ns, sequence_id, config.ego_frame_id};

perception::DetectionResult result;
status = detector->Infer(cloud, result);
if (!status.ok()) {
    // 不发布 result 作为本帧结果；根据 status.code 处理恢复。
    throw std::runtime_error(status.message);
}
// 只有这里才消费 result.objects。
```

`timestamp_ns`、`sequence_id` 由上游填写；时间戳为纳秒，同一系统使用统一时钟域，不强制 Unix 时间。`point_stride`、字段偏移和 `size_bytes` 的单位都是字节。

这个五维布局对应当前 v8.0 模型。核心 API 根据 manifest 检查特征；没有声明默认值的字段不能省略。第五维 `has_intensity` 不能替换为其他模型中的时间或 ring。强度值及范围必须遵守模型约定。

### 读取结果

从 `detector->object_classes()` 查询公共类别 ID/名称，不把 ID 当作数组下标或模型内部类别编号。

| 字段 | 含义 |
|---|---|
| `result.header` | 与输入点云 header 相同 |
| `objects[i].class_id` | 公共类别 ID，按实例类别表解释 |
| `score` | 模型得分 `[0,1]`，不是已校准的概率 |
| `box.center` | Ego 下的几何中心，单位米，不是底面中心 |
| `length/width/height` | 米，长度沿目标局部 X 轴 |
| `box.yaw` | 弧度，绕 +Z 从参考系 +X 按右手方向旋转，范围 `[-pi, pi)` |
| `velocity` | 可选 XY 物理速度，单位米/秒；缺失不能当成零 |

当前转换包的速度语义是 `unavailable`，因此没有 `velocity` 是预期行为。检测结果不含轨迹 ID。成功且 `objects.empty()` 是合法的空检测结果，不是失败。

## 6. 生命周期、坐标和错误处理

Ego 采用右手 FLU：X 前、Y 左、Z 上，原点由上游定义。设置 `frame_id="ego"` 只是声明，不会把传感器坐标转换为 Ego。点云必须在调用前准备完毕；模型到 Ego 的静态变换由 manifest 明确描述，不支持用一个名称掩盖缺失的外参。

`Infer()` 是同步接口。输入内存必须从调用前到返回期间有效且不被修改；正常/可恢复返回后才可复用。返回成功的结果拥有自己的数据，不因下一帧或检测器析构而失效。同一实例的调用和销毁由调用方串行管理；不同实例的真实并发能力仍需具体环境验证。

失败时 `DetectionResult` 保持原值。因此复用结果变量时，**旧帧结果可能仍在其中**；必须先判断 `Status`，不能看到非空 vector 就发布。本示例遇到任何错误都会退出；业务程序按错误码决定策略：

| 问题 | 处理 |
|---|---|
| 找不到 Perception 包 / 要求真实组件失败 | 检查安装前缀及 `CMAKE_PREFIX_PATH`，不要用 Mock 或 no-backend 替代 |
| 动态库 `not found` | 按构建指南配置独立依赖路径，并对实际安装库运行 `ldd -r` |
| `InvalidConfig` / `ModelLoadFailed` | 检查两层 YAML、文件路径、Tensor 契约和目标设备 Engine |
| `InvalidArgument` / `UnsupportedFormat` | 检查 Ego 标识、字节数、布局、特征名称、设备和模型容量；修正输入后重试 |
| `InvalidState` | 停用该实例并重建，不继续在它上面推理 |
| `DeviceLost` | 按宿主进程/设备恢复策略处理；重建实例不保证恢复 |
| 其他推理错误 | 停止消费本帧输出并保存错误码/日志，不以空框伪装成功 |

GPU 输入已有专用示例：在 [centerpoint_voxel_demo](../../examples/centerpoint_voxel/main.cpp) 中查看 `--device-input`。使用 `CudaDevice` 时，数据必须位于配置的逻辑设备，生产者应先完成同步；SDK 不接管输入的所有权。

## 7. 常见边界

本页以真实 CenterPoint 后端为准，不涉及 Mock。点数/体素容量超过模型设置会明确报错，不静默截断。输入格式正确也可能得到空结果，应检查模型范围、字段和场景，而不是直接降低阈值。

严格 `--verify-inputs` 是诊断工具，不是普通调用的必要参数。已有 Orin 重复推理记录出现微小 Yaw 超限，不能把本示例运行成功当作确定性或独立精度验收通过。更完整的行为以 [API_SPEC](../API_SPEC.md)、[DATA_SPEC](../DATA_SPEC.md) 和 [算法契约](../algorithms/CENTERPOINT_VOXEL.md) 为准；实测范围见 [VALIDATION](../VALIDATION.md)。
