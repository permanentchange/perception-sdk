# CenterPoint-Voxel 使用指南

输入一帧已准备的 Ego 点云，输出三维检测框，不输出轨迹 ID 或 Occupancy。

## 1. 准备

- 真实 CenterPoint-Voxel SDK 及匹配的 GPU 运行环境：[源码安装](../BUILD_AND_RUN.md) 或 [DEB 安装](../PACKAGING.md)。
- 独立模型包：按 [模型准备](../BUILD_AND_RUN.md#3-模型包) 生成 `deployment.yaml`、`model.yaml` 与资产。Engine 必须适配目标 GPU/TensorRT。
- 上游完成拼接、坐标转换、去畸变和运动补偿的 Ego 点云。

`LoadCenterPointVoxelConfig` 接收部署 YAML，不是模型 manifest。例如：

~~~yaml
model_config_path: model.yaml
device_id: 0
ego_frame_id: ego
~~~

相对路径以对应 YAML 所在目录为基准。device_id 是进程可见的逻辑 GPU 编号；直接构造配置时 model_config_path 指向模型 manifest。

## 2. 运行一帧或一批 PCD

已源码构建的用户使用脚本打印的实际构建目录：

~~~bash
BUILD_DIR=/absolute/path/to/build-directory
MODEL_DIR="$HOME/perception_models/centerpoint_v8"

"$BUILD_DIR/centerpoint_pcd_batch" "$MODEL_DIR/deployment.yaml" \
    /absolute/path/to/cloud.pcd --assume-ego --warmup 3
~~~

把文件路径替换为目录即可批量运行；stdout 为 JSONL、stderr 为耗时与诊断。只安装 DEB 的用户可编译 [公共 API 消费者](../BUILD_AND_RUN.md#4-真实模型烟测与独立消费)，它提供相同 PCD 入口。

PCD 支持 ASCII/小端非压缩 Binary，XYZ 为标量 Float32；可选 intensity、has_intensity 为 Float32 或 UInt8。XYZ 补强度/标志 0/0；XYZI 补标志 1；显式字段按原值读取，不归一化。其他字段、重复字段、compressed 及非法长度拒绝。has_intensity 必须伴随 intensity。目录非递归，只读小写 .pcd；仅当文件名为纳秒时间戳时使用 `--timestamp-from-stem`。`--assume-ego` 只确认输入坐标，不转换坐标。

## 3. 独立 C++ 示例

完整项目：[examples/minimal_centerpoint](../../examples/minimal_centerpoint/README.md)。它仅链接安装后的 SDK 公共 API。

~~~bash
# DEB 安装；先按打包指南设置对应 GPU 运行环境
PERCEPTION_DIR="/usr/lib/$(uname -m)-linux-gnu/cmake/Perception"
# 普通安装改用：PERCEPTION_DIR="$HOME/.local/perception-sdk/lib/cmake/Perception"

cmake -S examples/minimal_centerpoint -B build-minimal-centerpoint \
    -DCMAKE_BUILD_TYPE=Release -DPerception_DIR="$PERCEPTION_DIR"
cmake --build build-minimal-centerpoint -j4

./build-minimal-centerpoint/minimal_centerpoint \
    "$HOME/perception_models/centerpoint_v8/deployment.yaml" \
    /absolute/path/to/points.xyzih.bin
~~~

BIN 为小端连续交错 Float32，字段固定 `[x,y,z,intensity,has_intensity]`，每点 20 字节。可选第三参数为纳秒时间戳；缺省为 0。示例不猜字段或转换坐标。

业务 CMake：

~~~cmake
find_package(Perception 0.2.0 EXACT CONFIG REQUIRED COMPONENTS CenterPointVoxel)
target_link_libraries(your_app PRIVATE Perception::perception)
~~~

真实组件请求拒绝 Mock/no-backend。应用无需包含 CUDA、TensorRT 或 libspconv 头文件。

## 4. C++ 接入

启动时创建一次检测器；以下为业务代码片段，deployment_path 由应用提供。

~~~cpp
#include <perception/centerpoint_voxel.hpp>
#include <perception/version.hpp>
#include <stdexcept>
#include <vector>

perception::CenterPointVoxelConfig config;
auto status = perception::LoadCenterPointVoxelConfig(deployment_path, config);
if (!status.ok()) throw std::runtime_error(status.message);

std::unique_ptr<perception::ILidarDetector> detector;
status = perception::CreateCenterPointVoxel(config, detector);
if (!status.ok()) throw std::runtime_error(status.message);
~~~

每帧传入上游已有的 `std::vector<float> points`（XYZIH），并填写实际 timestamp_ns 与 sequence_id：

~~~cpp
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
if (!status.ok()) throw std::runtime_error(status.message);
// 成功后消费 result.objects。
~~~

实际模型字段由 manifest 决定；缺失非 XYZ 特征仅在声明 default 时允许补值。业务代码可调用 `perception::GetVersion()` 和 `perception::GetBuildInfo()` 记录已加载库版本。完整可编译入口见 [main.cpp](../../examples/minimal_centerpoint/main.cpp)。

## 5. 输出语义

| 字段 | 含义 |
|---|---|
| header | 与输入点云一致 |
| class_id | 公共类别 ID；通过 detector->object_classes() 查询名称 |
| score | [0,1]，非校准概率 |
| box.center | Ego 几何中心，m |
| length / width / height | m；长度沿框局部 X |
| box.yaw | rad，绕 +Z 右手旋转，[-π,π) |
| velocity | 可选 XY 物理速度，m/s；缺失不等于零 |

Ego 为 FLU（X 前、Y 左、Z 上）。当前转换的 v8.0 模型不发布速度。成功空检测合法；失败保留调用前结果，不能发布为当前帧。

## 6. 生命周期和错误

Infer 同步执行。调用前输入已就绪，返回前不修改或释放；CudaDevice 必须是配置的同一逻辑设备且生产端已同步。同实例串行调用，结果拥有存储。GPU 输入示例见 [centerpoint_voxel_demo](../../examples/centerpoint_voxel/main.cpp)。

| 问题 | 处理 |
|---|---|
| CMake 找不到真实组件 | 确认 Perception_DIR 指向所选 SDK 安装 |
| 动态库缺失或 undefined symbol | 检查 LD_LIBRARY_PATH、LD_PRELOAD、ldd -r，排除其他 SDK 版本 |
| InvalidConfig / ModelLoadFailed | 核对两层 YAML、路径、Tensor 与 Engine |
| InvalidArgument / UnsupportedFormat | 修正坐标标识、字段、容量、布局或设备 |
| InvalidState | 停用并重建实例 |
| DeviceLost | 按宿主设备/进程恢复；重建不保证成功 |
| 其他失败 | 保留日志，不消费失败结果 |

点数或体素容量超限拒绝，不静默截断。完整数据和错误契约见 [DATA_SPEC](../DATA_SPEC.md)、[API_SPEC](../API_SPEC.md)；模型参数及诊断见 [算法文档](../algorithms/CENTERPOINT_VOXEL.md)。

Profiling 与性能测试见 [Benchmark 使用指南](../BENCHMARK.md)，提供独立 Python 入口、阶段计时及 JSON/CSV 报告。
