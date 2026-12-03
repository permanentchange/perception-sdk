# 最小 CenterPoint-Voxel C++ 示例

独立 CMake 工程，仅依赖已安装的真实 SDK 公共 API。可将 `CMakeLists.txt` 与 `main.cpp` 复制至业务项目。

## 代码边界：哪些是 SDK？

各源码使用 `[SDK API]`、`[EXAMPLE ONLY]`、`[APP INTEGRATION]` 标记，统一约定见 [Examples 总览](../README.md)。

| 归属 | 调用/函数 | 说明 |
|---|---|---|
| **[SDK API]** | `LoadCenterPointVoxelConfig`、`CreateCenterPointVoxel`、`ILidarDetector::Infer(PointCloudView, DetectionResult)`、`Status` | 安装的真实 SDK 公共接口 |
| **[EXAMPLE ONLY]** | `read_xyzih`、`parse_timestamp`、`require`、`make_cloud` | 此 main.cpp 自己实现的 BIN 读取、参数检查、错误包装和输入视图适配 |
| **[APP INTEGRATION]** | 点云采集/坐标准备、外部数据发布、故障恢复 | 业务自己实现；`make_cloud` 只是构造 SDK 公开的 `PointCloudView` |

`make_cloud()` **不是** `ILidarDetector` 的成员函数；`PointCloudView` 才是 SDK 公共数据类型。和 BEVFusionDet 一样，示例的输入读取器、控制台打印并不属于推理库本身。

## 构建

准备匹配的 GPU 依赖和模型包：[构建与模型准备](../../docs/BUILD_AND_RUN.md)、[DEB 安装](../../docs/PACKAGING.md)。

在本目录执行（先配置所选安装的运行环境）：

~~~bash
# DEB
PERCEPTION_DIR="/usr/lib/$(uname -m)-linux-gnu/cmake/Perception"
# 普通安装：PERCEPTION_DIR="$HOME/.local/perception-sdk/lib/cmake/Perception"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    -DPerception_DIR="$PERCEPTION_DIR"
cmake --build build -j4
ldd build/minimal_centerpoint | grep libperception
~~~

显式要求 CenterPointVoxel 组件，Mock/no-backend 无法满足。ldd 应解析至所选安装目录，不混用不同版本 SDK。

## 运行

~~~bash
./build/minimal_centerpoint \
    "$HOME/perception_models/centerpoint_v8/deployment.yaml" \
    /absolute/path/to/points.xyzih.bin \
    1788072717489226559
~~~

参数：deployment.yaml points.bin [timestamp_ns]；时间戳可省略（默认 0），单帧 sequence_id 为 0。

BIN 必须为小端、交错 Float32 XYZIH：`[x,y,z,intensity,has_intensity]`，每点 20 字节，已在 Ego 坐标。程序不读 PCD、不猜字段或转换坐标/强度。输出类别表、帧信息、检测框和可选速度；当前 v8.0 速度为 unavailable。

退出码：0 推理成功（包括空检测）；1 输入、配置、模型或推理失败；2 参数数量错误。

## 接入业务

[main.cpp](main.cpp) 中 LoadCenterPointVoxelConfig/CreateCenterPointVoxel 在启动时执行一次；make_cloud 将上游内存和实际帧时间戳包装为 PointCloudView；每帧同步 Infer，成功后消费结果。同实例串行，返回前不释放或修改输入。详细说明见 [使用指南](../../docs/CENTERPOINT_VOXEL.md)。
