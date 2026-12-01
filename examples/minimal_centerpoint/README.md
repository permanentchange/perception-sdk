# 最小 CenterPoint-Voxel C++ 调用示例

只演示：加载部署配置 → 创建一次检测器 → 借用一帧 Host 点云 → 同步 Infer → 读取检测结果。没有性能测试、内部张量导出或其他 SDK 依赖。

## 前置条件

已安装真实 Perception SDK 0.2.0，独立 GPU 依赖可被动态链接器找到，已有匹配本机的模型包。尚未准备好时，先读 [使用指南](../../docs/usage/CENTERPOINT_VOXEL.md) 和 [构建/模型准备指南](../../docs/BUILD_AND_RUN.md)。

本目录可单独复制到业务工程外构建，只需要 `CMakeLists.txt`、`main.cpp` 与已安装的 SDK；不链接 SDK 内部实现。

## 构建

在本目录执行，把安装路径改成自己的实际目录：

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$HOME/perception-sdk-install"
cmake --build build -j2
```

CMake 显式要求 `CenterPointVoxel` 真实组件，Mock/no-backend 包不能满足该要求。应用仅使用公开 C++17 API，无需直接包含 CUDA/TensorRT/libspconv 头文件。

## 运行

```bash
./build/minimal_centerpoint \
  "$HOME/perception_models/centerpoint_v8/deployment.yaml" \
  /absolute/path/to/points.xyzih.bin \
  1788072717489226559
```

参数为 `deployment.yaml points.bin [timestamp_ns]`。时间戳可省略，默认为 0；这是单帧示例，序列号为 0。示例打印实际类别表、帧信息、每个检测框与可选速度；它不是 JSONL 批量工具。

BIN 只能是已知的、小端连续交错五维 Float32：
`[x, y, z, intensity, has_intensity]`，每点 20 字节。不会根据文件长度猜字段，也不会转换 PCD、坐标或强度。数据必须已经在配置的 Ego 坐标系并完成必要运动补偿。当前转换的 v8.0 模型不发布物理速度，示例会打印 `velocity=unavailable`。

退出码：0 表示本次推理成功（可以没有检测框），1 表示输入、配置、模型或推理错误，2 表示命令行参数数量错误。

## 接入实时点云

阅读 [main.cpp](main.cpp) 中三个位置：

1. `LoadCenterPointVoxelConfig` / `CreateCenterPointVoxel`：放在业务启动阶段，只初始化一次。
2. `make_cloud`：用业务内存替换 `read_xyzih` 的文件输入，并更新实际时间戳/序列号；`frame_id` 只声明坐标，不能代替转换。
3. `Infer`：每帧调用一次，成功后才消费输出。输入在同步返回前不得修改或释放；同实例串行。

示例的文件检查、错误退出和人类可读打印属于入口程序，不是 SDK 必需的工作流。业务恢复按 `Status.code` 处理，详见使用指南；不要在每帧重新创建模型。
