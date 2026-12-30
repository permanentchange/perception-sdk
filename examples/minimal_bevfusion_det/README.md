# 最小 BEVFusionDet 真实推理消费者

独立 CMake 工程，**只从已安装的 Perception SDK v0.4.0 使用公开 API**。
一个进程创建一个检测器，读取一帧符合 V2 模型契约的已准备点云和 RGB 图像，调用一次同步 Infer，打印全部 3D 检测。
此示例使用相邻的 `../bevfusion_det_support/` 和 `../pcd_reader.hpp` 作为**仅供示例使用**的 YAML/JPEG/PNG 文件读取器；复制到外部工程时应保留这两个辅助路径，SDK 不读取原始传感器文件；部署 YAML 加载器仍属于公共 API。

## 代码边界：哪些来自 SDK？

源码按照 [Examples 总览](../README.md) 约定，以 `[SDK API]`、`[EXAMPLE ONLY]`、`[APP INTEGRATION]` 标注。

| 调用/类型 | 归属 | 解释 |
|---|---|---|
| `<perception/bevfusion_det.hpp>`、`BEVFusionDetConfig`、`LoadBEVFusionDetConfig` | **[SDK API]** | SDK 安装的公开头文件、配置类型和部署 YAML 加载器 |
| `CreateBEVFusionDet`、`IBEVFusionDet::object_classes()`、`Infer(FrameBundle, DetectionResult)` | **[SDK API]** | 真正创建和运行模型的公开接口 |
| `Status`、`FrameBundle`、`DetectionResult` | **[SDK API]** | SDK 的错误、输入和输出类型 |
| `bevfusion_example::OwnedFrame`、`LoadPreparedFrame`、`OwnedFrame::View` | **[EXAMPLE ONLY]** | 读测试文件并构造 SDK 输入视图；不是 SDK 提供的采集或转换功能 |
| `bevfusion_example::Require` / `PrintDetections`、文件名截取 | **[EXAMPLE ONLY]** | CLI 异常处理、结果打印和输出文件 ID 处理 |
| 同步传感器输入、下游发布 | **[APP INTEGRATION]** | 生产程序自行实现，替换示例的文件读取和控制台打印 |

特别注意，`OwnedFrame::View(config, 0)` 是**我们写的示例方法**，返回值 `perception::FrameBundle` 才是 SDK 公开类型。`Require` 只是把 SDK 返回的 `Status` 转成异常。`PrintDetections` 只写控制台；真正的推理接口只有 `detector->Infer(frame, result)`。

## 构建

要求安装包含真实 **BEVFusionDet** 后端的 SDK，以及 `yaml-cpp`、`libjpeg`、`libpng` 开发包。
只要求该组件，Mock、no-backend 或 CenterPoint-only 包会在 CMake 配置阶段被拒绝。

~~~bash
# 普通安装示例；若通过 DEB 安装，请使用对应 /usr/lib/<triplet>/cmake/Perception
PERCEPTION_DIR="$HOME/.local/perception-sdk/lib/cmake/Perception"
cmake -S examples/minimal_bevfusion_det -B build/minimal-bevfusion-consumer \
  -DCMAKE_BUILD_TYPE=Release -DPerception_DIR="$PERCEPTION_DIR"
cmake --build build/minimal-bevfusion-consumer -j4
ldd build/minimal-bevfusion-consumer/minimal_bevfusion_det | grep libperception
~~~

## 运行一帧

使用 [Recording benchmark](../../docs/BENCHMARK.md) 运行目录中的 runtime 和帧描述；它们直接引用原始 PCD/JPEG/PNG，没有额外的数据转换步骤。也可按 [输入描述](../bevfusion_det_support/README.md#文件描述) 手工提供单帧。

~~~bash
RUN=/absolute/path/to/benchmark_run
./build/minimal-bevfusion-consumer/minimal_bevfusion_det \
    "$RUN/runtime.yaml" "$RUN/frames/000000.frame.yaml"
~~~

输出一行帧摘要及所有检测的 class_id、score、中心、尺寸、yaw 与可选速度。
BEVFusionDet 不输出未确认语义的速度、Tracking ID 或 OCC。
退出码：0 为真实推理成功（可为空检测）；1 为输入、模型、设备或推理错误；2 为用法错误。

## 外部应用移植

关键公开 API 仅为 `LoadBEVFusionDetConfig`、`CreateBEVFusionDet`、
`IBEVFusionDet::Infer(FrameBundle, DetectionResult)`；生产应用应直接把同步后的传感器缓冲区包装成 `FrameBundle`，不需要此示例的 JPEG/YAML 文件读取器。

- 通过相机 ID 关联模型声明的逻辑槽，跳过配置中禁用的槽；RGB8 单平面、Host/HostPinned
- 点云为模型系中的交错 Float32 x,y,z,intensity,has_intensity；Host/HostPinned
- 上游提供真实时间戳、同步、去畸变和运动补偿，不靠修改 frame_id 做坐标转换
- `FrameBundle` 借用上游内存，保证 Infer 返回前不可释放或复用；只有 Status.ok() 才能发布结果
- 模型配置和静态标定只在实例创建时使用；持续流式调用和恢复示例见 `../streaming_bevfusion_det/`

完整模型限制见 [BEVFusionDet](../../docs/BEVFUSION_DET.md) 和 [API](../../docs/API_SPEC.md)。
