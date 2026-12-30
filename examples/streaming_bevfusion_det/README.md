# BEVFusionDet 持续推理 / Stream Lifecycle

这个示例与 `minimal_bevfusion_det` 一样只链接**已安装**的 Perception SDK。
区别是一次创建检测器后，从 `jobs.yaml` 依次读取多帧，反复调用 `Infer`，并展示正常停止和 GPU 实例损坏后的恢复边界。使用相邻的 `../bevfusion_det_support/` 示例专属 YAML/PCD/JPEG/PNG 输入模块和 `../pcd_reader.hpp`；不是实时相机驱动或 ROS 节点。

## 代码边界：SDK 与流式示例

完整的标记规范见 [Examples 总览](../README.md)，自定义输入类型说明见 [bevfusion_det_support](../bevfusion_det_support/README.md)。

| 归属 | 主要代码 | 外部移植建议 |
|---|---|---|
| **[SDK API]** | `LoadBEVFusionDetConfig`、`CreateBEVFusionDet`、`IBEVFusionDet::Infer`、`Status`、`ErrorCode`、`FrameBundle`、`DetectionResult` | 直接复用 SDK 接口及其契约 |
| **[EXAMPLE ONLY]** | `LoadPreparedJobs`、`LoadPreparedFrame`、`OwnedFrame::View`、`Require`、`PrintDetections`、`Cycles`、`Stop` | 测试文件输入、命令行周期、打印和 signal 处理不属于 SDK |
| **[APP INTEGRATION]** | 多传感器时间同步队列、内存缓冲区、检测结果发布、故障监管/重启、背压处理 | 在实际业务系统中自行实现并替换示例逻辑 |

`--cycles 0` 是**示例程序**轮转已有文件，不是 SDK 提供的实时订阅或异步推理模式。检测器在循环外创建一次，循环中真正的 SDK 操作是 `detector->Infer(frame, result)`；示例自行决定坏帧丢弃、重建后跳过失败帧及退出码，不代表 SDK 自动处理了这些行为。

## 构建及运行

要求真实 BEVFusionDet 组件、V2 部署资产以及 yaml-cpp、libjpeg、libpng 开发包。

~~~bash
PERCEPTION_DIR="$HOME/.local/perception-sdk/lib/cmake/Perception"
cmake -S examples/streaming_bevfusion_det -B build/streaming-bevfusion-consumer \
  -DCMAKE_BUILD_TYPE=Release -DPerception_DIR="$PERCEPTION_DIR"
cmake --build build/streaming-bevfusion-consumer -j4

RUN=/absolute/path/to/benchmark_run
./build/streaming-bevfusion-consumer/streaming_bevfusion_det \
  "$RUN/runtime.yaml" "$RUN/jobs.yaml" --cycles 2
~~~

输入描述来自 [Recording benchmark](../../docs/BENCHMARK.md) 运行目录，直接引用原始传感器文件。

不指定 `--cycles` 时每个 job 推理一次；`--cycles 0` 反复轮转，按 Ctrl-C/Ctrl-TERM 后在两帧之间停止。
这只演示流式**生命周期**；重复文件输入不会产生新的实际传感器采样或实时同步。生产应用应把 `LoadPreparedFrame` 换成真正的多传感器时间同步队列，并处理摄像头丢帧、背压、设备故障和进程重启。

## 调用契约

- `LoadBEVFusionDetConfig` 和 `CreateBEVFusionDet` 只在启动时做一次；模型、静态标定改变时重新创建
- `FrameBundle` 包含 Context、模型系 Float32 点云、启用的各路 Host RGB8 图像；真实每路时间戳来自上游，不强行覆盖
- 同一 detector **串行**调用 `Infer`，成功返回才发布 `DetectionResult`；结果为拥有式数据，且 GPU 工作已同步
- 无效输入 / 不支持格式：跳过坏帧、记录错误；`InvalidState`：销毁并重建实例，仍丢弃失败帧
- `DeviceLost` 或其他 GPU 错误：停止、由宿主或进程监管处理，不能假设任何 GPU 错误都能就地恢复
- 不在帧循环中构建模型或读取模型配置
- 示范程序如果丢弃任何帧则最终返回非零，便于自动化验收发现问题；Ctrl-C 正常退出

详细约定见 [数据](../../docs/DATA_SPEC.md)、[API](../../docs/API_SPEC.md) 与 [BEVFusionDet](../../docs/BEVFUSION_DET.md)。
