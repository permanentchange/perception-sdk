# 示例专属数据适配器（不是 SDK）

`prepared_frame.hpp/.cpp` 属于 **[EXAMPLE ONLY]**，不会随着 `libperception.so` 和 `include/perception/` 一起作为 SDK 公共接口发布。最小/流式示例、BEVFusionDet Demo 的三个模式和 BEV→GRAE 组合示例共用这个读取器。

## 每个符号属于哪里？

| 符号 | 归属 | 作用 |
|---|---|---|
| `perception::FrameBundle` / `PointCloudView` / `ImageView` | **[SDK API]** | SDK 公开输入类型，仅借用实际点云与图像内存 |
| `perception::BEVFusionDetConfig` / `DetectionResult` / `Status` | **[SDK API]** | SDK 公开配置、输出和错误类型 |
| `bevfusion_example::CameraFrame` / `OwnedFrame` | **[EXAMPLE ONLY]** | 示例内存所有者，保存解码 RGB 和 Float32 点云 |
| `LoadPreparedFrame` / `LoadPreparedJobs` | **[EXAMPLE ONLY]** | 读取工具生成的 YAML、BIN、JPEG/PNG，不是 SDK 的文件输入 API |
| `OwnedFrame::View` | **[EXAMPLE ONLY]** | 用已有内存地址构建 SDK 的 `FrameBundle`，不转移所有权 |
| `Require` / `PrintDetections` | **[EXAMPLE ONLY]** | Status 异常包装与控制台输出；不属于 SDK |
| 上游实时帧数据、结果发布 | **[APP INTEGRATION]** | 真实应用自行实现，用采集/同步缓冲区替代上述文件读取 |

关键内存关系：

~~~text
OwnedFrame（EXAMPLE ONLY，拥有 vector 内存）
    └── View（EXAMPLE ONLY，借用指针）
          └── FrameBundle（SDK API，输入描述）
                └── IBEVFusionDet::Infer（SDK API）
                      └── DetectionResult（SDK API，拥有输出）
~~~

`OwnedFrame` 的内存必须活到同步 `Infer` 返回，期间不得改写或释放。生产环境完全可以不依赖此目录，直接从真实采集缓冲区构造 `FrameBundle`。相机 ID、时间、像素格式、字段名、坐标系仍应满足 SDK 公开契约，而不是按文件名臆测。

## 时间与文件兼容

frame YAML 的 timestamp_ns 用于 Context；lidar_timestamp_ns 和各 images[].timestamp_ns 分别保留采集时刻。旧格式缺少独立时刻时才回退到 Context 时刻，不强行覆盖已提供的传感器时间。View 的 sequence 参数用于 Context 和点云序号；SDK 根据配置检查同步范围。

BIN 为连续 Float32 XYZIH，JPEG/PNG 解码为单平面 RGB8；相对路径从所属 frame/jobs YAML 目录解析，配置禁用的相机不读文件。所有者移动后重新构造 View；借用期间不修改或移动存储。LoadPreparedJobs 只读取 ID 和 frame 路径，不负责 Batch 的 phase/warmup/repeat/summary；Batch 保留自身 jobs 元数据解析。
