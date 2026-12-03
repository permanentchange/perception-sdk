# 示例专属数据适配器（不是 SDK）

`prepared_frame.hpp/.cpp` 属于 **[EXAMPLE ONLY]**，不会随着 `libperception.so` 和 `include/perception/` 一起作为 SDK 公共接口发布。两个独立 BEVFusionDet 示例为了避免重复编写离线读取逻辑，共用这个文件。

## 每个符号属于哪里？

| 符号 | 归属 | 作用 |
|---|---|---|
| `perception::FrameBundle` / `PointCloudView` / `ImageView` | **[SDK API]** | SDK 公开输入类型，仅借用实际点云与图像内存 |
| `perception::BEVFusionDetConfig` / `DetectionResult` / `Status` | **[SDK API]** | SDK 公开配置、输出和错误类型 |
| `bevfusion_example::CameraFrame` / `OwnedFrame` | **[EXAMPLE ONLY]** | 示例内存所有者，保存解码 RGB 和 Float32 点云 |
| `LoadPreparedFrame` / `LoadPreparedJobs` | **[EXAMPLE ONLY]** | 读取工具生成的 YAML、BIN、JPEG，不是 SDK 的文件输入 API |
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
