# 最小 BEVFusionDet 真实推理消费者

独立 CMake 工程，**只从已安装的 Perception SDK v0.3.0 使用公开 API**。
一个进程创建一个检测器，读取一帧已准备好的 BF1111 点云和 RGB 图像，调用一次同步 Infer，打印全部 3D 检测。
此示例使用相邻的 `../bevfusion_det_support/` 作为**仅供示例使用**的 YAML/JPEG 文件读取器；复制到外部工程时应一并复制该目录，SDK 本身不依赖 YAML/JPEG 文件输入。

## 构建

要求安装包含真实 **BEVFusionDet** 后端的 SDK，以及 `yaml-cpp` 和 `libjpeg` 开发包。
只要求该组件，Mock、no-backend 或 CenterPoint-only 包会在 CMake 配置阶段被拒绝。

~~~bash
# 普通安装示例；若通过 DEB 安装，请使用对应 /usr/lib/<triplet>/cmake/Perception
PERCEPTION_DIR="$HOME/.local/perception-sdk/lib/cmake/Perception"
cmake -S examples/minimal_bevfusion_det -B build/minimal-bevfusion-consumer \
  -DCMAKE_BUILD_TYPE=Release -DPerception_DIR="$PERCEPTION_DIR"
cmake --build build/minimal-bevfusion-consumer -j4
ldd build/minimal-bevfusion-consumer/minimal_bevfusion_det | grep libperception
~~~

## 运行一帧（Orin 示例）

准备脚本 `tools/prepare_bevfusion_det_xtreme1.py` 生成 `runtime.yaml` 和带原始文件路径的 `*.frame.yaml`。
`runtime.yaml` 中的 `model_config` 须指向目标设备可用的 Engine 包（FP16/FP32 均可）。

~~~bash
PREPARED=/absolute/path/to/prepared
./build/minimal-bevfusion-consumer/minimal_bevfusion_det \
    "$PREPARED/runtime.yaml" "$PREPARED/1788073655780432093.frame.yaml"
~~~

输出一行帧摘要及所有检测的 class_id、score、中心、尺寸、yaw 与可选速度。
目前 BF1111 不公开可信速度、Tracking ID 或 OCC。
退出码：0 为真实推理成功（可为空检测）；1 为输入、模型、设备或推理错误；2 为用法错误。

## 外部应用移植

关键公开 API 仅为 `LoadBEVFusionDetConfig`、`CreateBEVFusionDet`、
`IBEVFusionDet::Infer(FrameBundle, DetectionResult)`；生产应用应直接把同步后的传感器缓冲区包装成 `FrameBundle`，不需要此示例的 JPEG/YAML 文件读取器。

- 通过相机 ID 关联五个逻辑槽，跳过配置中禁用的槽；RGB8 单平面、Host/HostPinned
- 点云为模型系中的交错 Float32 x,y,z,intensity,has_intensity；Host/HostPinned
- 上游提供真实时间戳、同步、去畸变和运动补偿，不靠修改 frame_id 做坐标转换
- `FrameBundle` 借用上游内存，保证 Infer 返回前不可释放或复用；只有 Status.ok() 才能发布结果
- 模型配置和静态标定只在实例创建时使用；持续流式调用和恢复示例见 `../streaming_bevfusion_det/`

完整模型限制见 `docs/BEVFUSION_DET.md` 和 `docs/API_SPEC.md`。
