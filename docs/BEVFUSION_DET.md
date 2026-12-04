# BEVFusionDet：部署与输入

**BEVFusionDet 是五路相机 + LiDAR 的 Detection-only 后端。** 公共头文件为 `<perception/bevfusion_det.hpp>`；独立的 `IBEVFusion`（Detection + Occupancy）尚无真实后端。本实现只支持其固定的五相机模型和张量图，不是任意 BEVFusion 的通用执行器。

## 模型与环境

- 目标设备：Ubuntu 22.04 x86_64 NVIDIA GPU 或 Jetson Orin；TensorRT **10.3+、主版本 10**，兼容的 CUDA、libspconv 与 GPU 架构。
- 资产：三个 TensorRT Engine（camera、bev_features、query_decoder）、一个 libspconv ONNX（lidar_sparse）以及轻量 `model.yaml`。Engine 应在目标设备/相容环境构建。
- 模型配置需声明 `kind: bevfusion_det`、`deployment_format_version: 1`、五个相机槽、类别、固定 Tensor 名/Shape/类型及 BEV→Query 连接。运行时同时验证真实 Engine 与 YAML、固定算法布局的完整 Rank/各轴 Shape，不能仅凭元素数量相同接受轴重排，**不自动下载、重建或替换模型资产**。
- 可复用已有模型配置；如为旧的完整导出 YAML，可用 `tools/convert_bevfusion_det_model.py --model-config /path/model.yaml --output /path/runtime-model.yaml` 转为轻量配置。

在目标设备上从已有 ONNX 导出构建 Engine（此命令不进行参考数值验收）：

~~~bash
EXPORT=/path/to/onnx_export
OUT="$PWD/test_outputs/bevfusion_det"
python3 -B tools/build_bevfusion_det_engines.py \
  --source "$EXPORT" --output-dir "$OUT/fp16" --precision fp16 \
  --trtexec /usr/src/tensorrt/bin/trtexec
~~~

FP16 允许 TensorRT 混合精度，Camera/BEV/Query 的 I/O 仍为 Float32（Query IDs 为 Int64）；LiDAR SparseEncoder 继续使用 FP16。FP32/FP16 表示普通 TensorRT 模块的构建精度。其他构建选项和数值验证见 [TensorRT 工具](TENSORRT_TOOLS.md)。

## 配置、输入和输出

部署 YAML 模板见 `models/bevfusion_det/runtime.example.yaml`。必须填写真实标定和模型路径，不应直接运行空模板。

CPU reference 与 GPU 入口共用输入描述检查：拒绝未知内存/标量类型、非法或重叠字段、短 Buffer 及溢出的容量计算。图像只需覆盖 `(height-1)*row_stride+width*3` 字节，最后一行无需尾部 padding。即将发布的检测若包含非正尺寸、非法 score 或其他违反公共结果契约的数据，返回 InferenceFailed 并保留旧结果，不通过 clamp 或补最小尺寸修正。

| 项目 | 约定 |
|---|---|
| 点云 | Host/HostPinned，交错 Float32 命名字段 `x,y,z,intensity,has_intensity`，允许非默认字段顺序与 stride；最多 10,000,000 点；必须已位于 `model_frame_id` |
| 图像 | 五路逻辑槽 `camera_image_0` … `camera_image_4`；Host/HostPinned 单平面 RGB8，允许 row stride；不支持 BGR/NV12/Device 图像 |
| 标定 | 选择 `cameras`（Ego 针孔参数）或 `model_calibrations`（Float32 原生矩阵），不能混用；禁用相机必须显式列入 `disabled_camera_ids` |
| 坐标 | `T_ego_from_lidar` 显式提供模型到 Ego 的竖直刚体变换；输出为 Ego FLU，框中心单位 m，yaw 单位 rad |
| 时间 | 时间戳非负且与 Context 的差不超过 `max_time_delta_ns`；上游负责同步、去畸变与运动补偿，SDK 不进行隐式配准 |
| 分数 | 最终 `score_threshold` 默认 0.3、范围 [0,1]；设 0.0 关闭最终过滤。不改变 Query 排序，也不执行最终 NMS |
| 输出 | `DetectionResult`；速度字段暂不可用，不伪造零速度；成功返回已同步，失败保留旧输出 |

非有限点、错误强度标志、容量超限或不可用的相机槽会按各自契约拒绝。禁用槽的 mask 与图像/深度数据归零。

~~~cpp
#include <perception/bevfusion_det.hpp>
perception::BEVFusionDetConfig cfg;
auto status = perception::LoadBEVFusionDetConfig("runtime.yaml", cfg);
std::unique_ptr<perception::IBEVFusionDet> detector;
if (status.ok()) status = perception::CreateBEVFusionDet(cfg, detector);
perception::DetectionResult result;
if (status.ok()) status = detector->Infer(frame, result);  // frame: FrameBundle
~~~

同实例串行调用；输入仅借用，输出拥有存储。输入校验错误可重试，GPU 执行失败可能要求重建实例。详细契约见 [API](API_SPEC.md) 与 [数据](DATA_SPEC.md)。

## 当前推理路径

~~~text
GPU 点云过滤与 Voxelization/VFE ───→ LiDAR SparseEncoder ───┐
                    └→ GPU Sparse Depth ─→ Camera Encoder ─→ BEV Pooling ─┤
   GPU Bicubic/Normalize 五路图像 ────────────────┘                     │
                          两个实例私有 Stream / Event 汇合 ──────────────┘
                                       ↓
                             BEV Features → CPU Top-200 Query
                                       ↓
                             Query Decoder → Detection Decode
~~~

相机几何、Resize 系数和 Pooling 计划按实例缓存。Voxelization 保留点序与每体素前十点规则；图像 Bicubic 保留两次滤波间的 UInt8 舍入。Sparse Depth 对重复像素使用覆盖写，不保证固定仲裁。每次 `Infer` 同步完成，不进行跨帧流水线调度。

## 外部 C++ 消费者与持续推理

建议先阅读 [Examples：SDK 公共 API 与示例辅助代码的边界](../examples/README.md)，然后阅读对应的最小或流式示例。示例里的 `LoadPreparedFrame` / `OwnedFrame::View` / `PrintDetections` 都不是 SDK 公共 API；`FrameBundle` / `IBEVFusionDet::Infer` 才是公开接口。


独立工程应只依赖已安装 SDK 的 `Perception::perception` 和公共头文件 `<perception/bevfusion_det.hpp>`。
新示例不引用算法私有 CUDA/TensorRT 源码：

- `examples/minimal_bevfusion_det/`：真实 prepared 帧的单次 `Infer(FrameBundle, DetectionResult)`，打印全部检测
- `examples/streaming_bevfusion_det/`：一次创建 `IBEVFusionDet` 后按 `jobs.yaml` 轮转、串行持续调用 `Infer`，展示借用输入生命周期、失败帧处理、`InvalidState` 重建与 SIGINT 停止
- 两者共用 `examples/bevfusion_det_support/` 的**示例专属** YAML/JPEG 输入读取器；真实传感器应用应换成自己的采集和同步队列，不将此文件协议当作 SDK API

独立 CMake 须通过 `find_package(Perception 0.3.0 EXACT CONFIG REQUIRED COMPONENTS BEVFusionDet)` 请求真实后端。
读取配置/实例创建只做一次；每个已同步帧构造借用 `FrameBundle`，Infer 成功后消费拥有式检测输出。
上游必须保证点云和图像在调用期间有效且不可变；失败时不能发布保留的旧结果。

安装包本机验证请使用 `tests/installed_bevfusion_det_consumer.py`：从真实 DEB 解包到全新目录、独立编译这两个消费者、确认动态库来自该包，然后对目标设备 Engine 和真实 Xtreme1 帧执行单帧与两轮流式推理。命令见 [DEB 打包](PACKAGING.md)。

## 两帧真实数据烟测

仓库的 `tests/data/bevfusion/` 包含点云、图像和标定测试输入；准备过程只转换为 demo 格式，不修改源文件。需要 Python 3、NumPy、Pillow、PyYAML：

~~~bash
BUILD_DIR="$PWD/build/orin-bevfusion-release"  # 改为实际构建目录
OUT="$PWD/test_outputs/bevfusion_det"
python3 -B tools/prepare_bevfusion_det_xtreme1.py \
  --data-dir tests/data/bevfusion \
  --model-config "$OUT/fp16/model.yaml" \
  --output-dir "$OUT/prepared"
python3 -B tools/run_bevfusion_det_xtreme1.py \
  --prepared-dir "$OUT/prepared" --model-config "$OUT/fp16/model.yaml" \
  --demo "$BUILD_DIR/bevfusion_det_demo" --score-threshold 0.3 \
  --keep-library-env
~~~

生成独立的 `detections.jsonl` 和 `*.bev.png`。这一测试**没有真值标注**，仅用于接口、几何和完整推理烟测，不得代替精度验收。性能命令见 [Benchmark](BENCHMARK.md)，已记录范围见 [验证状态](VALIDATION.md)。
