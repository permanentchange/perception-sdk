# BEVFusionDet：模型契约与部署

相机 + LiDAR 的 Detection-only 后端，公共接口为 `<perception/bevfusion_det.hpp>`。与预留的 Detection + Occupancy 接口 IBEVFusion 独立。支持 native YX、DepthLSS、标准 SparseEncoder、相机优先 ConvFuser、SECOND/FPN、单层 TransFusion decoder、五维点字段、batch 1、无最终 NMS。模型规格决定相机数、类别数、Query 数和图外参数，不等于支持任意网络结构。

## 模型资产

训练端导出目录包含 `export.yaml` 与四个计算图，文件名由 manifest 指定：

| 图标识 | 源格式 | 部署资产 |
|---|---|---|
| camera | ONNX | assets/camera.engine |
| lidar_sparse | libspconv ONNX | assets/lidar_sparse.onnx |
| bev_features | ONNX | assets/bev_features.engine |
| query_decoder | ONNX | assets/query_decoder.engine |

源契约只接受 `format_version: 2`、`architecture: bevfusion_det`；部署 manifest 只接受 `kind: bevfusion_det`、`deployment_format_version: 2`。V1 或缺失采样轴的 V2 必须重新导出，不能改版本号或补旧常量。

`model_spec` 完整描述点云网格、体素和稀疏形状、图像/特征/BEV 尺寸、归一化、裁剪、Pooling、容量、相机槽、类别及解码规则。特别是 `frustum_axes.x/y/depth` 必须来自模型中的实际 Float32 采样值，而非重新生成 linspace。规格、相机与类别表、图端口的 Rank/各轴 Shape/Dtype、执行计划和 Query 连接必须一致；加载时还核对实际 Engine 与稀疏 ONNX 拓扑。模型类别 ID 为连续模型索引，不按业务名称擅自重映射。

### 目标平台构建

Ubuntu 22.04、兼容的 CUDA/libspconv、TensorRT 10.3+（主版本 10）。在目标 GPU 上先构建 FP32 基线，FP16 单独构建、验收：

~~~bash
EXPORT=/path/to/v2_export
OUT=/path/to/new_model_package
python3 -B tools/build_bevfusion_det_engines.py \
  --source "$EXPORT" --output-dir "$OUT" --precision fp32 \
  --trtexec /usr/src/tensorrt/bin/trtexec
~~~

输出为上述四个资产、`model.yaml` 与三个 Engine 构建日志。部署 manifest 保留 `model_spec`、图、Query 连接和 `source_provenance`。FP32 禁用 TF32；FP16 允许混合精度，普通模块外部 Float32 I/O 和 Int64 Query ID 不变，SparseEncoder 仍用 FP16。

已有 V2 部署 manifest 可由 `convert_bevfusion_det_model.py` 精简，不重建资产。完整参考包和数值对照入口见 [TensorRT 工具](TENSORRT_TOOLS.md)；常规构建不是精度验收。

## 部署配置与公共输入

[models/bevfusion_det/runtime.example.yaml](../models/bevfusion_det/runtime.example.yaml) 是部署配置模板：`model_config` 指向部署 manifest；填入真实标定、坐标和设备参数后使用。

| 项目 | 契约 |
|---|---|
| 点云 | Host/HostPinned 交错 Float32，字段 x/y/z/intensity/has_intensity，允许重排和 stride；输入已在 model_frame_id；容量及体素采样遵循模型规格和实现上限 |
| 图像 | Host/HostPinned 单平面 RGB8，按 model_spec.camera_slots 的 ID 匹配，支持 row stride，不支持 BGR/NV12/Device 图像 |
| 标定 | cameras（Ego 针孔）或 model_calibrations（原生 Float32 4×4 矩阵）二选一；禁用槽显式列入 disabled_camera_ids，保留槽位，图像、深度与 mask 归零 |
| 坐标 | T_ego_from_lidar 为显式竖直刚体变换；输出 Ego FLU，几何中心、m/rad |
| 时间 | 非负时间戳，与 Context 差不超过 max_time_delta_ns；上游同步、去畸变及补偿 |
| 输出 | DetectionResult；不输出 OCC、轨迹或未确认语义的速度 |

输入布局、内存容量及数值必须合法。图像缓冲区覆盖最后一行有效字节即可。不允许通过 clamp 或补最小尺寸修正不合法检测结果。

分数过滤有两层：模型阈值 `model_spec.score_threshold` 为 0/null 时关闭分数过滤，否则严格 score > threshold；按模型 bottom center 做闭区间范围过滤，再转几何中心和 Ego。公共 `score_threshold` 默认 0.3，范围 [0,1]，最终 score >= threshold，设 0 只关闭最终过滤，不改变模型过滤或 Query 排序。

~~~cpp
#include <perception/bevfusion_det.hpp>
perception::BEVFusionDetConfig cfg;
auto status = perception::LoadBEVFusionDetConfig("runtime.yaml", cfg);
std::unique_ptr<perception::IBEVFusionDet> detector;
if (status.ok()) status = perception::CreateBEVFusionDet(cfg, detector);
perception::DetectionResult result;
if (status.ok()) status = detector->Infer(frame, result); // frame: FrameBundle
~~~

实例只创建一次，使用 `required_camera_ids()` 和 `object_classes()` 查询元数据。每帧同步串行 Infer；输入借用、输出拥有，失败保留旧结果。[API](API_SPEC.md) 与 [数据](DATA_SPEC.md) 定义错误及所有权。

## 执行路径与数值约束

~~~text
点云 → GPU Voxelization/VFE → LiDAR SparseEncoder ─┐
   └→ GPU Sparse Depth ─┐                          │
图像 → GPU Bicubic/Normalize → Camera → BEV Pooling ┤
                  实例私有双 Stream / Event 汇合 ──┘
                            ↓
             BEV Features → CPU Top-Q → Query Decoder → Decode
~~~

相机几何、Resize 系数及 Pooling 计划按实例缓存。Voxelization 保留点序与每体素前 max_points 个点；Bicubic 保留两次滤波间的 UInt8 舍入。Sparse Depth 重复像素覆盖写不保证固定仲裁。稀疏 ONNX 的空间参数、残差坐标血缘、Z 折叠及 output_bound 加载时校验；每帧在 libspconv 前传播真实占用坐标、逐节点检查容量，不能用输入体素上限替代中间层容量。不做跨帧流水线调度。

## 示例与验证

独立 CMake 请求 `find_package(Perception 0.3.0 EXACT CONFIG REQUIRED COMPONENTS BEVFusionDet)`，链接 `Perception::perception`。单帧和持续推理见 [minimal](../examples/minimal_bevfusion_det/README.md)、[streaming](../examples/streaming_bevfusion_det/README.md)；YAML/BIN/JPEG/PNG 读取器属于示例而非 SDK。

仓库内两帧 Xtreme1 数据可用于功能烟测（Python 3、NumPy、Pillow、PyYAML）：

~~~bash
BUILD_DIR=/path/to/build
MODEL=/path/to/model.yaml
PREPARED=/path/to/new_prepared_dir
python3 -B tools/prepare_bevfusion_det_xtreme1.py \
  --data-dir tests/data/bevfusion --model-config "$MODEL" --output-dir "$PREPARED"
python3 -B tools/run_bevfusion_det_xtreme1.py \
  --prepared-dir "$PREPARED" --model-config "$MODEL" \
  --demo "$BUILD_DIR/bevfusion_det_demo" --score-threshold 0.3 --keep-library-env
~~~

Xtreme1 有五个标准槽；模型槽名称不一致时显式使用 `--slot-map mapping.yaml`（模型槽 → Xtreme1 槽，一一对应），不按位置猜测。冻结参考 case 按 original_sources 准备 JPEG/PNG，跳过禁用槽并拒绝包外路径。

训练端先执行新版导出器的 check/validate，再分别验收 FP32、FP16 的模块与原始输入整链。SDK 构建和运行不依赖训练仓库。无 GT 的 detections.jsonl、BEV 图及烟测不证明 mAP 或数值等价；安装及性能见 [打包](PACKAGING.md)、[Benchmark](BENCHMARK.md)，实测范围见 [VALIDATION](VALIDATION.md)。
