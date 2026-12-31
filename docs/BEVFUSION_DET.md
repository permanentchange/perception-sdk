# BEVFusionDet：模型与部署

Detection-only 相机 + LiDAR 后端，接口为 `<perception/bevfusion_det.hpp>`。支持 native YX、DepthLSS、标准 SparseEncoder、相机优先 ConvFuser、SECOND/FPN、单层 TransFusion decoder、五维点字段及 batch 1。输出为 Ego DetectionResult，无最终 NMS，不发布未确认语义的速度或 OCC。

## 1. 模型资产

仅支持 V2：训练导出源包使用 `format_version: 2`、`architecture: bevfusion_det`；目标配置使用 schema_version: 2、kind: bevfusion_det；model 内声明 deployment_format_version: 2。

| 图 | 源资产 | 部署资产 |
|---|---|---|
| camera | ONNX | assets/camera.engine |
| lidar_sparse | libspconv ONNX | assets/lidar_sparse.onnx |
| bev_features | ONNX | assets/bev_features.engine |
| query_decoder | ONNX | assets/query_decoder.engine |

完整源包包含 `export.yaml`、四个计算图；严格验证另需冻结原始输入、参考张量及验证元数据（`validation/`），推荐保留源包 SHA256SUMS 和 provenance。模型声明网格、体素、采样轴、图端口、预处理、容量、槽位、类别、Query 与解码；`frustum_axes.x/y/depth` 必须是训练模型实际的 Float32 采样值。加载器核对 Engine 端口和稀疏 ONNX 拓扑。不可手写猜测模型规格、用其他模型参数补齐或仅改版本号。

## 2. 构建与部署

按 [构建与安装](BUILD_AND_RUN.md) 在目标 GPU 配置 CUDA、TensorRT、libspconv、Protobuf、Eigen3、yaml-cpp；开发示例还需 JPEG/PNG 库。仅构建 BEVFusionDet 的例子（Orin 改用 `install_orin.sh`）：

~~~bash
PERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF \
  PERCEPTION_ENABLE_BEVFUSION_DET=ON PERCEPTION_ENABLE_GRAE_3DMOT=OFF \
  PERCEPTION_ENABLE_GRAE_KF=OFF PERCEPTION_ENABLE_CV_PREDICTOR=OFF \
  BUILD_TESTING=ON PERCEPTION_BUILD_EXAMPLES=ON bash install_x86_64.sh
~~~

在 SDK 根目录设置通用路径（替换为实际导出目录、构建目录和目标机 trtexec）：

~~~bash
BF_EXPORT=/absolute/path/to/v2/export
BF_BUILD=/absolute/path/to/sdk/build
BF_OUT="$PWD/test_outputs/bevfusion_det"
TRTEXEC=/absolute/path/to/trtexec
DEVICE=0
PY_DEPLOY=python3
BF_MODEL="$BF_OUT/fp16"
~~~

使用目标机兼容的 Python 3/PyYAML、trtexec 构建。配置 CUDA/TensorRT 动态库环境见 [构建指南](BUILD_AND_RUN.md)。

~~~bash
"$PY_DEPLOY" -B tools/bevfusion_det/deploy.py \
  --input "$BF_EXPORT" --config /path/to/confirmed_template.yaml --output "$BF_MODEL" \
  --precision fp16 --trtexec "$TRTEXEC" --device "$DEVICE" \
  --workspace-mib 2048 --optimization-level 3
~~~

使用 `--precision fp32` 和另一个输出目录可构建 FP32 基线。两个精度均禁用 TF32；FP16 允许运算混合精度，外部 Float32 I/O 与 Int64 Query ID 不变，libspconv 始终使用 FP16 SparseEncoder。三个 Engine 构建日志及 唯一 `config.yaml` 与资产一起生成。工具不执行推理，输出目录须不存在；不要将 sparse ONNX 传给 trtexec。

已有 V2 部署资产通过 [显式配置迁移](CONFIGURATION.md#一次性迁移) 合入新单文件，无需重建 Engine。

## 3. Runtime 配置和输入

已有匹配资产时，参考 [完整五相机鱼眼样例](../models/bevfusion_det/config.example.yaml)，更新资产路径并核对实际标定、预处理与坐标。构建其他模型时，复制 [通用部署模板](../models/bevfusion_det/config.template.yaml) 并填写 runtime 中的真实标定和预处理；deploy.py 从源 export 生成 model 模块，输出完整 config.yaml。schema_version: 2、kind: bevfusion_det；model 包含图、model_spec、类别和槽位，下面的字段位于 runtime。

| 字段 | 约束 |
|---|---|
| device_id | 进程可见的 CUDA Device ID，非负 |
| point_cloud_frame_id | 输入点云坐标系名称；与 PointCloudView.header.frame_id 一致 |
| ego_frame_id | Context 和公共检测结果的 Ego FLU 坐标系名称 |
| T_ego_from_point_cloud | 输入点云坐标 → Ego；[tx,ty,tz,qw,qx,qy,qz]，m、单位四元数；保持 upright Z |
| max_time_delta_ns | 非负 int64；各传感器实际时刻与 Context 的最大差 |
| cameras | 每路相机独立配置实际 source、标定、preprocessing；所有启用槽必须有配置 |
| disabled_camera_ids | 模型已声明槽位；至少保留一个相机，禁用槽按模型 mask 处理 |
| score_threshold | 最终分数门槛 [0,1]，默认 0.3；0 仅关闭最终过滤 |
| diagnostic_directory | 可选中间张量输出目录；不要用于性能测量 |

`FrameBundle` 点云须已在 point_cloud_frame_id，采用 Host/HostPinned 布局，包含 Float32 x、y、z、intensity、has_intensity（末项为 0 或 1）；point_count>0、stride 20..4096 字节，容量遵循 model_spec 与实现上限。图像支持 Host/HostPinned RGB8、合法 row stride，按 camera_id 匹配槽位；不支持 BGR/NV12/Device 图像。启用槽缺失为输入错误。统一参考时刻、同步、点云去畸变/运动补偿由上游负责；不接受非空 camera_alignments。具体契约见 [DATA_SPEC](DATA_SPEC.md)。

### 点云坐标和输出坐标

两个 frame ID 用于标识与匹配，可以使用应用自定义名称。改名不改变 XYZ；输入必须已经符合模型训练时的轴向与原点，模型范围、网格和解码参数均在输入点云坐标系表达。Context 的 frame ID 必须匹配 ego_frame_id；成功输出沿用 Context Header，并以 Ego 表达检测框。

点云已在 Ego 时，例如自车坐标系名为 vehicle：

~~~yaml
point_cloud_frame_id: vehicle
ego_frame_id: vehicle
T_ego_from_point_cloud: [0, 0, 0, 1, 0, 0, 0]
~~~

点云使用独立坐标系时，填写实测的平移与 Yaw 外参。下面仅演示字段形式和变换方向：

~~~yaml
point_cloud_frame_id: lidar
ego_frame_id: vehicle
T_ego_from_point_cloud: [1.0, 0.0, 0.5, 1, 0, 0, 0]
~~~

SDK 不先把点云转换到 Ego 再送入模型。它使用 `p_ego = T_ego_from_point_cloud * p_point_cloud` 转换最终框中心与朝向；常规相机标定通过 `T_point_cloud_from_camera = inverse(T_ego_from_point_cloud) * T_ego_from_camera` 进入点云坐标系。BEV 可视化使用同一外参转换点云后叠加已经在 Ego 的检测框。

### 相机标定与在线鱼眼矫正

- `source`：实际 RGB8 输入宽高、`model: pinhole` 或 `opencv_fisheye`、原始内参，鱼眼另提供 D；`T_ego_from_camera` 是光学坐标到 Ego 的变换。
- `preprocessing.undistort`：鱼眼必需，指定逻辑矫正宽高、显式 K′ 或 `balance`（[0,1]）与可选正值 `fov_scale`；两种内参来源互斥。矫正旋转为单位矩阵。已矫正针孔输入省略此项。
- `crop`：逻辑矫正坐标系中的 left/top/width/height，可省略（全幅）；`resize`：明确目标宽高、bilinear、可选 antialias（默认 true）；`normalize`：RGB8 单位 mean/std。
- 冻结针孔参考资产可在同一相机条目下使用 `native_calibration` 三个原生 row-major Float32 矩阵（cam2img、cam2lidar、lidar2img），不再重复填写 source.intrinsic 和外参。这里的 lidar 指输入点云坐标系；矩阵名称沿用模型资产契约。
- 初始化计算 K′、Crop/Resize augmentation、稀疏深度/Frustum/Pooling 几何及最终输出采样表。GPU 直接以加权双线性重采样、一次 RGB8 舍入、Float32 Normalize 输出 CHW；不生成逻辑中间图像。几何保留模型原 augmentation 约定，采样使用半像素中心。抗混叠按原图局部覆盖自适应选点，超过实现资源预算拒绝而非静默减采样。
- 配置改变须重新创建实例。目标尺寸必须与模型/Engine 输入一致；model 模块不决定预处理策略。

已有合规 V2 模型资产无需重建。旧 runtime 的坐标字段和旧相机结构通过以下离线命令迁移；运行时拒绝旧字段及新旧混用：

~~~bash
python3 tools/migrate_config.py --kind bevfusion_det \
  --config old/runtime.yaml --output new/config.yaml
~~~

迁移会内嵌旧 model_config 指向的模型契约，并将运行字段放入 runtime。旧坐标字段显式改名为 point_cloud_frame_id、T_ego_from_point_cloud，保留数值；相机配置沿用已声明的预处理，不猜测当前 Recording 标定。迁移要求旧模型描述可读取，完整流程见 [配置规范](CONFIGURATION.md#一次性迁移)。

公共 C++ 成员采用相同新名称，消费者需更新源码并使用匹配的头文件与库重新编译。仅改坐标字段名称不改变推理数值；若同时迁移旧相机预处理，直接重采样与原多阶段 Bicubic 数值不同，需重新验收检测精度。

## 4. Recording 推理与可视化

不需要单独的数据准备步骤。提供已有 V2 模型、已确认的 runtime 和原始 Recording 根目录：

~~~bash
BUILD_DIR=/path/to/build
NUS_ROOT=/path/to/recording_export
RUNTIME=/path/to/config.yaml

python3 tools/bevfusion_det/benchmark.py \
  --config "$RUNTIME" --nus-root "$NUS_ROOT" \
  --demo "$BUILD_DIR/bevfusion_det_demo" --profile

python3 tools/bevfusion_det/visualize.py \
  --input /path/to/benchmark_run --range-m 50 --mp4 --rate 1
~~~

这是本地纳秒 Recording 格式：根目录包含 sample、sample_data、sensor、calibrated_sensor JSON 表及 samples/ 下的 PCD、JPEG/PNG；不是官方 nuScenes 微秒/BIN 接口。相机和 LiDAR 按 token 关系关联。标定和预处理始终来自 runtime，数据集只用于确定原始文件及采集时间。

`--nus-root` 默认按真实时间完整处理一次。`--iterations N` 只处理前 N 帧，超出数量报错；`--mode single` 默认重复首帧 100 次。检测预热默认 10 次。`--frame ID` 可重复选择时间戳 ID；`--score-threshold` 仅覆盖最终输出门槛，省略时保留 runtime 值。模型契约直接包含在 config 的 model 模块中。测量口径见 [Benchmark](BENCHMARK.md)。

相机槽与物理目录同名时直接匹配；模型槽为 camera_image_0..4 时，默认依次匹配 CAM_BACK、CAM_FRONT、CAM_FRONT_EXT、CAM_LEFT、CAM_RIGHT。其他布局显式提供 `tools.recording.slot_map` 内嵌映射（模型槽 → 物理目录）；文件关联有歧义时可用 `tools.recording.sensor_map`（物理目录 → sensor token）。当前 Recording 适配器要求启用全部模型相机；缺失、重复、标定变化或超出时间容差均拒绝，不自动插值或补帧。

C++ 直接读取 ASCII/未压缩 binary PCD 和原始图像。XYZ 必须为 Float32；intensity/has_intensity 支持 Float32 或 UInt8。缺少 intensity 时补 intensity=0、has_intensity=0；只有 intensity 时补 has_intensity=1。过滤非有限 XYZ，保持其他点的原始顺序和数值，检查有效点的有限强度与二值标志；没有有效点则报错。额外受支持标量字段可跳过，压缩 PCD 不支持。图像在 C++ 解码为 RGB8，实际尺寸必须与 runtime.source 一致，鱼眼几何处理仍由 SDK 根据 runtime 执行。

输出目录保存 config.yaml、inputs.yaml、jobs.yaml、frames/ 文件描述、measurements.jsonl/CSV、report.json 和 runtime.log。所有描述均引用原始传感器文件，不复制数据、不写点云 BIN、不创建软链接；因此后续重放和绘图仍需原文件可访问。报告在成功完成后生成。

visualize 只读保存结果，不执行推理；可附加显示阈值，不能恢复推理时已过滤的检测。PNG/HTML 默认写入新目录；MP4 按采集时间播放，`--rate 1` 为原速，`--reuse-images` 可直接重试编码。旧 benchmark 的 jobs/frame 描述和保存结果仍可读取。仅绘图不要求重新加载 Engine。

检测加跟踪直接使用同一 runtime 和原始 Recording，见 [检测与跟踪](DETECTION_TRACKING.md)。文件读取属于应用层；业务端直接构造 FrameBundle，不依赖上述清单格式。

## 5. 严格数值验证

在开发构建中使用 `bevfusion_det_module_probe`、`bevfusion_det_api_test`、`bevfusion_det_demo`。离线验证另需 NumPy、PyYAML、Pillow、SciPy、ONNX Runtime 等；先检查训练侧完整源包及参考数据，如有 validation/run_checks.py 则按导出包说明执行。

~~~bash
# 仅在目标部署目录尚无 source/ 时复制完整冻结源包。
test ! -e "$BF_MODEL/source" && cp -a -- "$BF_EXPORT" "$BF_MODEL/source"
"$PY_DEPLOY" -B tools/bevfusion_det/validate.py \
  --input "$BF_MODEL" --config /path/to/pinhole_reference_config.yaml --build-dir "$BF_BUILD" \
  --output "$BF_OUT/verify-fp16" --device "$DEVICE"
~~~

检查 `validation-report.json`：

- `isolated_acceptance_passed`：固定参考输入的模块、预处理、Geometry/Pooling、Query、Decode 对照。
- `strict_end_to_end_acceptance_passed`：原始输入整链要求相同 Query 候选集合、类别及数量，位置/尺寸误差 ≤0.02 m、Yaw ≤0.02 rad、分数 ≤0.001（最终阈值设为 0）。
- `stage3_complete`：以上两项均通过（工具现有报告字段）。非零退出不算验收；FP32/FP16 各自验证。

冻结验证必须提供一份完整的 `--config`（模型契约与针孔参考相机的明确配置），--input 只承载冻结参考数据。诊断输出额外包含 `images_reference.npy` 和 `image_sampling.yaml`；旧图像参考差异独立报告。若只运行冻结 case，可用 `prepare_cases.py --input ... --config ... --output ... --device ...`，将生成的 config/frame 交给 Demo；参考 NPZ 不作为公共推理输入。无 GT 的检测/可视化烟测不等于严格数值或 mAP。当前证据见 [VALIDATION](VALIDATION.md)。

## 6. 执行路径与容量

~~~text
点云 → Voxelization/VFE + 稀疏容量检查 → LiDAR SparseEncoder ─┐
           └→ Sparse Depth ────┐                             │
图像 → Fused Image Preprocess → Camera → BEV Pooling ┤
                            私有双 Stream / Event 汇合 ──────┘
                                          ↓
         BEV Features → D2H Local Scores / CPU Top-Q → Query Decoder → Decode
~~~

加载时按照稀疏 ONNX 节点拓扑编译容量计划。逐节点 `output_bound` 与占用上界比较（SubM 保持坐标占用，普通卷积受网格及合法输出数限制）；可静态证明的节点无需逐帧精确检查。直接使用 VFE 坐标的动态检查在 GPU 用位图精确去重计数，与 VFE 元数据共用同步；需要传播中间坐标或超出 GPU 计划预算时完整 CPU 精确检查（图像预处理/Sparse Depth 可提前提交与 CPU 重叠）。

只有容量通过才提交 Camera Encoder 和 SparseEncoder；超限拒绝，不截断坐标、不变更模型 ROI。Camera 先排队，使其与 LiDAR SparseEncoder 的提交/执行重叠；融合前使用 Event 等待 Camera 完成。单帧最终同步，不做跨帧流水线。

保留点序及每体素前模型规定数量的点，融合图像采样保留最终 RGB8 舍入，Sparse Depth 重复像素覆盖顺序不保证确定性。CPU/GPU 阶段有重叠、不能相加；详见 [Benchmark](BENCHMARK.md)。

## 7. C++ 接入

~~~cpp
#include <perception/bevfusion_det.hpp>
perception::BEVFusionDetConfig cfg;
auto status = perception::LoadBEVFusionDetConfig("config.yaml", cfg);
std::unique_ptr<perception::IBEVFusionDet> detector;
if (status.ok()) status = perception::CreateBEVFusionDet(cfg, detector);
perception::DetectionResult result;
if (status.ok()) status = detector->Infer(frame, result); // FrameBundle
~~~

只创建一次实例，查询 required_camera_ids()/object_classes()，按 [API](API_SPEC.md) 串行调用和处理失败。独立消费者见 [最小示例](../examples/minimal_bevfusion_det/README.md)、[连续推理](../examples/streaming_bevfusion_det/README.md) 及 [打包](PACKAGING.md)。
