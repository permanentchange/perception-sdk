# BEVFusionDet：模型与部署

Detection-only 相机 + LiDAR 后端，接口为 `<perception/bevfusion_det.hpp>`。支持 native YX、DepthLSS、标准 SparseEncoder、相机优先 ConvFuser、SECOND/FPN、单层 TransFusion decoder、五维点字段及 batch 1。输出为 Ego DetectionResult，无最终 NMS，不发布未确认语义的速度或 OCC。

## 1. 模型资产

仅支持 V2：训练导出源包使用 `format_version: 2`、`architecture: bevfusion_det`；目标平台部署 manifest 使用 `kind: bevfusion_det`、`deployment_format_version: 2`。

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
"$PY_DEPLOY" -B tools/bevfusion_det/build_bevfusion_det_engines.py \
  --source "$BF_EXPORT" --output-dir "$BF_MODEL" \
  --precision fp16 --trtexec "$TRTEXEC" --device "$DEVICE" \
  --workspace-mib 2048 --optimization-level 3
~~~

使用 `--precision fp32` 和另一个输出目录可构建 FP32 基线。两个精度均禁用 TF32；FP16 允许运算混合精度，外部 Float32 I/O 与 Int64 Query ID 不变，libspconv 始终使用 FP16 SparseEncoder。三个 Engine 构建日志及 `model.yaml` 与资产一起生成。工具不执行推理，输出目录须不存在；不要将 sparse ONNX 传给 trtexec。

已有合规 V2 部署包直接使用 `model.yaml` 及其相对资产，无需重新导出或转换。

## 3. Runtime 配置和输入

复制 [runtime.example.yaml](../models/bevfusion_det/runtime.example.yaml) 并填写真实标定及模型路径。模型张量与几何契约由部署 manifest 提供；每路相机的预处理策略由 runtime 明确配置。

| 字段 | 约束 |
|---|---|
| model_config | V2 部署 manifest；相对 runtime YAML 或绝对路径 |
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
- 配置改变须重新创建实例。目标尺寸必须与模型/Engine 输入一致；`model.yaml` 不决定预处理策略。

已有合规 V2 模型资产无需重建。旧 runtime 的坐标字段和旧相机结构通过以下离线命令迁移；运行时拒绝旧字段及新旧混用：

~~~bash
python3 tools/bevfusion_det/migrate_bevfusion_det_runtime.py \
  --runtime old/runtime.yaml --output runtime.current.yaml
~~~

迁移仅将 model_frame_id 改名为 point_cloud_frame_id、T_ego_from_lidar 改名为 T_ego_from_point_cloud，保留坐标名称与外参数值，不把 lidar 自动改成 ego。新版 cameras/source/preprocessing 原样保留；旧相机结构按已有规则展开已确认的 K′、Crop 和 Normalize。工具不覆盖输入和已有输出，也不核实标定是否属于当前 Recording。新版相机结构仅做字段改名时不需要读取模型资产；旧相机结构仍需模型中的旧预处理元数据。

公共 C++ 成员采用相同新名称，消费者需更新源码并使用匹配的头文件与库重新编译。仅改坐标字段名称不改变推理数值；若同时迁移旧相机预处理，直接重采样与原多阶段 Bicubic 数值不同，需重新验收检测精度。

## 4. 数据准备和推理

数据准备工具需要 Python 3、NumPy、PyYAML、Pillow。生成 `runtime.yaml`、`jobs.yaml`、帧 YAML、Float32 XYZIH 点文件；帧清单引用图像文件，移动源数据后需更新路径或重新准备。使用新输出目录。

### Xtreme1 样例

~~~bash
BF_PREPARED="$BF_OUT/xtreme1-prepared"
"$PY_DEPLOY" -B tools/bevfusion_det/prepare_bevfusion_det_xtreme1.py \
  --data-dir tests/data/bevfusion --model-config "$BF_MODEL/model.yaml" \
  --output-dir "$BF_PREPARED" --device "$DEVICE" --score-threshold 0.3
~~~

适用同时间戳命名的 PCD/JPEG/相机标定 JSON。新部署 manifest 使用 `--preprocess-config runtime.yaml` 提供各槽的 preprocessing；旧 manifest 仅在离线数据准备时可展开原训练规则。相机槽不同时提供 `--slot-map`（模型槽 → Xtreme1 camera_image_N）。生成的单位 T_ego_from_point_cloud 仅用于模型坐标与 Ego 等价的烟测；真实部署需核对坐标与标定。

### 本地 nuScenes 风格 Recording

支持本地 Recording `sample.json`、`sample_data.json`、`sensor.json`、`calibrated_sensor.json` 及 `samples/LIDAR/`、各物理相机目录。通过 token 和显式文件路径关联，按 frame_index 排序，保留独立纳秒时间戳；不是官方 nuScenes 微秒/BIN 格式。

~~~bash
BF_PREPARED="$BF_OUT/recording-prepared"
"$PY_DEPLOY" -B tools/bevfusion_det/prepare_bevfusion_det_nus.py \
  --dataset-root /absolute/path/to/recording_exported \
  --runtime /absolute/path/to/confirmed-runtime.yaml \
  --model-config "$BF_MODEL/model.yaml" \
  --output-dir "$BF_PREPARED" --device "$DEVICE" --score-threshold 0.3
~~~

使用 [runtime 模板](../models/bevfusion_det/runtime.example.yaml) 和 Recording 本身已确认的标定。点云可以已在 Ego，也可以使用独立坐标系；两个 frame ID 不要求同名或固定为 ego，T_ego_from_point_cloud 必须为合法的平移与 Yaw 变换。工具复用 PCD 解析器（剔除非有限 XYZ），有效 XYZ 原样输出，不应用外参、范围过滤或下采样，不处理 EgoPose。SDK 根据 runtime 计算相机几何和 Ego 检测输出。工具不从 PCD VIEWPOINT 或缺失的 LiDAR 标定推断外参，鱼眼 JPEG/PNG 原样供 SDK。

默认 BF1111 槽位 0–4 对应 CAM_BACK、CAM_FRONT、CAM_FRONT_EXT、CAM_LEFT、CAM_RIGHT。其他布局使用 `--slot-map`（模型槽 → 物理目录）及匹配 runtime；文件引用有歧义可提供 `--sensor-map`（物理目录 → sensor token）。默认全部 Sample；`--start`、`--count` 选择连续子序列，`--expected-frames` 可核对总数。另输出 `camera_slot_map.yaml` 和前最多 20 帧的 `jobs_smoke.yaml`。

### 推理与可视化

两种 prepared 输入使用同一批处理/可视化入口：

~~~bash
"$PY_DEPLOY" -B tools/bevfusion_det/run_bevfusion_det_xtreme1.py \
  --prepared-dir "$BF_PREPARED" --demo "$BF_BUILD/bevfusion_det_demo" \
  --output-dir "$BF_OUT/detections" --score-threshold 0.3 \
  --range-m 20 --keep-library-env
~~~

输出 detections.jsonl、运行配置及每帧 `*.bev.png`。名称包含 xtreme1 的运行器亦接受上述 Recording prepared 契约。性能测量使用 [Benchmark](BENCHMARK.md)，不把图像读盘或可视化计入 Infer。

## 5. 严格数值验证

在开发构建中使用 `bevfusion_det_module_probe`、`bevfusion_det_api_test`、`bevfusion_det_demo`。离线验证另需 NumPy、PyYAML、Pillow、SciPy、ONNX Runtime 等；先检查训练侧完整源包及参考数据，如有 validation/run_checks.py 则按导出包说明执行。

~~~bash
# 仅在目标部署目录尚无 source/ 时复制完整冻结源包。
test ! -e "$BF_MODEL/source" && cp -a -- "$BF_EXPORT" "$BF_MODEL/source"
"$PY_DEPLOY" -B tools/bevfusion_det/validate_bevfusion_det_runtime.py \
  --package "$BF_MODEL" --build-dir "$BF_BUILD" \
  --output-dir "$BF_OUT/verify-fp16" --device "$DEVICE"
~~~

检查 `validation-report.json`：

- `isolated_acceptance_passed`：固定参考输入的模块、预处理、Geometry/Pooling、Query、Decode 对照。
- `strict_end_to_end_acceptance_passed`：原始输入整链要求相同 Query 候选集合、类别及数量，位置/尺寸误差 ≤0.02 m、Yaw ≤0.02 rad、分数 ≤0.001（最终阈值设为 0）。
- `stage3_complete`：以上两项均通过（工具现有报告字段）。非零退出不算验收；FP32/FP16 各自验证。

新部署 manifest 的冻结验证需提供 `--preprocess-config runtime.yaml`（针孔参考相机的明确配置）。诊断输出额外包含 `images_reference.npy` 和 `image_sampling.yaml`；旧图像参考差异独立报告。若只运行冻结 case，可用 `prepare_bevfusion_det_cases.py --package ... --output-dir ... --device ...`，将生成的 config/frame 交给 Demo；参考 NPZ 不作为公共推理输入。无 GT 的检测/可视化烟测不等于严格数值或 mAP。当前证据见 [VALIDATION](VALIDATION.md)。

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
auto status = perception::LoadBEVFusionDetConfig("runtime.yaml", cfg);
std::unique_ptr<perception::IBEVFusionDet> detector;
if (status.ok()) status = perception::CreateBEVFusionDet(cfg, detector);
perception::DetectionResult result;
if (status.ok()) status = detector->Infer(frame, result); // FrameBundle
~~~

只创建一次实例，查询 required_camera_ids()/object_classes()，按 [API](API_SPEC.md) 串行调用和处理失败。独立消费者见 [最小示例](../examples/minimal_bevfusion_det/README.md)、[连续推理](../examples/streaming_bevfusion_det/README.md) 及 [打包](PACKAGING.md)。
