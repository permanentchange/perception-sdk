# Profiling 和 Benchmark

Benchmark 复用正式算法与已有部署资产。检测器默认预热 10 次；single 重复首帧，sequence 按时间或文件顺序测量一次。跟踪使用连续时序，不轮转真实序列。关闭 Profiling 的完整 `infer_wall`（检测）、`update_wall`（独立跟踪）或 `pipeline_wall`（组合）作为主要性能指标。输入读取、实例创建及报告写入不计入单次执行时间。

## 检测输入与默认行为

~~~bash
BUILD_DIR=/path/to/build
NUS_ROOT=/path/to/recording_export

python3 tools/centerpoint_voxel/benchmark.py \
  --config /path/to/config.yaml --nus-root "$NUS_ROOT" \
  --demo "$BUILD_DIR/centerpoint_voxel_demo" --profile

python3 tools/bevfusion_det/benchmark.py \
  --config /path/to/config.yaml --nus-root "$NUS_ROOT" \
  --demo "$BUILD_DIR/bevfusion_det_demo" --profile
~~~

两个入口直接引用原始 PCD/JPEG/PNG，不需要独立准备目录。`--nus-root` 是本地纳秒 Recording，不是官方 nuScenes。CenterPoint 保留互斥的 `--pcd-file`、`--pcd-dir`；其输入须已在 Ego，目录按文件名排序且不递归。BEVFusion 的传感器匹配、标定和预处理约束见 [BEVFusionDet](BEVFUSION_DET.md#4-recording-推理与可视化)。

| 选项 | 检测行为 |
|---|---|
| --config / -c | 唯一完整配置；--score-threshold 覆盖最终输出门槛；保存有效配置，不改原文件 |
| --frame | 可重复指定 ID、点云文件名或唯一 stem；先筛帧，再应用 mode 和 iterations |
| --mode | Recording 默认 sequence，文件/目录默认 single |
| --iterations | sequence 默认全部所选帧一次；显式 N 仅选前 N 帧，不能超过帧数；single 默认重复首帧 100 次 |
| --warmup | 默认 10，总预热调用次数，结果不计入测量；不消耗 sequence 的测量前缀 |
| --profile | 开启公共 CPU/CUDA Event Profile；默认关闭 |
| --demo | 指定真实 C++ Demo；默认 build/release/ 下对应程序 |
| --output | 实际新运行目录；省略时在 test_outputs/算法名/benchmark 下自动创建唯一目录 |
| --keep-library-env | 保留 LD_LIBRARY_PATH/LD_PRELOAD；默认清除，避免混入其他运行库 |

Recording 使用整数纳秒时间排序，重复时间戳、重复点云、非法时刻或缺失文件会拒绝。CenterPoint 不需要定位；BEVFusion 还需 sample/sensor/calibration token 关系，但纯检测同样不要求 EgoPose。`--device-input` 仅用于 CenterPoint，在测量前上传点云，因此不能与 Host 输入的 Infer 时间直接比较。

C++ 在计时前读取、解码所选输入并构造借用 View，测量时保留输入所有者；计时后写结果。输入较长时需容纳所选帧的主机内存，可用 --iterations 缩小范围。报告保存 measurements.jsonl/CSV、report.json、runtime.log、唯一 config.yaml 配置快照及 inputs.yaml；BEVFusion 另保存引用原文件的 jobs/frame 描述。成功检测记录含帧标识、真实 Header、检测框和可选速度；metadata.classes 来自实际检测器，不能跨模型猜 ID。

## 检测可视化

~~~bash
python3 tools/centerpoint_voxel/visualize.py \
  --input /path/to/centerpoint_run --range-m 50 --mp4 --rate 1
python3 tools/bevfusion_det/visualize.py \
  --input /path/to/bevfusion_run --range-m 50 --mp4 --rate 1
~~~

visualize 只消费保存结果，重复测量取同一帧的首次结果。输出 PNG 和 HTML，`--frame` 可筛选；输入点云绘到 Ego，检测框已经在 Ego，不重复变换。新结果用保存的输入索引恢复时间和路径；旧结果保留原描述读取方式。

`--mp4` 额外生成对应算法名的 MP4，需要 FFmpeg/libx264；`--rate` 为有限正播放倍速，默认 1。按采集时间排序，用真实间隔除以 rate，保留长停顿；最后一帧使用源时间间隔正值中位数，单帧采用 0.1 秒。无采集时间的单文件/目录输入不能推测原速视频。

`--reuse-images DIR` 与 --mp4 配合，复用原筛选下的 PNG，不重新绘图；不与 --output 混用。BEVFusion 同时拒绝指定新的显示阈值；CenterPoint 的渲染参数不重新应用。编码兼容 FFmpeg 4.4，使用微秒 PTS、H.264/yuv420p 和偶数补边。已有完整 MP4 不覆盖；失败清理未完成视频，保留图像、HTML、清单与日志。

## BEVFusionDet 阶段

BEVFusionDet 的稀疏网络前置阶段单独统计：

| Profile stage | 含义 |
|---|---|
| `cpu.voxelization_vfe_submit_wait` | CUDA Voxelization/VFE、适用时的 GPU 容量检查及其既有元数据同步 |
| `gpu.sparse_capacity_check` | GPU 动态容量检查，含位图清零与计数；完全静态证明时无此阶段 |
| `cpu.sparse_coordinates_d2h_wait` | 仅 CPU 回退：体素坐标下载、主机缓冲区调整与同步 |
| `gpu.sparse_coordinates_d2h` | 仅 CPU 回退：坐标下载 CUDA Event 区间 |
| `cpu.sparse_capacity_check` | 仅 CPU 回退：精确逐节点容量检查；静态轴映射按实例复用；可与相机 GPU 预处理重叠 |
| `cpu.branch_prepare` | 提前预留 Sparse Depth 工作区、准备双 Stream |
| `cpu.diagnostic_prepare` | 容量通过后的帧计数及可选诊断目录准备 |

GPU 容量路径复用 VFE 元数据同步，不另行下载坐标；gpu.sparse_capacity_check 已包含在对应 VFE 主机 wall 区间。CPU 回退可与 Camera 预处理重叠。Profile stage 缺失表示未执行，不填零；评估端到端收益使用相同输入及配置的 OFF infer_wall。

## GRAE-3DMOT

三套入口分别测量已有检测 → ITracker::Update、ICenterPointGRAETracker::Infer、IBEVFusionDetGRAETracker::Infer，使用对应 `*_demo`。两个联合 Demo 各持有一个 SDK 组合实例。Demo 均链接共享 SDK；构建需要启用对应真实后端及 PERCEPTION_BUILD_EXAMPLES。输入、部署和完整调用见 [检测与跟踪](DETECTION_TRACKING.md)。

```bash
DEPLOY=/path/to/grae.yaml
DEMO=/path/to/build/grae_3dmot_demo
python3 tools/grae_3dmot/benchmark.py --config "$DEPLOY" \
  --detections-dir /path/to/detector_run --nus-root /path/to/recording \
  --demo "$DEMO" --profile

# 构造固定检测数的连续输入，仍执行真实 SDK
python3 tools/grae_3dmot/benchmark.py --config "$DEPLOY" \
  --demo "$DEMO" --objects 64 --warmup 10 --iterations 100
python3 tools/grae_3dmot/benchmark.py --config "$DEPLOY" \
  --demo "$DEMO" --objects 0 --seed-objects 32 --warmup 0 --iterations 15 --profile

# 外部 DetectionResult/EgoPose JSONL，消费真实前缀预热，不轮转
python3 tools/grae_3dmot/benchmark.py --config "$DEPLOY" \
  --demo "$DEMO" --sequence /path/to/replay.jsonl --sequence-id drive_a \
  --warmup 10 --iterations 100
```

--objects/--seed-objects 范围 0..128，实际 Engine 容量更小则失败而不截断。Synthetic 使用静止 Ego、固定目标、100ms 递增时间戳及配置中的首个支持类，Python 生成显式输入，再通过普通 Update 建立状态。种子和预热推进历史但不计入测量。已有 sequence 模式默认 warmup=10、iterations=100；Recording 模式默认 warmup=0、全部唯一帧，不按时间断档重置，--iterations 只截取前缀。--pose-mode 只实现 planar。

GRAE 部署配置为单文件，内嵌 model 与可选 history/association/lifecycle。运行目录保存 config.yaml，Engine 路径转为绝对路径；report.assets 记录部署配置、两个 Engine 和 demo 的指纹，不再读取单独模型 YAML。历史结果目录不迁移，可视化继续读取已有结果。

replay 每行 frame 含 sequence、id、timestamp_ns、sequence_id、frame_id、ego_pose（reference_frame_id、timestamp_ns、translation xyz、rotation wxyz）及 detections（class_id、score、box、可选 velocity）。可选首行 metadata 声明 object_classes/detector_classes，存在时核对类别表；只选择一个连续序列，不使用保存的 tracks 作为输入状态。公共 Profile 不暴露实际 N/M，常规报告不输出这些内部维度或按它们分组，也不以输入/输出数量替代。

独立 GRAE 报告 schema_version=2；SDK 组合报告 schema_version=3，并在 metadata 中记录 composite_api。保存 measurements.jsonl/CSV、replay.jsonl、配置、SHA256、命令、环境和日志。帧中同时保存 detections/tracks 和匹配 EgoPose。`input_detections`、`track_count` 是公开数量。阶段名称使用 tracker.cpu.*、tracker.gpu.*；联合链路另有 detector.*，未执行阶段不填零。可视化继续读取旧联合结果目录。

纯 GRAE FPS=1000/mean(update_ms)，联合 FPS=1000/mean(pipeline_ms)。纯跟踪 update_ms 测量一次公共 Update；联合 pipeline_ms 测量一次组合 Infer，包括必要同步、数据传输和联合结果构建。二者都排除配置、预加载、初始化、公开 Profile 快照复制、结果序列化和报告写入。组合初始化只记录总 initialization_ms；组合的 infer_ms/update_ms 仅在 --profile 开启时从内部子调用计时获得，关闭时省略，不填零。初始化单独记录。主要性能比较使用 OFF 数据；pipeline FPS 不代表含文件读取/解码的传感器端到端吞吐率。

公开 Profile 快照在单次 Update 或组合 Infer 返回后获取，必须 success 且 complete；只使用实际执行的阶段。组合内部通过固定容量记录保留两个子调用 Profile，不通过公开快照接口复制。GRAE 阶段包括 geometry、prediction、features、runtime_validation、spatial_runtime/temporal_runtime、association、track_update、output_geometry；GPU spatial/temporal 是 enqueue 前后 Event 区间，不含显式传输。GPU/CPU 区间可以重叠，不能求和替代完整调用。

这些是源码应用通过共享 SDK 的性能结果，不等同于独立安装包消费者验收；验证边界见 [VALIDATION](VALIDATION.md)。

## 报告含义

- `infer_wall` / `update_wall`：从调用 Infer / Update 到返回的 wall-clock 时间，含必要同步、数据传输和公共结果构建；报告 Mean、Std、Min、Max、P50、P95、P99 和串行 `1000/Mean_ms` FPS。
- `initialization_wall`：实例创建时间，单独统计。
- `cpu.*`：主机线程阶段的 wall-clock 区间；名称含 `submit` / `wait` 时，不表示纯 CPU 算术。
- `gpu.*`：各执行 Stream 上的 CUDA Event 区间，包含调度、等待及队列效应，不等于单纯 Kernel 运行时间。BEVFusionDet 相机/LiDAR 分支可能重叠，`gpu.camera_branch_join` 不是相机计算时间。
- **不得将 CPU/GPU 阶段时间相加当作完整 Infer/Update 时间。** 不同精度、平台、输入位置或 Engine 的数据必须注明口径。
- GPU 测试返回 77/Skipped 不能标为通过；Profiling 不完整或实际 Infer/Update 失败也不得进入成功样本统计。

## C++ Profiling API

默认关闭，按调用线程开启；不改变现有算法的 ABI：

~~~cpp
#include <perception/profiling.hpp>
perception::SetInferenceProfilingEnabled(true);
auto status = detector->Infer(input, result); // 或 tracker->Update(detections, context, tracks);
const auto profile = perception::GetLastInferenceProfile();
perception::SetInferenceProfilingEnabled(false);
~~~

只使用 `status.ok()`、`profile.success` 且 `profile.complete` 的记录。每次 Profiling 应和 OFF 交替对照，同时比较检测或跟踪输出，不能把设备状态波动误认为加速或计时成本。目标平台测试范围和尚缺的验收见 [验证状态](VALIDATION.md)。

两种固定组合沿用相同 API，algorithm 分别为 CenterPointGRAETracker、BEVFusionDetGRAETracker。Profile 的 wall_ms 是组合总区间；子阶段 name 带 detector./tracker. 前缀。各组件 cpu 的 call 表示整个子调用，profile_wall 表示子算法自身 Profile 区间，其余名称沿用子算法。固定容量不足时 complete=false；关闭 Profile 后快照为空。

BEVFusionDet 图像阶段统计 `gpu.images_h2d` 与 `gpu.image_fused_preprocess`；不分解逻辑矫正和缩放。诊断 CPU 参考输出不能用于性能测量。

检测跟踪预测入口见 [CVPredictor](CV_PREDICTOR.md)。一次组合 Infer 的 pipeline_wall 包括历史快照和未来外推，文件读取和 JSON 写出在计时外。Profile 保留 detector./tracker. 并增加 predictor. 前缀；predictor.extrapolation 是 CPU CV 计算。MP4 的 --rate 只影响播放速度，未来采样频率由 CV YAML 的 rate_hz 决定。

[GRAEKF](GRAE_KF.md) 提供独立跟踪、两种检测跟踪及其 CV 预测组合；各入口分别使用自己的 *_demo，保留已有输入、历史、MP4 和 --rate。原 GRAE 的行为不变。
