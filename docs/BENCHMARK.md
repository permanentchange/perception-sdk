# Profiling 和 Benchmark

Benchmark 复用正式算法与已有部署资产。默认预热 10 次、测量 100 次；检测器的 single 模式重复首个选中帧、sequence 模式按所选顺序轮转，iterations 是总调用次数（不是循环次数）。跟踪使用连续时序，不轮转真实序列。关闭 Profiling 的完整 `infer_wall`（检测）或 `update_wall`（跟踪）作为主要性能指标。输入读取、实例创建及报告写入不计入单次执行时间。

## CenterPointVoxel

~~~bash
python3 -B tools/centerpoint_voxel/benchmark_centerpoint_voxel.py \
  /path/deployment.yaml --pcd-file /path/pointcloud.pcd \
  --demo /path/build/centerpoint_voxel_demo \
  --mode single --warmup 10 --iterations 100

# 已有 Ego 点云按文件名排序逐帧轮转；仅扫描当前目录的 .pcd
python3 -B tools/centerpoint_voxel/benchmark_centerpoint_voxel.py \
  /path/deployment.yaml --pcd-dir /path/pcd_dir \
  --demo /path/build/centerpoint_voxel_demo --mode sequence --profile

# 本地 Recording 导出按 sample_data.json 的纳秒时间戳排序
python3 -B tools/centerpoint_voxel/benchmark_centerpoint_voxel.py \
  /path/deployment.yaml --nus-root /path/recording_export \
  --demo /path/build/centerpoint_voxel_demo --mode sequence --iterations 236
~~~

`--pcd-file`、`--pcd-dir`、`--nus-root` 必须且只能指定一个；部署 YAML 保留为第一个位置参数。该 Python 入口只接受 PCD。C++ demo 仍支持显式 Float32 字段的 BIN 输入，见 [CenterPoint](CENTERPOINT_VOXEL.md)。

`--nus-root` 读取根目录的 `sample_data.json` 数组，从 `filename` 选择 `.pcd`，跳过图像和 `valid: false` 记录。相对路径以导出根目录解析，绝对路径直接使用；按 `timestamp_ns`（非负 int64 整数或十进制字符串）升序排列，同时间戳保持元数据顺序，多段 Recording 按全局时间排序。空序列、非法时间戳、重复路径或缺失文件会在创建输出目录前报错。此入口针对本地纳秒时间戳的 PCD 导出，不解释官方 nuScenes 的微秒时间戳或 BIN 布局。

示例中的 236 是测量总次数，实际运行应按需要设置；完整测量一遍使用选中帧数。`single` 仅重复排序后的第一帧，`sequence` 按选定顺序轮转。报告保存输入选项及实际执行的绝对路径顺序，已有可视化脚本按测量顺序显示。

PCD 读取在 Infer 外；`--device-input` 将点云预上传，测量不含 H2D，不能直接与 Host 输入的 Infer 时间等同。

CenterPoint 可视化复用已保存的检测结果，默认生成 BEV PNG 和 HTML 浏览页；`--mp4` 额外生成 `centerpoint_voxel.mp4` 并在 HTML 中加入播放器：

~~~bash
python3 -B tools/centerpoint_voxel/visualize_centerpoint_voxel.py \
  /path/benchmark_run --range-m 50 --mp4 --rate 1
~~~

`--rate` 是视频播放速度，默认 `1` 为原速，`2` 为两倍速，`0.5` 为半速，必须为有限正数。MP4 从 `report.json` 的 `options.nus_root` 定位原始 `sample_data.json`，匹配选中点云的整数纳秒时间戳并按采集时间排序；每帧使用第一次测量结果，支持现有 `--frame` 筛选。视频帧间隔为采集时间差除以 `rate`，保留 Recording 间的真实停顿，不以文件名或推理耗时决定播放节奏。最后一帧显示时间采用源序列正时间间隔的中位数除以 `rate`，源序列只有一帧时采用 `0.1 / rate` 秒。

视频导出要求原始元数据仍可访问，并且选中帧的时间戳可匹配且互不重复；不具备这些信息的 PCD 文件/目录 benchmark 不能推测原速时间线。仅在使用 `--mp4` 时需要 PATH 中的 FFmpeg 和 `libx264` 编码器；编码使用 concat 提供图片顺序，通过 `settb`/`setpts` 滤镜设置微秒时间戳，不使用新版 concat 的逐文件 `option` 指令。输出为可变帧率 H.264/yuv420p，采用偶数尺寸补边和 faststart，支持 FFmpeg 4.4 的参数接口。输出目录保留 `video*.ffconcat`、`video*.filter` 和 `ffmpeg*.log`；编码失败保留 PNG、HTML 和日志，清理未完成的视频。不加 `--mp4` 时保持原有输出行为，`--rate` 不改变 PNG 或检测结果。

已有 PNG 可以直接重试编码，无需重新绘图：

~~~bash
python3 -B tools/centerpoint_voxel/visualize_centerpoint_voxel.py \
  /path/benchmark_run --mp4 --rate 1 --reuse-images /path/benchmark_run/bev-existing
~~~

`--reuse-images` 指向已有 BEV 输出目录，必须与 `--mp4` 一起使用，不能与 `--output-dir` 混用。需要沿用原来的 `--frame` 筛选；直接使用保存的 PNG 内容，不重新应用范围、分数阈值或图像尺寸。重试保留旧的编码清单与日志，为新文件添加编号；已有完整 MP4 不覆盖。

## BEVFusionDet

先用 [Xtreme1 或本地 Recording 准备工具](BEVFUSION_DET.md#4-数据准备和推理) 生成 `runtime.yaml` 与 `jobs.yaml`。可用重复的 `--frame ID` 选择检测输入子集，按 jobs 顺序执行：

~~~bash
python3 -B tools/bevfusion_det/benchmark_bevfusion_det.py \
  --prepared-dir test_outputs/bevfusion_det/prepared \
  --model-config test_outputs/bevfusion_det/fp16/model.yaml \
  --demo /path/build/bevfusion_det_demo \
  --score-threshold 0.3 --mode sequence \
  --warmup 10 --iterations 100

# 逐阶段 CPU/GPU 诊断：额外增加 --profile
~~~

工具默认清除 LD_LIBRARY_PATH/LD_PRELOAD；需保留已配置的 CUDA/TensorRT/SDK 库路径时加 `--keep-library-env` 并核对实际加载版本。每轮生成独立报告目录（report.json、measurements.csv、measurements.jsonl、runtime.log）；测量 JSONL 含检测结果。可视化使用 BEVFusionDet 批处理入口，不参与 Benchmark。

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

三套入口分别测量已有检测 → Update、CenterPoint Infer → Update、BEVFusionDet Infer → Update，使用对应 `*_demo`。Demo 均链接共享 SDK，通过公共接口执行；构建需要启用对应真实后端及 PERCEPTION_BUILD_EXAMPLES，不直接链接算法对象代码。输入、部署和完整调用见 [检测与跟踪](DETECTION_TRACKING.md)。

```bash
DEPLOY=/path/to/grae.yaml
DEMO=/path/to/build/grae_3dmot_demo
python3 tools/grae_3dmot/benchmark_grae_3dmot.py "$DEPLOY" \
  --detections-dir /path/to/detector_run --nus-root /path/to/recording \
  --demo "$DEMO" --profile

# 构造固定检测数的连续输入，仍执行真实 SDK
python3 tools/grae_3dmot/benchmark_grae_3dmot.py "$DEPLOY" \
  --demo "$DEMO" --objects 64 --warmup 10 --iterations 100
python3 tools/grae_3dmot/benchmark_grae_3dmot.py "$DEPLOY" \
  --demo "$DEMO" --objects 0 --seed-objects 32 --warmup 0 --iterations 15 --profile

# 外部 DetectionResult/EgoPose JSONL，消费真实前缀预热，不轮转
python3 tools/grae_3dmot/benchmark_grae_3dmot.py "$DEPLOY" \
  --demo "$DEMO" --sequence /path/to/replay.jsonl --sequence-id drive_a \
  --warmup 10 --iterations 100
```

--objects/--seed-objects 范围 0..128，实际 Engine 容量更小则失败而不截断。Synthetic 使用静止 Ego、固定目标、100ms 递增时间戳及配置中的首个支持类，Python 生成显式输入，再通过普通 Update 建立状态。种子和预热推进历史但不计入测量。已有 sequence 模式默认 warmup=10、iterations=100；新的 Recording 模式默认 warmup=0、全部唯一帧，不按时间断档重置，--iterations 只截取前缀。--pose-mode 只实现 planar。

replay 每行 frame 含 sequence、id、timestamp_ns、sequence_id、frame_id、ego_pose（reference_frame_id、timestamp_ns、translation xyz、rotation wxyz）及 detections（class_id、score、box、可选 velocity）。可选首行 metadata 声明 object_classes/detector_classes，存在时核对类别表；只选择一个连续序列，不使用原 tracks 作为历史。公共 Profile 不暴露实际 N/M，常规报告不再输出这些内部维度或按它们分组，也不以输入/输出数量替代。

报告 schema_version=2，保存 measurements.jsonl/CSV、replay.jsonl、配置、SHA256、命令、环境和日志。帧中同时保存 detections/tracks 和匹配 EgoPose。`input_detections`、`track_count` 是公开数量。阶段名称使用 tracker.cpu.*、tracker.gpu.*；联合链路另有 detector.*，未执行阶段不填零。

纯 GRAE FPS=1000/mean(update_ms)，联合 FPS=1000/mean(pipeline_ms)。infer_ms/update_ms 分别仅圈对应的公共调用，包含 SDK 所需同步和传输，排除配置、预加载、初始化、Profile 快照复制、结果序列化和报告写入。pipeline_ms 是 Infer 到 Update 完成的真实串行 wall，包含二者之间的 Header 校验；开启 Profile 时还包含中间 detector Profile 快照复制。初始化单独记录。Profile 会带来观测开销，主要性能比较使用 OFF 数据；不要把 pipeline FPS 当作含文件读取/解码的传感器端到端吞吐率。

Profile 快照在各次调用后分别获取，必须 success 且 complete；只使用实际执行的阶段。GRAE 阶段包括 geometry、prediction、features、runtime_validation、spatial_runtime/temporal_runtime、association、track_update、output_geometry；GPU spatial/temporal 是 enqueue 前后 Event 区间，不含显式传输。GPU/CPU 区间可以重叠，不能求和替代完整调用。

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

BEVFusionDet 图像阶段统计 `gpu.images_h2d` 与 `gpu.image_fused_preprocess`；不分解逻辑矫正和缩放。诊断 CPU 参考输出不能用于性能测量。
