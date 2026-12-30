# 检测结果与 GRAE 跟踪

检测、跟踪及预测离线链路并列提供 benchmark 和可视化。Python 准备元数据、执行清单及统计报告，C++ Demo 读取实际输入并通过共享 SDK 公共接口执行，visualize 只消费已保存结果。两条传感器联合链路各使用一个 SDK 组合实例；已有检测链路单独使用 ITracker。

| 链路 | Python 目录 | C++ Demo |
|---|---|---|
| 已有检测 → GRAE | tools/grae_3dmot | grae_3dmot_demo |
| PCD → CenterPoint → GRAE | tools/centerpoint_grae | centerpoint_grae_demo |
| 原始点云/图像 → BEVFusionDet → GRAE | tools/bevfusion_det_grae | bevfusion_det_grae_demo |
| PCD → CenterPoint → GRAE → CV | tools/centerpoint_grae_cv_predictor | centerpoint_grae_cv_predictor_demo |
| 原始点云/图像 → BEVFusionDet → GRAE → CV | tools/bevfusion_det_grae_cv_predictor | bevfusion_det_grae_cv_predictor_demo |

## 数据与类别

以下新入口针对本地 Recording 导出：sample.json、sample_data.json、ego_pose.json，使用纳秒 timestamp_ns、PCD 文件、recording_token 和 pose_segment。不是官方 nuScenes 微秒/BIN 输入接口。点云用于可视化时应已位于 Ego；CenterPoint 的输入也要求 Ego。已有检测框已经是 Ego 输出，不再转换。

`--pose-mode planar` 为默认且唯一实现，保留原始平移与提取的 yaw，保存原始位姿和近似来源；`full` 明确报未实现。缺失或不匹配的位姿不会用静止假设补齐。只处理一个 Recording、一个 pose segment，时间使用整数并严格递增。长时间断档保留真实 dt，不重置历史；跨 Recording/pose segment 要分别运行，不做自动分段。

纯 GRAE 从部署 YAML 的 object_classes 和 class_mapping 读取人工确认的输入类别。已有检测结果的框格式一致，frame 可为点云绝对路径或采集时间戳，由统一数据集索引关联，不按检测算法分支。重复测量取首次结果，空检测帧保留。

独立 GRAE 部署的 object_classes 必须匹配输入检测的 ID 和名称。组合工厂以检测器 object_classes() 自动绑定 Tracker，覆盖配置副本中的类别表；沿用的 YAML 加载器仍要求有效类别声明，建议填写实际检测类别以便配置检查。显式 class_mapping 必须覆盖实际检测类别名称，值为 car/pedestrian/bicycle/bus/motorcycle/trailer/truck 或 null；不猜测业务语义。不同模型的 ID 不保证同义。配置语义见 [GRAE](GRAE_3DMOT.md#输入类别适配)。

## 公共 C++ 组合接口

CenterPoint 使用 `ICenterPointGRAETracker`，融合检测使用 `IBEVFusionDetGRAETracker`。二者输出 `DetectionTrackingResult`，成员 detection/tracking 均为当前 Ego 的拥有式结果。固定组合通过独立算法的公共接口执行，不读取数据集、不准备位姿、不组织序列。

以下为业务函数内部的调用片段；cloud/context 或 bundle 由调用方提供并在 Infer 返回前保持有效。启动时创建一次实例，后续帧重复 Infer，仅在显式切换序列或定位参考系时 Reset。

```cpp
#include <perception/centerpoint_grae_tracker.hpp>

perception::CenterPointGRAETrackerConfig config;
auto status = perception::LoadCenterPointVoxelConfig("detector.yaml", config.detector);
if (!status.ok()) return status;
status = perception::LoadGRAETrackerConfig("grae.yaml", config.tracker);
if (!status.ok()) return status;

std::unique_ptr<perception::ICenterPointGRAETracker> algorithm;
status = perception::CreateCenterPointGRAETracker(config, algorithm);
if (!status.ok()) return status;

const auto& classes = algorithm->object_classes();
const auto& supported = algorithm->supported_class_ids();
perception::DetectionTrackingResult result;
status = algorithm->Infer(cloud, context, result);
if (!status.ok()) return status; // 仅成功时消费 result.detection / result.tracking。

// 在调用方确认的新序列边界执行；下一帧可开始新的时间和轨迹 ID 生命周期。
status = algorithm->Reset();
if (!status.ok()) return status;
```

融合组合使用同样的生命周期：

```cpp
#include <perception/bevfusion_det_grae_tracker.hpp>

perception::BEVFusionDetGRAETrackerConfig config;
auto status = perception::LoadBEVFusionDetConfig("runtime.yaml", config.detector);
if (!status.ok()) return status;
status = perception::LoadGRAETrackerConfig("grae.yaml", config.tracker);
if (!status.ok()) return status;

std::unique_ptr<perception::IBEVFusionDetGRAETracker> algorithm;
status = perception::CreateBEVFusionDetGRAETracker(config, algorithm);
if (!status.ok()) return status;
const auto& cameras = algorithm->required_camera_ids();
perception::DetectionTrackingResult result;
status = algorithm->Infer(bundle, result); // EgoPose 来自 bundle.context。
if (!status.ok()) return status;
```

双方 device_id 和 ego_frame_id 必须一致。CenterPoint 的 cloud/context Header 必须一致；融合组合沿用 BEVFusionDet 的点云与 Context 约束。每帧必须提供有效 EgoPose；不补静止位姿、不按时间断档重置。检测失败不会调用 Tracker；跟踪失败保留旧联合结果和可恢复的历史状态。检测器失效需重建组合，Reset 只重置跟踪生命周期。完整错误与类别契约见 [API](API_SPEC.md)。

## 准备模型与构建

两个 GRAE Engine 可供各条链路共用；业务类别映射按检测来源分别配置。Engine 必须匹配目标平台与 TensorRT，不能用文件存在代替加载成功。

GRAE 使用单文件部署 YAML：schema_version=1、kind=grae_3dmot、内嵌 model（两个 Engine 及模型契约）、device_id、ego_frame_id、实际 object_classes 和人工确认的 class_mapping，参考 [配置模板](../models/grae_3dmot/deployment.example.yaml)。history、association、lifecycle 控制输出历史窗口、关联与轨迹保留，见 [参数说明](GRAE_3DMOT.md#算法参数)。null 表示主动排除，不能把待确认类别自动当成支持类。检测分数保持原值；GRAE 的建轨和关联门槛属于算法规则，低分框不保证产生轨迹。

按 [构建说明](BUILD_AND_RUN.md) 在独立目录配置：Examples=ON、GRAE=ON；纯跟踪不启用检测器，两条联合链路分别再启用所需检测器。SDK 组合不依赖 Examples 开关，没有额外算法开关。外部应用可请求 CMake 组件 CenterPointGRAETracker 或 BEVFusionDetGRAETracker，并链接 Perception::perception。构建工具目标为对应的 `*_demo`，仅链接共享 SDK。

## Benchmark 入口

```bash
BUILD_DIR=/path/to/build
NUS_ROOT=/path/to/recording_export

# 对两种检测结果分别执行；两份映射配置可不同
python3 tools/grae_3dmot/benchmark_grae_3dmot.py /path/to/grae.yaml \
  --detections-dir /path/to/detector_benchmark --nus-root "$NUS_ROOT" \
  --demo "$BUILD_DIR/grae_3dmot_demo" --profile

python3 tools/centerpoint_grae/benchmark_centerpoint_grae.py /path/to/centerpoint.yaml \
  --tracker-config /path/to/centerpoint_grae.yaml --nus-root "$NUS_ROOT" \
  --demo "$BUILD_DIR/centerpoint_grae_demo" --profile

python3 tools/bevfusion_det_grae/benchmark_bevfusion_det_grae.py \
  --runtime /path/to/bevfusion_runtime.yaml \
  --tracker-config /path/to/bevfusion_grae.yaml --nus-root "$NUS_ROOT" \
  --demo "$BUILD_DIR/bevfusion_det_grae_demo" --profile
```

Python 统一使用 `--demo`，没有旧参数别名。每个入口默认在对应 test_outputs/算法名/benchmark 下生成唯一运行目录；`--output-dir` 指定父目录。Recording 模式默认全部唯一帧、warmup=0，非零 warmup 拒绝；`--iterations N` 仅选择前 N 帧，超过可用数量报错，不循环。联合入口的 `--score-threshold` 只覆盖检测器最终过滤。BEV 可用 `--model-config` 替换 runtime 指向的模型。

读取和转换保持应用层职责：CenterPoint 使用原始 Ego PCD；BEV 使用已确认的 runtime 并直接读取原始 PCD/JPEG/PNG。两条链路从数据集对齐位姿，运行目录保存 inputs.yaml、sequences.yaml；BEV 的 jobs/frame 描述仅引用原始文件，不生成 BIN 或媒体副本。已有检测入口不重新执行检测器。

输出 measurements.jsonl/CSV、report.json、replay.jsonl、配置和 runtime.log。报告只在完整成功后生成。检测失败不 Update，跟踪失败不发布旧结果；非零退出并保留失败输出与日志。计时和公共 Profile 口径见 [Benchmark](BENCHMARK.md#grae-3dmot)。

## 可视化

```bash
python3 tools/grae_3dmot/visualize_grae_3dmot.py /path/to/grae_run \
  --range-m 50 --trail-seconds 6 --mp4 --rate 1
python3 tools/centerpoint_grae/visualize_centerpoint_grae.py /path/to/centerpoint_grae_run \
  --range-m 50 --show-detections --mp4
python3 tools/bevfusion_det_grae/visualize_bevfusion_det_grae.py /path/to/bevfusion_grae_run \
  --range-m 50 --show-detections --mp4
```

默认新建 bev-* 目录，输出 PNG 和 HTML；不执行检测或跟踪。颜色按 ID 稳定分配，显示朝向、类别、分数和已知速度，灰框为可选原始检测。历史中心先进入固定参考系，再变换到当前 Ego；默认最近 6 秒；新结果以 SDK 保存的历史窗口为上限，0 关闭。数据驱动模式引用已有 Ego PCD，不复制传感器文件；无点云的 synthetic/replay 可绘制纯框。

`--frame ID` 可重复指定，筛选只影响显示，不丢弃构建历史所需的之前帧。`--score-threshold` 仅是显示过滤。`--image-size` 和 `--output-dir` 控制新图像输出。

MP4 需要 FFmpeg/libx264，采用兼容 FFmpeg 4.4 的编码方式。按采集时间及真实间隔播放，保留长断档；rate=1 原速、2 两倍速、0.5 半速。最后一帧采用测量序列正间隔中位数，单帧时 0.1 秒。`--reuse-images DIR` 可复用已有 PNG 重试，只与 --mp4 配合，不与 --output-dir 混用；沿用原 --frame 筛选，直接使用原有渲染内容。编码失败保留 PNG、HTML、清单和日志，不覆盖完整视频。

GRAE 内部只做跟踪所需的 XY 恒速预测和有限漏检补偿，不是未来多步轨迹预测模型；未来多步输出由独立 CVPredictor 及两个检测跟踪预测组合提供，见 [CV 预测](CV_PREDICTOR.md)，也不从分数猜测公共接口未提供的 observed/predicted 标记。

## 直接使用 C++ Demo

各个 Demo 均显式选择 --batch 或 --benchmark。batch 支持流式读取联合传感器帧；benchmark 在循环前加载所选输入，循环后写结果。下面是联合 batch 示例：

```bash
"$BUILD_DIR/centerpoint_grae_demo" --batch detector.yaml grae.yaml sequences.yaml new_tracks.jsonl --assume-ego
"$BUILD_DIR/bevfusion_det_grae_demo" --batch runtime.yaml grae.yaml sequences.yaml new_tracks.jsonl
"$BUILD_DIR/grae_3dmot_demo" --batch grae.yaml replay.jsonl new_tracks.jsonl
```

联合 sequences.yaml 格式仍为 sequences 数组，sequence 项含 id、reference_frame_id、frames；每帧含 id、timestamp_ns、可选 sequence_id、ego_pose.translation/rotation。CenterPoint 帧还含 pcd；BEV sequence 项含 jobs，并要求 ID/数量/顺序与传感器 jobs 相同。batch 可处理显式声明的独立序列并在边界 Reset；新 Python Recording 入口只生成一个连续序列。只有旧的显式静止烟测才使用 C++ --static-ego，不能覆盖已有位姿。

真实移动自车、MOT 指标、独立安装库验收和当前验证状态见 [VALIDATION](VALIDATION.md)。

[GRAEKF](GRAE_KF.md) 提供独立跟踪、两种检测跟踪及其 CV 预测组合；各入口分别使用自己的 *_demo，保留已有输入、历史、MP4 和 --rate。原 GRAE 的行为不变。
