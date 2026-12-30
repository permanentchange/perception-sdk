# 检测结果与 GRAE 跟踪

三条离线应用链路并列提供 benchmark 和可视化。Python 准备元数据、执行清单及统计报告，C++ Demo 读取实际输入并通过共享 SDK 公共接口执行，visualize 只消费已保存结果。

| 链路 | Python 目录 | C++ Demo |
|---|---|---|
| 已有检测 → GRAE | tools/grae_3dmot | grae_3dmot_demo |
| PCD → CenterPoint → GRAE | tools/centerpoint_grae | centerpoint_grae_demo |
| prepared 点云/图像 → BEVFusionDet → GRAE | tools/bevfusion_det_grae | bevfusion_det_grae_demo |

## 数据与类别

以下新入口针对本地 Recording 导出：sample.json、sample_data.json、ego_pose.json，使用纳秒 timestamp_ns、PCD 文件、recording_token 和 pose_segment。不是官方 nuScenes 微秒/BIN 输入接口。点云用于可视化时应已位于 Ego；CenterPoint 的输入也要求 Ego。已有检测框已经是 Ego 输出，不再转换。

`--pose-mode planar` 为默认且唯一实现，保留原始平移与提取的 yaw，保存原始位姿和近似来源；`full` 明确报未实现。缺失或不匹配的位姿不会用静止假设补齐。只处理一个 Recording、一个 pose segment，时间使用整数并严格递增。长时间断档保留真实 dt，不重置历史；跨 Recording/pose segment 要分别运行，不做自动分段。

纯 GRAE 从部署 YAML 的 object_classes 和 class_mapping 读取人工确认的输入类别。已有检测结果的框格式一致，frame 可为点云绝对路径或采集时间戳，由统一数据集索引关联，不按检测算法分支。重复测量取首次结果，空检测帧保留。

联合 Demo 创建检测器后通过 object_classes() 取得实际输入类别表，再按 GRAE 部署的 class_mapping 映射。映射名称必须覆盖该实际类别表，值为 car/pedestrian/bicycle/bus/motorcycle/trailer/truck 或 null；不猜测 bi、tri、sight 等业务语义。不同模型的 ID 不保证同义。配置语义见 [GRAE](GRAE_3DMOT.md#输入类别适配)。

## 准备模型与构建

两个 GRAE Engine 和 model.yaml 可供三条链路共用；业务类别映射按检测来源分别配置。Engine 必须匹配目标平台与 TensorRT，不能用文件存在代替加载成功。

model.yaml 示例（路径替换为已有 Engine，Profile 必须匹配实际资产）：

```yaml
schema_version: 1
kind: grae_3dmot
spatial_engine: /path/to/engines/grae_spatial.engine
temporal_engine: /path/to/engines/grae_temporal.engine
profiles:
  N: {min: 1, opt: 64, max: 128}
  M: {min: 1, opt: 48, max: 256}
feature_dimension: 128
classes: [car, pedestrian, bicycle, bus, motorcycle, trailer, truck]
```

部署 YAML 使用 model_config、device_id、ego_frame_id、实际 object_classes 和人工确认的 class_mapping，参考 models/grae_3dmot/deployment.example.yaml。null 表示主动排除，不能把待确认类别自动当成支持类。检测分数保持原值；GRAE 的建轨和关联门槛属于算法规则，低分框不保证产生轨迹。

按 [构建说明](BUILD_AND_RUN.md) 在独立目录配置：Examples=ON、GRAE=ON；纯跟踪不启用检测器，两条联合链路分别再启用所需检测器。构建目标为对应的 `*_demo`，仅链接共享 SDK，不直接链接后端对象代码。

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
  --prepared-dir /path/to/bevfusion_prepared \
  --tracker-config /path/to/bevfusion_grae.yaml --nus-root "$NUS_ROOT" \
  --demo "$BUILD_DIR/bevfusion_det_grae_demo" --profile
```

Python 统一使用 `--demo`，没有旧参数别名。每个入口默认在对应 test_outputs/算法名/benchmark 下生成唯一运行目录；`--output-dir` 指定父目录。新 Recording 模式默认全部唯一帧、warmup=0，非零 warmup 拒绝；`--iterations N` 仅选择前 N 帧，超过可用数量报错，不循环。联合入口的 `--score-threshold` 只覆盖检测器最终过滤。BEV 可用 `--model-config` 替换 prepared 模型。

读取和转换保持应用层职责：CenterPoint 使用原始 Ego PCD；BEV 复用现成 prepared runtime/jobs/frame，不重新转换传感器数据。两条链路从数据集对齐位姿，内部准备 sequences.yaml。已有检测入口不重新执行检测器。

输出 measurements.jsonl/CSV、report.json、replay.jsonl、配置和 runtime.log。报告只在完整成功后生成。检测失败不 Update，跟踪失败不发布旧结果；非零退出并保留失败输出与日志。计时和公共 Profile 口径见 [Benchmark](BENCHMARK.md#grae-3dmot)。

## 可视化

```bash
python3 tools/grae_3dmot/visualize_grae_3dmot.py /path/to/grae_run \
  --range-m 50 --trail-seconds 2 --mp4 --rate 1
python3 tools/centerpoint_grae/visualize_centerpoint_grae.py /path/to/centerpoint_grae_run \
  --range-m 50 --show-detections --mp4
python3 tools/bevfusion_det_grae/visualize_bevfusion_det_grae.py /path/to/bevfusion_grae_run \
  --range-m 50 --show-detections --mp4
```

默认新建 bev-* 目录，输出 PNG 和 HTML；不执行检测或跟踪。颜色按 ID 稳定分配，显示朝向、类别、分数和已知速度，灰框为可选原始检测。历史中心先进入固定参考系，再变换到当前 Ego；默认最近 2 秒，0 关闭。数据驱动模式引用已有 Ego PCD，不复制传感器文件；无点云的 synthetic/replay 可绘制纯框。

`--frame ID` 可重复指定，筛选只影响显示，不丢弃构建历史所需的之前帧。`--score-threshold` 仅是显示过滤。`--image-size` 和 `--output-dir` 控制新图像输出。

MP4 需要 FFmpeg/libx264，采用兼容 FFmpeg 4.4 的编码方式。按采集时间及真实间隔播放，保留长断档；rate=1 原速、2 两倍速、0.5 半速。最后一帧采用测量序列正间隔中位数，单帧时 0.1 秒。`--reuse-images DIR` 可复用已有 PNG 重试，只与 --mp4 配合，不与 --output-dir 混用；沿用原 --frame 筛选，直接使用原有渲染内容。编码失败保留 PNG、HTML、清单和日志，不覆盖完整视频。

GRAE 内部只做跟踪所需的 XY 恒速预测和有限漏检补偿，不是未来多步轨迹预测模型；本工具不增加未来轨迹输出，也不从分数猜测公共接口未提供的 observed/predicted 标记。

## 直接使用 C++ Demo

三个 Demo 均显式选择 --batch 或 --benchmark。batch 支持流式读取联合传感器帧；benchmark 在循环前加载所选输入，循环后写结果。下面是联合 batch 示例：

```bash
"$BUILD_DIR/centerpoint_grae_demo" --batch detector.yaml grae.yaml sequences.yaml new_tracks.jsonl --assume-ego
"$BUILD_DIR/bevfusion_det_grae_demo" --batch runtime.yaml grae.yaml sequences.yaml new_tracks.jsonl
"$BUILD_DIR/grae_3dmot_demo" --batch grae.yaml replay.jsonl new_tracks.jsonl
```

联合 sequences.yaml 格式仍为 sequences 数组，sequence 项含 id、reference_frame_id、frames；每帧含 id、timestamp_ns、可选 sequence_id、ego_pose.translation/rotation。CenterPoint 帧还含 pcd；BEV sequence 项含 jobs，并要求 ID/数量/顺序与 prepared jobs 相同。batch 可处理显式声明的独立序列并在边界 Reset；新 Python Recording 入口只生成一个连续序列。只有旧的显式静止烟测才使用 C++ --static-ego，不能覆盖已有位姿。

旧 prepare_grae_tracking_sequence.py 只服务旧 Xtreme1 风格静止烟测，不用于上述 Recording 输入。真实移动自车、MOT 指标、独立安装库验收和当前验证状态见 [VALIDATION](VALIDATION.md)。
