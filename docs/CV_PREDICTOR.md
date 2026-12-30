# CV 恒速预测与整体组合

`ICVPredictor` 是独立的真实 CPU 算法，不依赖 GRAE、检测器或 GPU。`ICenterPointGRAETrackerCVPredictor` 和 `IBEVFusionDetGRAETrackerCVPredictor` 则分别将检测、GRAE 跟踪和 CV 预测封装为一个 SDK 实例；一次 `Infer` 返回 `DetectionTrackingPredictionResult`，包含检测、带历史的跟踪和未来轨迹。

## 配置与坐标

GRAE 的同一份跟踪 YAML 增加输出历史窗口：

```yaml
history:
  duration_sec: 6.0
```

所有 Tracker 入口使用此配置，默认 6 秒，0 关闭。历史保存每个成功帧的 Header、EgoPose 和完整目标数组；使用真实时间窗口 `[t-duration,t)`，当前帧在 objects 中。包括空帧和窗口内已经消失的 ID。此缓存不改变模型 M、关联、删除或漏检规则。原算法速度直接输出，不附加速度平滑或静止判定。

CV 配置独立于 Tracker，模板为 [deployment.example.yaml](../models/cv_predictor/deployment.example.yaml)：

```yaml
schema_version: 1
kind: cv_predictor
horizon_sec: 6.0
rate_hz: 10.0
```

默认为 +0.1 秒至 +6 秒的 60 个未来采样，不包含当前点。horizon_sec=0 关闭未来；频率须有限且为正。步长 `round(1e9/rate_hz)`、时域 `round(1e9*horizon_sec)` 均以整数纳秒计算，保留不超过时域的完整步数。正时域无采样、不可表示的步长或时间溢出明确拒绝。

CV 使用当前跟踪目标的原生 XY 速度，`p(τ)=(x+vx*τ,y+vy*τ,z)`。已知零速度得到静止轨迹；未知速度保留 ID、points 为空，不伪造零速度。坐标固定在当前 Ego(t)，不预测自车运动，也不表示未来 Ego 坐标。历史各帧仍在各自 Ego 坐标，叠加前须通过位姿变换。CV 不做滤波，不学习加速度、转弯、道路约束或交互行为。

## 公共 C++ 调用

```cpp
#include <perception/centerpoint_grae_cv_predictor.hpp>

perception::CenterPointGRAETrackerCVPredictorConfig config;
auto status = perception::LoadCenterPointVoxelConfig("detector.yaml", config.detector);
if (!status.ok()) return status;
status = perception::LoadGRAETrackerConfig("grae.yaml", config.tracker);
if (!status.ok()) return status;
status = perception::LoadCVPredictorConfig("cv.yaml", config.predictor);
if (!status.ok()) return status;

std::unique_ptr<perception::ICenterPointGRAETrackerCVPredictor> algorithm;
status = perception::CreateCenterPointGRAETrackerCVPredictor(config, algorithm);
if (!status.ok()) return status;
perception::DetectionTrackingPredictionResult result;
status = algorithm->Infer(cloud, context, result);
if (!status.ok()) return status;
// result.detection / result.tracking.objects / result.tracking.history
// result.prediction.objects[i].track_id / points[j].timestamp_ns / position
```

BEVFusion 对应头文件 `perception/bevfusion_det_grae_cv_predictor.hpp`，配置 `BEVFusionDetGRAETrackerCVPredictorConfig`，工厂 `CreateBEVFusionDetGRAETrackerCVPredictor`，调用 `Infer(FrameBundle, result)`。两种组合的配置都为平级 detector、tracker、predictor，前两者设备和 Ego 标识须一致。类别绑定、查询和 Reset 沿用检测跟踪组合。原组合接口继续返回 DetectionTrackingResult，不隐式执行 CV。

独立使用时，创建 `ICVPredictor` 后直接 `Predict(tracking, prediction)`；不需要检测器、位姿、历史或跨帧 Reset。预测结果拥有存储、失败保留旧输出。`PrepareOutput(header,max_objects,temporary)` 为有状态上游准备临时容量；匹配 Header 且输入在容量内时，合法 Predict 成功路径不分配内存。准备后的内容不能作为成功预测发布。

固定组合在跟踪前完成预留，之后通过公共接口调用现有检测跟踪组合及 CV。可恢复失败保留旧输出和上次跟踪状态；若跟踪已成功提交后发现子接口契约违例，进入持续 InvalidState，需成功 Reset 或重建，不能重试并声称已回滚。DeviceLost/检测器失效仍按原组合规则处理。配置、结果结构布局改变，消费者应使用匹配的头文件和库重新编译。

## 构建与安装组件

非 Mock 新构建默认启用 `PERCEPTION_ENABLE_CV_PREDICTOR=ON`；两个预测组合在对应检测器、GRAE 和 CV 全部启用时自动可用，不设独立组合开关。CMake 组件分别为 `CVPredictor`、`CenterPointGRAETrackerCVPredictor`、`BEVFusionDetGRAETrackerCVPredictor`，链接 `Perception::perception`。Mock 与真实 CV 隔离，缺少后端返回 NotSupported，不回退。

独立 CPU 生产构建和安装消费者：

```bash
cmake -S . -B build/cv -DCMAKE_BUILD_TYPE=Release \
  -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF \
  -DPERCEPTION_ENABLE_BEVFUSION_DET=OFF -DPERCEPTION_ENABLE_GRAE_3DMOT=OFF -DPERCEPTION_ENABLE_GRAE_KF=OFF \
  -DPERCEPTION_ENABLE_CV_PREDICTOR=ON \
  -DBUILD_TESTING=OFF -DPERCEPTION_BUILD_EXAMPLES=OFF
cmake --build build/cv -j4
cmake --install build/cv --prefix "$PWD/install-cv"
cmake -S examples/cv_predictor -B build/cv-consumer -DCMAKE_PREFIX_PATH="$PWD/install-cv"
cmake --build build/cv-consumer -j4
build/cv-consumer/cv_predictor_consumer
```

仅需 C++17 和 yaml-cpp，不查找 CUDA、TensorRT、spconv、Protobuf 或 Python。平台脚本以同样五个环境开关选择算法，也支持 CV-only 的普通安装和 DEB。

## Benchmark 与可视化

在目标 GPU 上构建整体链路 demo 后执行；部署文件和 Recording 由应用提供：

```bash
BUILD_DIR=build/release
NUS_ROOT=/path/to/recording_export

python3 tools/centerpoint_grae_cv_predictor/benchmark_centerpoint_grae_cv_predictor.py detector.yaml \
  --tracker-config grae.yaml --predictor-config cv.yaml --nus-root "$NUS_ROOT" \
  --demo "$BUILD_DIR/centerpoint_grae_cv_predictor_demo" --profile

python3 tools/bevfusion_det_grae_cv_predictor/benchmark_bevfusion_det_grae_cv_predictor.py \
  --runtime runtime.yaml --tracker-config grae.yaml --predictor-config cv.yaml --nus-root "$NUS_ROOT" \
  --demo "$BUILD_DIR/bevfusion_det_grae_cv_predictor_demo" --profile

python3 tools/centerpoint_grae_cv_predictor/visualize_centerpoint_grae_cv_predictor.py /path/to/run \
  --range-m 50 --trail-seconds 6 --mp4 --rate 1
python3 tools/bevfusion_det_grae_cv_predictor/visualize_bevfusion_det_grae_cv_predictor.py /path/to/run \
  --range-m 50 --trail-seconds 6 --mp4 --rate 1
```

省略 `--predictor-config` 时使用 6 秒、10 Hz，并在运行目录保存有效 predictor.yaml。仅实现 `--pose-mode planar`，full 明确未实现；不自动分段或按断档 Reset。`--iterations` 仅取连续序列前 N 帧，不循环、不预热。一次完整 Infer 的 pipeline_wall 包括历史快照和 CV 计算；Profile 保留 detector./tracker. 并增加 predictor. 组件。数据读取、序列组织和 JSON 输出在应用层。

结果 JSONL 包含 SDK history 与 predictions；可视化将历史快照按位姿投影为实线，未来轨迹以当前 Ego 坐标绘制为虚线。`--trail-seconds` 只限制显示，不增加 SDK 未保存的历史；旧结果可使用原来的历史累积显示。MP4 按原始时间顺序和间隔播放，`--rate` 仅控制播放速度，与预测 rate_hz 无关。

当前验证状态见 [VALIDATION](VALIDATION.md)。

[GRAEKF](GRAE_KF.md) 提供独立跟踪、两种检测跟踪及其 CV 预测组合；各入口分别使用自己的 *_demo，保留已有输入、历史、MP4 和 --rate。原 GRAE 的行为不变。
