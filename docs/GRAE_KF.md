# GRAEKF：GRAE 关联与卡尔曼状态估计

`IGRAEKFTracker` 是独立的有状态跟踪算法，继承 `ITracker`。它复用 GRAE 模型契约与 Engine，使用 KF 在每帧融合预测和观测；原 `CreateGRAETracker` 的行为保持不变。

## 状态与执行顺序

```text
原始 DetectionResult + FrameContext
  → 转换到连续固定参考系
  → KF 按真实 dt 预测所有保留轨迹
  → 原始检测与 KF 预测轨迹构建 GRAE 特征
  → Spatial/Temporal 推理 → 类别约束及两阶段关联
  → 匹配轨迹用原始检测校正；新轨迹初始化；漏检轨迹只预测
  → 转换当前 Ego 输出、准备历史快照 → 一次提交全部状态
```

状态为 `[x,y,vx,vy]`，协方差为 4×4，均使用双精度。运动平面是 EgoPose 指定的连续参考系 XY，Z、尺寸和朝向保留最近匹配检测值。框中心 XY 与物理速度来自后验状态，转换到当前 Ego 后发布。有效位姿、严格递增时间、类别适配及倾斜框拒绝规则沿用 GRAE。

默认只观测位置，速度从位置序列估计。新轨迹内部以零速度均值和较大不确定性初始化，对外保持未知速度；第二次匹配并完成位置校正后发布估计速度。开启检测速度观测时，使用检测器原始速度；首帧有速度即可初始化为已知，缺失时仅用位置。位置差分速度不重复进入观测。

空检测也推进 KF 先验和不确定性，但不执行校正。沿用 GRAE 的漏检输出策略：默认只在有效检测非空时输出连续漏检第 1 帧的预测目标；关联内部轨迹仍按生命周期保留。默认最多保留 11 次连续漏检，第 12 次删除。

KF、协方差、ID、Feature、生命周期、时间和历史一并提交。可恢复失败保留状态及旧输出，允许同时间戳重试；Reset 清空上述状态，健康 Runtime 无需重载 Engine。历史默认 6 秒，记录当时发布的滤波结果，不回写过去快照。完整历史和坐标语义见 [数据契约](DATA_SPEC.md)。

## 单文件配置与调参

使用 [配置模板](../models/grae_kf/deployment.example.yaml)：`schema_version: 1`、`kind: grae_kf`，内嵌 model，并包含设备、Ego、业务类别、class_mapping、history、association 和 lifecycle。GRAE 与 GRAEKF 配置的 kind 不可混用。模型维度、类别顺序及 N/M Profile 必须匹配原 Engine，不需要因本次改动重新转换模型。

新增的 kalman 分组全部可省略，默认：

```yaml
kalman:
  acceleration_std_mps2: 2.0
  position_measurement_std_m: 0.3
  velocity_measurement_std_mps: 1.0
  initial_position_std_m: 0.3
  initial_velocity_std_mps: 5.0
  use_detection_velocity: false
```

所有标准差必须有限、大于零，且平方能表示为正有限 double。初始位置方差使用 initial_position_std_m²；未知速度使用 initial_velocity_std_mps²，检测速度初始化使用 velocity_measurement_std_mps²。单位分别为 m、m/s 和 m/s²。配置未知键、重复键、非法参数明确拒绝，失败保留原配置/实例。

状态转移矩阵 F 使用当前真实 dt；令 `B=[(dt²/2)I₂; dt I₂]`，过程噪声 `Q=acceleration_std_mps2² × B×Bᵀ`。位置和可选速度分别使用各自标准差的平方作为观测协方差。调大位置观测噪声通常减少位置抖动、增加跟随延迟；调大加速度过程噪声通常更快响应机动。默认值是起始调参值，效果需实际序列验收。滤波不做静止分类、速度强制归零、额外 EMA 或马氏距离门控。

## 源码与依赖

KF 代码直接改编并融入 SDK 私有模块，来源为 `hmartiro/kalman-cpp@6b1df697f672f897c2ac897b20a1cd7ef675f3e6`。保留作者及 [MIT 许可证](../third_party/licenses/kalman-cpp.LICENSE)，许可证随 SDK 安装。改编为固定尺寸矩阵、分离预测/校正、dt 相关 Q、线性方程求解和 Joseph 协方差更新；不使用 OpenCV，不依赖外部 kalman-cpp 源码目录或构建产物。

GRAEKF 与原 GRAE 各自维护关联决策和状态，通过家族内部模型组件共享模型验证、推理、特征、坐标适配与匈牙利求解机制。两者不引用对方的私有实现。

`PERCEPTION_ENABLE_GRAE_KF` 在非 Mock 新构建默认 ON，Mock 默认 OFF。支持原 GRAE 关闭而仅启用 GRAEKF。GRAEKF-only 需要 CUDA Runtime、TensorRT 10.3+（major 10）、yaml-cpp 和 Eigen3，不要求检测器、NVCC、spconv 或 Protobuf。生产构建关闭 BUILD_TESTING 和 PERCEPTION_BUILD_EXAMPLES；开启测试不会向 SDK 链接被禁用的算法。

## 公共 C++ 接入

```cpp
#include <perception/grae_kf.hpp>
perception::GRAEKFTrackerConfig config;
auto status = perception::LoadGRAEKFTrackerConfig("grae_kf.yaml", config);
if (!status.ok()) return status;
std::unique_ptr<perception::IGRAEKFTracker> tracker;
status = perception::CreateGRAEKFTracker(config, tracker);
if (!status.ok()) return status;
perception::TrackingResult tracks;
status = tracker->Update(detections, context, tracks);
if (!status.ok()) return status;
```

四种整体接口为 ICenterPointGRAEKFTracker、IBEVFusionDetGRAEKFTracker、ICenterPointGRAEKFTrackerCVPredictor、IBEVFusionDetGRAEKFTrackerCVPredictor。对应头文件分别为 centerpoint_grae_kf_tracker.hpp、bevfusion_det_grae_kf_tracker.hpp、centerpoint_grae_kf_cv_predictor.hpp、bevfusion_det_grae_kf_cv_predictor.hpp，均位于公共 perception 目录。

组合配置为平级 detector、tracker，以及 CV 组合的 predictor。工厂名称为 Create 加接口去掉开头 I；查询、输入、Reset、类别绑定和失败行为沿用原组合。检测跟踪返回 DetectionTrackingResult，带 CV 的返回 DetectionTrackingPredictionResult。CV 使用滤波后的中心、速度，不读取或更改 KF 协方差；默认未来 6 秒、10 Hz、共 60 点，首次速度未知时 points 为空。

安装组件为 GRAEKFTracker 和上述四个组合名称去掉开头 I，链接 Perception::perception。组合要求对应检测器、GRAEKF，以及需要时的 CV 同时启用；无独立组合开关，缺少后端返回 NotSupported，不回退 Mock。

## Benchmark、可视化与视频

```bash
BUILD_DIR=build/release
NUS_ROOT=/path/to/recording_export

# 已有检测结果 → GRAEKF
python3 tools/grae_kf/benchmark_grae_kf.py grae_kf.yaml \
  --detections-dir /path/to/detector_run --nus-root "$NUS_ROOT" \
  --demo "$BUILD_DIR/grae_kf_demo" --profile

# CenterPoint 检测 → GRAEKF
python3 tools/centerpoint_grae_kf/benchmark_centerpoint_grae_kf.py detector.yaml \
  --tracker-config grae_kf.yaml --nus-root "$NUS_ROOT" \
  --demo "$BUILD_DIR/centerpoint_grae_kf_demo" --profile

# BEVFusionDet 检测 → GRAEKF
python3 tools/bevfusion_det_grae_kf/benchmark_bevfusion_det_grae_kf.py \
  --runtime runtime.yaml --tracker-config grae_kf.yaml --nus-root "$NUS_ROOT" \
  --demo "$BUILD_DIR/bevfusion_det_grae_kf_demo" --profile

# 检测 → GRAEKF → CV（同样提供 BEVFusionDet 对应入口）
python3 tools/centerpoint_grae_kf_cv_predictor/benchmark_centerpoint_grae_kf_cv_predictor.py detector.yaml \
  --tracker-config grae_kf.yaml --nus-root "$NUS_ROOT" --predictor-config cv.yaml \
  --demo "$BUILD_DIR/centerpoint_grae_kf_cv_predictor_demo" --profile

python3 tools/centerpoint_grae_kf_cv_predictor/visualize_centerpoint_grae_kf_cv_predictor.py /path/to/run \
  --range-m 50 --trail-seconds 6 --mp4 --rate 1
```

五个工具目录为 grae_kf、centerpoint_grae_kf、bevfusion_det_grae_kf、centerpoint_grae_kf_cv_predictor、bevfusion_det_grae_kf_cv_predictor；每个目录都有 benchmark_目录名.py 和 visualize_目录名.py，对应 目录名_demo。省略 --predictor-config 使用默认 CV 配置。

Recording 使用真实时间，仅实现 --pose-mode planar；full 明确未实现，不按断档自动 Reset。报告区分独立 GRAEKF 和各组合；Profile 包含 kalman_predict、kalman_correct，组合继续使用 detector./tracker./predictor. 前缀。历史实线、未来虚线、MP4 采集时间与 --rate 播放语义沿用现有工具。输入读取、序列、序列化和可视化留在应用层。

当前实现尚未编译或运行测试、GPU 推理、视频编码；不宣称平滑效果或性能已经验收。状态以 [VALIDATION](VALIDATION.md) 为准。
