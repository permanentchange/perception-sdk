# Profiling 和 Benchmark

Benchmark 复用已有 C++ demo、模型和输入，不训练、不导出模型。默认预热 10 次，测量 100 次；关闭 Profiling 的完整 `infer_wall` 作为主要性能指标。读取文件、创建 Detector、绘图及写报告不计入 `Infer`。

## CenterPointVoxel

~~~bash
python3 -B tools/benchmark_centerpoint_voxel.py \
  /path/deployment.yaml /path/pointcloud.pcd \
  --demo /path/build/centerpoint_voxel_demo \
  --mode single --warmup 10 --iterations 100

# 已有 Ego 点云按文件夹排序逐帧轮转；可加入 --profile
python3 -B tools/benchmark_centerpoint_voxel.py \
  /path/deployment.yaml /path/pcd_dir --mode sequence --profile
~~~

PCD 读取在 Infer 外；`--device-input` 将点云预上传，测量不含 H2D，不能直接与 Host 输入的 Infer 时间等同。BIN 用 `--fields` 声明真实的 Float32 字段顺序。

## BEVFusionDet

先按 [模型和输入准备](BEVFUSION_DET.md) 生成 `prepared/runtime.yaml` 与 `prepared/jobs.yaml`：

~~~bash
python3 -B tools/benchmark_bevfusion_det.py \
  --prepared-dir test_outputs/bevfusion_det/prepared \
  --model-config test_outputs/bevfusion_det/fp16/model.yaml \
  --demo /path/build/bevfusion_det_demo \
  --score-threshold 0.3 --mode sequence \
  --warmup 10 --iterations 100

# 逐阶段 CPU/GPU 诊断：额外增加 --profile
~~~

若使用自定义安装库环境，可添加 `--keep-library-env`，并确保加载的是本次构建的 SDK，而非旧安装。每轮生成独立报告目录，包括 `report.json`、`measurements.csv` 和检测结果；不会覆盖模型配置或原始数据。

## 报告含义

- `infer_wall`：从调用 Infer 到返回的 wall-clock 时间，含必要同步和数据传输；报告 Mean、Std、P50、P95、P99 和串行 `1000/Mean_ms` FPS。
- `initialization_wall`：实例创建时间，单独统计。
- `cpu.*`：主机线程阶段的 wall-clock 区间；名称含 `submit` / `wait` 时，不表示纯 CPU 算术。
- `gpu.*`：各执行 Stream 上的 CUDA Event 区间，包含调度、等待及队列效应，不等于单纯 Kernel 运行时间。BEVFusionDet 相机/LiDAR 分支可能重叠，`gpu.camera_branch_join` 不是相机计算时间。
- **不得将 CPU/GPU 阶段时间相加当作完整 Infer 时间。** 不同精度、平台、输入位置或 Engine 的数据必须注明口径。
- GPU 测试返回 77/Skipped 不能标为通过；Profiling 不完整或实际 Infer 失败也不得进入成功样本统计。

## C++ Profiling API

默认关闭，按调用线程开启；不改变 Detector 的 ABI：

~~~cpp
#include <perception/profiling.hpp>
perception::SetInferenceProfilingEnabled(true);
auto status = detector->Infer(input, result);
const auto profile = perception::GetLastInferenceProfile();
perception::SetInferenceProfilingEnabled(false);
~~~

只使用 `status.ok()`、`profile.success` 且 `profile.complete` 的记录。每次 Profiling 应和 OFF 交替对照，同时比较检测输出，不能把设备状态波动误认为加速或计时成本。目标平台测试范围和尚缺的验收见 [验证状态](VALIDATION.md)。
