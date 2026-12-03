# Profiling 与 Benchmark

两个入口复用真实 C++ demo 和已有模型，不包含模型导出。需 Python 3；BEVFusionDet 另使用已有的 PyYAML。SDK、CPU/GPU 计时和统计没有新增第三方依赖。

先构建已配置的真实后端：

```bash
cmake --build build/release -j8
```

`build/release` 须启用需要的算法和 `PERCEPTION_BUILD_EXAMPLES=ON`。BEVFusionDet 需 `PERCEPTION_ENABLE_BEVFUSION_DET=ON`，环境见 [BEVFusionDet](BEVFUSION_DET.md)。平台安装脚本会打印本次实际构建目录及 Benchmark 命令；其他构建目录通过 `--demo /path/to/demo` 指定。脚本默认清除子进程的 `LD_LIBRARY_PATH` / `LD_PRELOAD`，使用构建的 RPATH；显式保留用 `--keep-library-env`。

## CenterPointVoxel

使用已有部署配置与 Ego 点云；工具不做坐标转换或运动补偿。PCD 复用现有 reader；BIN 必须明确交错 Float32 字段，默认 XYZIH。

```bash
# 同一帧，Host 输入；默认预热 10 次，正式测量 100 次
python3 tools/benchmark_centerpoint_voxel.py \
  test_outputs/centerpoint_voxel/prepared/deployment.yaml \
  tests/data/bevfusion/lidar_point_cloud_0/1788073655780432093.pcd

# 多帧依次循环，Device 输入，开启阶段计时
python3 tools/benchmark_centerpoint_voxel.py \
  test_outputs/centerpoint_voxel/prepared/deployment.yaml \
  tests/data/bevfusion/lidar_point_cloud_0 \
  --mode sequence --device-input --profile --warmup 10 --iterations 100

# 已有的四字段 BIN；通过 --fields 指定实际布局
python3 tools/benchmark_centerpoint_voxel.py \
  test_outputs/centerpoint_voxel/prepared/deployment.yaml \
  "$HOME/centerpoint_voxel/test.bin" --fields x,y,z,intensity --profile
```

将部署路径替换为实际的已有模型包。以上 PCD 例子仅适用于已确认点云坐标与模型 Ego 一致的配置。可传多个文件或目录；目录非递归，按路径排序选择 `.pcd` / `.bin`。默认 `--mode single` 只取第一个选中帧重复推理。Device 模式的预上传不计入 Infer；Host 模式的 Infer 内 H2D 计入。

## BEVFusionDet

直接使用已准备的 Xtreme1 `runtime.yaml`、`jobs.yaml`、点云及五路图像。默认最终分数阈值为 **0.3**，覆盖 prepared 配置的阈值；保留原文件，只在本次报告目录写运行配置。

```bash
# 第一帧重复
python3 tools/benchmark_bevfusion_det.py --profile

# prepared 中全部帧循环
python3 tools/benchmark_bevfusion_det.py \
  --prepared-dir test_outputs/bevfusion_det/prepared \
  --mode sequence --score-threshold 0.3 --warmup 10 --iterations 100 --profile

# 选择指定帧、修改阈值；关闭阶段计时只测整体性能
python3 tools/benchmark_bevfusion_det.py \
  --frame 1788075785260237072 --score-threshold 0.5
```

`--frame` 可重复。`--model-config` 可覆盖已有模型 manifest。Benchmark 强制关闭 tensor diagnostics，与阶段计时无依赖。

## 测量与报告

两者的 warmup / iterations 都是**总 Infer 调用数**，不是每帧次数。`sequence` 模式按选中帧依次循环，正式测量从第一帧重新开始。所有帧在预热前完成读取、JPEG 解码及 Device 输入预上传；正式循环中不打印、不写文件、不可视化。需要足够内存保存选中帧和正式检测结果；较大数据集可分批指定输入。

默认在**当前工作目录**创建：

- `test_outputs/centerpoint_voxel/benchmark/<UTC时间-随机后缀>/`
- `test_outputs/bevfusion_det/benchmark/<UTC时间-随机后缀>/`

`--output-dir` 覆盖父目录，每次仍新建独立子目录。`test_outputs/` 已被 `.gitignore` 忽略。

每个目录包含：

| 文件 | 内容 |
|---|---|
| `report.json` | 初始化、Infer、可选阶段统计，FPS，点数/检测数量，CUDA/GPU/SDK 环境，命令与参数 |
| `measurements.csv` | 正式逐次测量；各计时区间为独立列，缺失阶段留空 |
| `measurements.jsonl` | 元信息、逐次时间、阶段及完整检测结果，可用于离线一致性比较 |
| `runtime.log` | C++ demo / 库的输出或错误 |
| `runtime.yaml`, `jobs.yaml` | BEVFusionDet 本次实际配置与选中帧 |

终端及 JSON 耗时统计包含 Count、Mean、Std、Min、Max、P50、P95、P99，单位 ms。Std 为总体标准差，百分位使用 `(N-1)*p` 线性插值。初始化是一次 `Create` 的 wall-clock 时间（Count=1），包含模型读取/运行时初始化，不含配置解析及销毁。FPS 为 `1000 / mean(Infer wall ms)`，表示串行 Infer 的吞吐，不是相机或流水线吞吐。预热不进入任何正式统计。

`infer_wall` 是 demo 用 `steady_clock` 从调用 Infer 前到返回后测得的完整耗时，开启/关闭 Profiling 均有。`profile_wall` 是 Infer 内部的完整 wall-clock 区间，包含计时开销；快照复制发生在外部计时结束后。

`cpu.*` 用 `steady_clock`，标有 `submit`、`wait` 的区间包括主机提交/等待时间，并非纯 CPU 计算。`gpu.*` 使用对应执行 Stream 上的 CUDA Event；5A 后 BEVFusionDet 的 Camera/LiDAR 区间可能重叠，`gpu.camera_branch_join` 是主 Stream 的汇合区间，不是完整相机分支耗时。区间可能包含调度、主机提交间隙及已有等待，不代表纯 Kernel 时间。**CPU/GPU 会重叠，不能相加得到 Infer wall-clock。** 同名阶段在一次 Infer 内累计；空点云或空体素未执行的 GPU 阶段不填零，统计 Count 可能少于正式调用数。

## 阶段划分

| 算法 | CPU 区间 | GPU 区间 |
|---|---|---|
| CenterPointVoxel | 输入校验，点云整理/提交，Voxelization 提交/等待，SparseEncoder/Head 提交，Decode/传输提交，最终等待，候选整理，NMS/后处理 | 点云 H2D 或 Device 整理，体素构建/计数 D2H，Scatter/VFE，SparseEncoder，TensorRT Head，Decode/Top-K/D2H |
| BEVFusionDet | 输入校验、GPU Voxelization 提交/元数据等待、相机/深度与网络提交、分支准备及 Event 汇合提交、LiDAR SparseEncoder 提交、Local Scores 等待、CPU Query Selection、预测回传、Box Decode | 点云 H2D/过滤/分组/VFE/容量检查、图像 H2D/Bicubic/Normalize、Sparse Depth 投影/压缩/Scatter、LiDAR SparseEncoder、Camera Encoder、Pooling、分支汇合、BEV Features、Scores D2H、Query 输入传输、Query Decoder、Predictions D2H |

CenterPoint 的 Decode/Top-K 与 D2H 原本交错，合并计时以减少 Event 数量。BEVFusionDet 的静态 Geometry/Pooling Plan 已移至初始化；5A 使用两个私有非阻塞 Stream，在融合前使用常驻非计时 Event 建立依赖。Profiling Event 由实例按需创建并跨调用复用，结果在相关 Stream 完成后收集；它们不决定执行正确性。`--warmup 0 --profile` 时首次 Event 创建开销会落入首个正式样本。

## C++ Profiling 接入

新增独立头文件和自由函数，现有 config、接口虚表与公共类型布局不变。仅对调用线程启用，默认关闭，不读环境开关、不打印、不写文件：

```cpp
#include <perception/profiling.hpp>

perception::SetInferenceProfilingEnabled(true);
auto status = detector->Infer(input, result); // input 为对应算法的既有输入
const auto profile = perception::GetLastInferenceProfile();
perception::SetInferenceProfilingEnabled(false);
// 在 Infer 外消费 profile.algorithm / wall_ms / stages。
// 检查 status、profile.success 和 profile.complete 后使用阶段数据。
```

快照只包含当前线程最后一次真实 Infer。关闭时清空快照；失败调用 `success=false`，不可拿它与成功样本混算。计时资源异常/容量不足标记 `complete=false`，不替换算法的 Status 或结果；benchmark 对失败或不完整 profile 返回非零并保留日志。快照拥有数据，不影响检测结果的生命周期。同实例仍要求串行调用。

## 检查与对照

```bash
env -u LD_LIBRARY_PATH -u LD_PRELOAD ctest --test-dir build/release --output-on-failure
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -p test_benchmark.py -v
```

比较开启/关闭时使用相同输入、阈值、预热与测量次数，按 off/on/on/off 顺序多轮运行，检查 `measurements.jsonl` 中的类别、框、分数及数量。CenterPoint 的原有 GPU 原子体素化可能产生非确定性，应同时比较 off/off、on/on 的差异范围；帧对应检测按同类框关联，不能依赖输出顺序或要求字节一致。用完整 Infer 的均值/分位数评估 Profiling 开销，不能用 CPU/GPU 阶段总和推断。

本次真实数据、性能开销及一致性结果见 [本机验证记录](BENCHMARK_VALIDATION.md)。
