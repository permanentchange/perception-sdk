# BEVFusionDet 原生后端

新增独立 Detection-only API，保留原 `IBEVFusion` Detection + OCC 接口。
两帧真实原始输入已在 x86_64 与 Orin 经完整 C++ 流水线输出检测；Orin FP32/FP16 的人工 BEV 可视化检查无明显异常。固定输入的独立模块数值检查已通过历史记录中的相应范围。
**严格端到端参考验收尚未通过，不能将本实现称为第三阶段验收完成。**
复现报告中的 `stage3_complete` 保持 false，不会因能够运行而变成 true。

## 构建

已有 x86_64 SM89 与 Orin SM87 的真实推理记录；下列手工构建示例沿用 x86_64 TensorRT 10.3.0.26、CUDA Runtime 12.8 环境。要求 TensorRT 10.3 或更新的 10.x，不锁定 GPU SM、CUDA 小版本或 TensorRT Patch/Build。Engine 必须匹配目标设备及 TensorRT。
不自动下载依赖、构建 Engine 或回退 Mock。

```bash
cmake -S . -B build-bevfusion-det \
  -DCMAKE_BUILD_TYPE=Release \
  -DPERCEPTION_ENABLE_BEVFUSION_DET=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DCUDAToolkit_ROOT=/usr/local/cuda-12.8 \
  -DTENSORRT_ROOT=/home/zhouxiufeng/TensorRT-10.3.0.26 \
  -DPERCEPTION_STRICT_WARNINGS=ON
cmake --build build-bevfusion-det -j6
ctest --test-dir build-bevfusion-det --output-on-failure
```

Orin 和 x86 安装脚本均默认启用双后端，参见 [构建与安装](BUILD_AND_RUN.md)。

CenterPoint 默认同时构建；可以显式设置 `PERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF`
单独构建 BEVFusionDet。直接调用 CMake 时 `PERCEPTION_ENABLE_BEVFUSION_DET` 默认 OFF（平台安装脚本显式设置 ON）。
Mock 与真实 BEVFusionDet 不能一起启用；Mock/no-backend 的新工厂返回 NotSupported。
公共头文件只依赖标准 C++ 和 SDK 类型。私有依赖包括 CUDA、TensorRT、libspconv、
yaml-cpp、Eigen3；JPEG 只用于示例，不是算法库依赖。

## 最终检测分数阈值

运行配置（不是模型配置 `model.yaml`）支持可选 `score_threshold: 0.3`，默认为 0.3。
要求为有限数，范围 `[0,1]`，使用 `score >= score_threshold` 保留检测。
省略时使用 0.3；显式设为 `0.0` 禁用最终分数过滤，供原始结果数值回归使用。
直接构造 `BEVFusionDetConfig` 时也可以设置 `config.score_threshold = 0.3f`。

过滤仅发生在已完成空间有效性检查、分数和框解码之后；
不会改变 200 个 Query 的候选筛选、类别选择、Query 顺序、网络结果或引入 NMS。
`bevfusion_det_demo` 使用加载的运行配置，输出的 YAML/JSONL 直接包含过滤后的结果；
如需原始结果，显式设置 `score_threshold: 0.0`。

## 公共 API 和输入

```cpp
#include <perception/bevfusion_det.hpp>
perception::BEVFusionDetConfig config;
auto status = perception::LoadBEVFusionDetConfig("runtime.yaml", config);
std::unique_ptr<perception::IBEVFusionDet> detector;
if (status.ok()) status = perception::CreateBEVFusionDet(config, detector);
perception::DetectionResult result;
if (status.ok()) status = detector->Infer(frame, result);
```

配置模板在 `models/bevfusion_det/runtime.example.yaml`，必须填入真实标定。
本版实现固定形状的 BEVFusionDet v1 推理流水线，并非任意 BEVFusion 模型的通用执行器。
SDK 只需要模型配置及三个 TensorRT Engine、一个 libspconv ONNX。
不检查文件 SHA256、不需要 SHA256SUMS、源导出契约、训练仓库、参考样本或验收报告。
模型配置的 `kind: bevfusion_det` 和 `deployment_format_version: 1` 指明接口版本。
保留必要的资产路径、类别表、五路相机槽、图的 Tensor I/O 和 Query 连接检查。
Engine 实际名称、方向、Shape、类型、LINEAR/DEVICE 格式及固定缓冲区大小必须匹配。
资产可以使用绝对路径或相对于模型配置的路径；精度和验证报告是可选的离线信息，
不会作为 SDK 加载门槛。已验证的模型仍采用原有三个 FP32 Engine 和 FP16 稀疏网络。
模型预处理、体素大小、类别数、图外操作等必须符合当前实现。

已有部署资产无需重新导出 ONNX 或构建 Engine。可将旧的完整模型配置转换为轻量推理配置：

```bash
python3 -B tools/convert_bevfusion_det_model.py --model-config /path/to/existing/model.yaml
```

默认生成当前目录下 `test_outputs/bevfusion_det/model.yaml`，仅保留运行字段和
现有资产的路径，不复制或改写 Engine/ONNX。也可用 `--output` 指定新文件。
旧版完整模型配置仍可直接读取（执行计划中的 Query 连接会自动解析）。

* 点云：Host/HostPinned、Float32 命名字段 `x,y,z,intensity,has_intensity`；
  可以有其他字段和 stride，保留原点顺序；本实现单帧上限 10000000 点。必须已经位于 `model_frame_id`。
  非有限点、错误 flag、空有效体素被明确拒绝。
* 图像：Host/HostPinned、单平面 RGB8，支持 row stride。BGR/NV12/Device View
  本版不支持。调用方负责解码；示例使用 libjpeg 读取冻结的原始 JPEG。
* 五个逻辑相机 ID 固定为 `camera_image_0` 至 `camera_image_4`。
  使用 `disabled_camera_ids` 显式禁用；禁用槽可以没有 ImageView/标定，
  Runtime 不读取其数据，输出 mask=0、零 normalized image 和零 depth。
  原模型参考的禁用图像为 normalized black；图后 mask 使两种有限输入等价。
* `cameras` 接收 SDK 标准 ego pinhole 标定；`model_calibrations` 接收模型原生
  cam2img、cam2lidar、lidar2img 三组矩阵，二者互斥。后者避免矩阵和四元数转换
  造成临界整数网格索引变化。原生矩阵必须满足 homogeneous、零 skew pinhole、
  近似刚体和投影一致性检查。
* `T_ego_from_lidar` 显式定义模型到输出的映射，只支持保持竖直的刚体变换。
  不进行隐式坐标猜测。context frame 必须为 `ego_frame_id`。
* 时间戳必须非负，相对 context timestamp 的差不超过 `max_time_delta_ns`。
  Runtime 不同步、去畸变或补偿运动；非空 camera_alignments 被拒绝。

每实例拥有自己的 Stream、Engine、Context 和缓冲区；串行调用同一实例。
正常返回前完成同步；结果不依赖输入存活。失败不提交输出，调用方必须检查 Status。
参数验证失败可以继续调用；已提交 GPU 工作后的执行失败使实例进入 InvalidState，
致命 CUDA 错误进入 DeviceLost。设备作用域恢复调用方原设备，不调用 cudaDeviceReset。

## 当前实际计算边界（阶段 1–4、5A 之后）

以下记录当前代码路径；历史 CPU 版本的流程与耗时保留于阶段文档中，不作为当前运行时描述。

1. **GPU 点云预处理 / Voxelization / VFE**：Host Float32 命名字段经 H2D、范围过滤、稳定体素分组、每体素前十点选择和四路 FP32 累加，最终转换为 FP16 稀疏特征；上限 160000 体素。GPU 容量检查沿用当前固定稀疏图的 200000 活跃点限制。体素计数/错误状态仍回传并同步，保证 libspconv 的动态输入尺寸有效。独立 CPU 参考算子保留供回归。
2. **LiDAR SparseEncoder**：libspconv 接收 FP16 五维特征、Int32 BZYX 索引与 ZYX 网格 [41,320,480]；输出 half，经 CUDA 转成 BEV Features 所需 Float32 [1,256,40,60]。
3. **CUDA 图像预处理**：五路 Host/HostPinned RGB8，静态缓存 Crop/Bicubic 系数；H2D 后执行水平和垂直分离式固定点 Bicubic，保留中间 UInt8 舍入，再 Normalize 与 HWC→CHW，直接写入 Camera Engine Float32 输入。禁用相机槽写零；旧 CPU Preprocess 留作回归参考。
4. **CUDA Sparse Depth**：直接投影 GPU 上完整范围过滤点集，按相机稳定压缩有效候选并写入深度图；重复像素沿用非原子覆盖写，仲裁不保证选择确定候选，也不是最近深度。静态标定矩阵初始化上传，正常推理无需候选 D2H/H2D 往返。
5. **静态 Geometry / Pooling Plan**：实例创建时计算并上传原来的 Geometry 和排序索引，运行时 Camera Encoder 后只执行 GPU Pooling，不逐帧重新排序或上传 Pooling 计划。
6. **双 Stream 调度（5A）**：主 Stream 完成体素元数据同步后，提前向相机 Stream 提交图像预处理、深度投影、Camera Encoder、Pooling，再向主 Stream 提交 SparseEncoder；融合前通过私有非计时 Event 汇合。无全局调度器或跨帧异步 API。Orin 实测 5A 整帧收益基本持平，不应假设 Encoder 必然完全并行。
7. **BEV Features / Query Selection**：Local Scores 回传 CPU，对 21600 个有限 FP32 分数稳定降序排序并取前 200（并列时原始 ID 优先），上传 Int64 Query ID。5C GPU Query Selection 尚未实施。
8. **Query Decoder / Decode**：沿用 TensorRT 多输入多输出；CPU 完成 exp/atan2、空间有效性、类别/分数与 Ego 坐标转换；velocity 缺失，无最终 NMS。默认阈值 0.3 只过滤最终检测。预测结果逐端口回传同步仍为原实现，5B 尚未实施。

Detector 私有拥有 Engine、工作区、两个 CUDA Stream 和 Event；同实例串行调用。通用 CUDA 资源管理位于内部 `src/common/cuda.hpp`，算法之间不再包含对方私有头文件。TensorRT 端口包装位于 `engine.cpp`，诊断模块探针只编译到工具程序。不引入通用计算图或公共 CUDA ABI。

## Xtreme1 样本的端到端冒烟测试

仓库 tests/data/bevfusion/ 保留原始 Xtreme1 PCD、五路 JPEG 和相机标定。
BEVFusionDet 的 C++ demo 不能直接读取 PCD 或 Xtreme1 JSON，需先转换输入格式。
使用含 numpy、PyYAML、Pillow 的 Python 环境执行：

~~~bash
cd /path/to/perception-sdk
MODEL="./test_outputs/bevfusion_det/model.yaml"
OUT="./test_outputs/bevfusion_det/prepared"
python3 -B tools/prepare_bevfusion_det_xtreme1.py \
  --data-dir tests/data/bevfusion \
  --model-config "$MODEL" \
  --output-dir "$OUT" --score-threshold 0.3
env -u LD_LIBRARY_PATH -u LD_PRELOAD \
  build/release/bevfusion_det_demo --batch \
  "$OUT/runtime.yaml" "$OUT/jobs.yaml" "$OUT/detections.jsonl"
~~~

准备工具使用 Xtreme1 的 camera_external（LiDAR 到 Camera），按 rowMajor 标记
转换列/行主序，生成 cam2img、cam2lidar、lidar2img；严格检查五路 JPEG 尺寸、
LiDAR 字段和跨帧标定是否一致；PCD 仅支持 ASCII / 非压缩 Binary。
Float32 点云为 x,y,z,intensity,has_intensity，强度不自动归一化。
Xtreme1 的无效扫描占位点可能含 NaN XYZ；准备工具只删除 XYZ 非有限的记录并打印数量，
保持有效点原始顺序及属性；有效 XYZ 对应的强度非有限或无效 has_intensity 仍拒绝。
相机标定不从旧 Golden Samples 复用。测试配置采用单位 T_ego_from_lidar，
仅是本次模型坐标系作为输出坐标系的测试假设，不代表已验证真实安装坐标变换。
输出目录必须尚未存在，原始 tests/data 不被修改。

两个 Xtreme1 样本没有附带真值标注，此测试只覆盖真实文件读取、多相机几何、
GPU 完整推理、置信度过滤与输出。不能据此声称已完成 mAP 或模型精度验收。
模型加载失败时检查资产路径、TensorRT/libspconv 兼容性和张量接口。

### 一键修改阈值、重新推理与 BEV 可视化

已通过 `prepare_bevfusion_det_xtreme1.py` 准备的目录可重复使用，无需再次转换 PCD。
运行工具调用真实 `bevfusion_det_demo --batch`，仅在新运行配置中覆盖分数阈值。
准备和运行工具均默认 0.3，可通过 `--score-threshold` 覆盖；旧的准备配置不会被修改。
默认清理 `LD_LIBRARY_PATH`/`LD_PRELOAD`，如需保留自定义动态库路径可加 `--keep-library-env`。

```bash
python3 -B tools/run_bevfusion_det_xtreme1.py --score-threshold 0.8
```

默认在当前工作目录的 `test_outputs/bevfusion_det/runs/score-<threshold>-<unique>/` 下保存 `runtime.yaml`、
`detections.jsonl`、`detections.jsonl.summary.yaml` 和每帧 `<timestamp>.bev.png`。
终端输出每帧耗时、检测数量和类别统计。每次运行生成独立目录，不覆盖旧结果。
准备工具默认读取仓库 `tests/data/bevfusion` 和 `test_outputs/bevfusion_det/model.yaml`，
生成当前工作目录下的 `test_outputs/bevfusion_det/prepared/`。
运行工具默认读取该准备目录，也可以通过 `--prepared-dir` 复用旧的准备目录；输出仍默认位于当前工作目录。
如需替换模型配置而不重新准备数据，可加 `--model-config test_outputs/bevfusion_det/model.yaml`。
仓库 `.gitignore` 忽略 `test_outputs/`，不提交转换数据、检测结果或可视化图片。
可用 `--output-dir` 指定尚不存在的目录，`--demo` 指定其他构建目录的 demo，
`--range-m 30` 将 BEV 显示范围调整为 ego 坐标系前后左右各 30 米（默认 60 米）。
可视化使用灰色点云、橙色车辆框、绿色行人框、青色其他类别框和红色 LiDAR 原点。
框与点云均在 ego 坐标系下显示，图上标记类别、分数及框朝向。
阈值 `0.0` 禁用最终分数过滤；每次均实际重新推理，不从上次已过滤结果中二次筛选。
新数据仍先执行准备工具；本工具用于冒烟测试和可视化，不替代真值精度验收。

## 可选：原始参考输入和数值回归

使用包含 numpy、PyYAML、Pillow、scipy、onnxruntime 的既有 Python 环境。
准备工具只从 NPZ 读取标定，把冻结原始文件路径交给公共 C++ 示例；
没有向 Infer 注入中间 BEV、深度或 Query。

```bash
PY=/home/zhouxiufeng/miniconda3/envs/openmmlab_py38/bin/python
PACKAGE=build-bevfusion-det-model/deployment_release
$PY -B tools/prepare_bevfusion_det_cases.py --package "$PACKAGE" --output-dir build-bevfusion-det/new-cases --score-threshold 0.0
build-bevfusion-det/bevfusion_det_demo \
  build-bevfusion-det/new-cases/20260419_pici1_0.config.yaml \
  build-bevfusion-det/new-cases/20260419_pici1_0.frame.yaml \
  build-bevfusion-det/new-cases/result.yaml

$PY -B tools/validate_bevfusion_det_runtime.py --package "$PACKAGE" \
  --build-dir build-bevfusion-det --output-dir build-bevfusion-det/new-validation
```

输出目录必须新建；验证报告位于 `validation-report.json`。
`module-inputs/` 和 `module-outputs/` 仅用于固定输入的独立模块诊断，
与 `cases/*/infer_1` 原始输入完整流水线分开。
严格验收失败时工具返回 1 并保留报告，不能改写为成功。
严格数值回归显式使用 `score_threshold: 0.0`，不使用日常默认阈值 0.3。
主参考和原始复跑记录都保留，验证不把复跑噪声当成放宽所有阈值的理由。
可选 `diagnostic_directory` 会保存 NPY 中间结果，显著增加同步/IO 耗时。
示例末尾可加 repeat count [1,100]；无诊断时用于资源复用/初步耗时观察。

## 已有数值证据及当前阻塞

以下为原有模型参考验证的历史结果，报告文件为 `validation-report.json`；
这些离线数值证据不作为推理 SDK 的加载条件。
固定模块输入：三个 FP32 Engine 通过 atol=rtol=1e-4；两帧独立 Pooling 零误差。
libspconv 最大绝对误差约 0.020709 / 0.018759，相对 L2 0.003119 / 0.003731。
稀疏模块检查采用 relative L2 <=1%、max_abs <= reference peak×0.5%，
这只是 FP16 模块门槛，不代表整个模型的精度验收。
第一帧 libspconv 输出还与冻结的 `source/validation/sparse_fp16_first_case.npy`
PyTorch FP16 融合参考逐元素一致，MaxAbs/MAE/L2 全为 0；相对原 FP32 的差异
与第一阶段 `sparse_adaptation.json` 完全相同。

真实端到端检测数为 184 / 174，但 Query 候选集合发生变化。
归因测试固定原始 Camera BEV，仅换入 libspconv LiDAR BEV，再运行冻结 ONNX：
第一帧 3187 -> 3127；第二帧 14711 -> 12172。
因此即使 Sparse Depth 与原始主参考一致，FP16 sparse 的数值扰动仍可改变局部峰值。
不能把这些差异归咎于 TensorRT 排序或声称仅由原始非确定性造成。

完整输出包含原模型不做 score threshold 时产生的零分/极低分框；
报告给出全部框匹配误差，以及按分数分组的**诊断**统计，不从公共结果删除任何框。
当前严格门槛要求候选集合相同、全部匹配框 2cm/0.02rad 以内、score差<=0.001；
该门槛未通过。高分框的小误差不能替代全输出验收。

在不改冻结资产、不更改局部峰值/排序/最终阈值的约束下，不能消除已确认的
FP16 sparse 量化扰动；需要明确模型级数值预算/低分框验收方式，或者由训练资产
阶段另行研究更接近原始 FP32 SparseEncoder 的资产。本阶段不私自重新导出。
尚未证明生产数据覆盖、全量 mAP、长时资源稳定性、跨平台或 Orin 兼容性。

## 安装后的独立 Consumer

```bash
cmake --install build-bevfusion-det --prefix "$PWD/build-bevfusion-det/install"
# 供应商动态库必须可被动态加载器找到，独立安装不复制它们。
export LD_LIBRARY_PATH=/home/zhouxiufeng/TensorRT-10.3.0.26/lib:/usr/local/cuda-12.8/lib64:$PWD/third_party/libspconv/lib/x86_64_cuda12.8
cmake -S examples/bevfusion_det -B build-bevfusion-det/consumer \
  -DCMAKE_PREFIX_PATH="$PWD/build-bevfusion-det/install"
cmake --build build-bevfusion-det/consumer -j4
# 与 demo 相同的配置、原始输入参数；使用新的诊断/结果目录。
```

后续仍需严格端到端数值及标注精度验收、扩大数据集、确定速度单位、验证真实物理标定/同步、BEVFusionDet-only DEB 和独立消费者、长期运行与发布验收。已有 Orin 两帧性能测试不替代这些验收。

Profiling 与性能测试见 [Benchmark 使用指南](BENCHMARK.md)，提供独立 Python 入口、阶段计时及 JSON/CSV 报告。
