# BEVFusionDet：模型契约与部署

相机 + LiDAR 的 Detection-only 后端，公共接口为 `<perception/bevfusion_det.hpp>`。与预留的 Detection + Occupancy 接口 IBEVFusion 独立。支持 native YX、DepthLSS、标准 SparseEncoder、相机优先 ConvFuser、SECOND/FPN、单层 TransFusion decoder、五维点字段、batch 1、无最终 NMS。模型规格决定相机数、类别数、Query 数和图外参数，不等于支持任意网络结构。

本文从已经完成训练侧 `export`、`check`、`validate` 的 `exp20261111/lidar_cam/epoch_50.pth` 源包开始。按顺序执行 [环境](#1-指定已有源包和目标环境)、[编译](#2-编译-sdk-与验收程序)、[Engine 构建](#3-构建-engine)、[严格验证](#4-验证冻结-case-的模块和原始输入整链)、[样例推理](#5-运行-xtreme1-样例并输出-bev-图)，再通过[公共接口](#部署配置与公共输入)接入应用。无需重新导出或转换 checkpoint。

## 模型资产

训练端导出目录包含 `export.yaml`、`SHA256SUMS`、`provenance.json`、`semantics/`、带原始输入和参考张量的 `validation/`，以及四个计算图。文件名由 manifest 指定：

| 图标识 | 源格式 | 部署资产 |
|---|---|---|
| camera | ONNX | assets/camera.engine |
| lidar_sparse | libspconv ONNX | assets/lidar_sparse.onnx |
| bev_features | ONNX | assets/bev_features.engine |
| query_decoder | ONNX | assets/query_decoder.engine |

源契约只接受 `format_version: 2`、`architecture: bevfusion_det`；部署 manifest 只接受 `kind: bevfusion_det`、`deployment_format_version: 2`。这些数字是协议字段。缺少字段或采样轴时须重新导出，不能改版本号或补旧常量。

`model_spec` 完整描述点云网格、体素和稀疏形状、图像/特征/BEV 尺寸、归一化、裁剪、Pooling、容量、相机槽、类别及解码规则。特别是 `frustum_axes.x/y/depth` 必须来自模型中的实际 Float32 采样值，而非重新生成 linspace。规格、相机与类别表、图端口的 Rank/各轴 Shape/Dtype、执行计划和 Query 连接必须一致；加载时还核对实际 Engine 与稀疏 ONNX 拓扑。模型类别 ID 为连续模型索引，不按业务名称擅自重映射。

## 1. 指定已有源包和目标环境

以下在 **perception-sdk 仓库根目录**、同一 Bash 终端按节执行，默认同机读取相邻的训练仓库。源包来自 `work_dirs/deploy/exp20261111_epoch50/export`，不改写其中的文件；本次训练侧报告位于它的同级 `numerical.json`。跨机器时传输完整 `export/`，并把 `BF_EXPORT` 改为目标机上的路径；SDK 编译、Engine 构建及验证不依赖训练仓库或训练环境。

~~~bash
SDK_ROOT="$PWD"
MMD3D="$(cd "$SDK_ROOT/../mmdetection3d" && pwd -P)"
BF_EXPORT="$MMD3D/work_dirs/deploy/exp20261111_epoch50/export"
RUN_ID=exp20261111_epoch50
BF_DEPLOY_ROOT="$SDK_ROOT/test_outputs/bevfusion_det/$RUN_ID"
BF_REPORTS="$BF_DEPLOY_ROOT/reports"
PY_DEPLOY=python3

export CUDA_VISIBLE_DEVICES=0
DEVICE=0
CUDA_ROOT=/usr/local/cuda-12.8
TRT_ROOT="$HOME/TensorRT-10.3.0.26"
TRT_INCLUDE="$TRT_ROOT/include"
TRT_LIB="$TRT_ROOT/targets/x86_64-linux-gnu/lib"
TRTEXEC="$TRT_ROOT/bin/trtexec"
GPU_ARCH=89
BF_BUILD="$SDK_ROOT/build/$RUN_ID-sm$GPU_ARCH-dev"

export PATH="$CUDA_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$TRT_LIB:$TRT_LIB/nvidia:$CUDA_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
unset LD_PRELOAD
mkdir -p "$BF_REPORTS"

test -f "$BF_EXPORT/export.yaml"
test -x "$CUDA_ROOT/bin/nvcc"
test -x "$TRTEXEC"
test -f "$TRT_INCLUDE/NvInferVersion.h"
test -f "$TRT_LIB/libnvinfer.so"
test -f "$TRT_LIB/libnvinfer_plugin.so"
~~~

上述 GPU 配置以 x86_64 / RTX 4090（SM89）、CUDA 12.8、TensorRT 10.3 为例，实际路径按目标机安装调整。`DEVICE` 是进程可见的 CUDA 编号：例如屏蔽为 `CUDA_VISIBLE_DEVICES=7` 后仍使用 `DEVICE=0`。换设备时，Engine、输入配置及验证均使用对应编号。

依赖为 Ubuntu 22.04、CMake 3.22+、C++17、兼容的 CUDA/libspconv、TensorRT 10.3+（主版本 10）、yaml-cpp、Protobuf/protoc、Eigen3，以及示例需要的 JPEG/PNG 开发库，详见 [构建](BUILD_AND_RUN.md)。离线工具可使用独立部署 Python，无需 Torch/MMDetection3D；只构建 Engine 需要 PyYAML，完整验证及数据准备还需 NumPy、Pillow、ONNX、ONNX Runtime 和 SciPy。已有兼容 Python 可继续使用 `PY_DEPLOY`；否则先建立独立环境（需系统已安装 Python venv/pip）：

~~~bash
python3 -m venv "$HOME/venvs/bevfusion-sdk"
PY_DEPLOY="$HOME/venvs/bevfusion-sdk/bin/python"
"$PY_DEPLOY" -m pip install 'numpy<2' PyYAML Pillow onnx onnxruntime scipy
~~~

接着检查离线依赖和源包完整性，报告写在源包外：

~~~bash
"$PY_DEPLOY" -c 'import numpy, yaml, PIL, onnx, onnxruntime, scipy; print("offline tools: OK")'
"$PY_DEPLOY" -B "$BF_EXPORT/validation/run_checks.py" \
  --report "$BF_REPORTS/source-check.json"
~~~

训练侧 `numerical.json` 中的 `passed_with_original_model_variability` 表示检查记录了原模型同输入重复推理差异；它不等于 TensorRT/libspconv/C++ 验收通过。实测状态以 [VALIDATION](VALIDATION.md) 为准。

Orin 在设置环境变量之前，将 GPU 配置替换为目标机实际 CUDA/TensorRT 路径，例如 CUDA 12.6、`TRT_ROOT=/usr`、`TRT_INCLUDE=/usr/include/aarch64-linux-gnu`、`TRT_LIB=/usr/lib/aarch64-linux-gnu`、`TRTEXEC=/usr/src/tensorrt/bin/trtexec`、`GPU_ARCH=87`。同步重设 `BF_BUILD` 和库搜索路径，在 Orin 重建 Engine；x86 Engine 不作为 Orin 资产。

每个工具的输出目录必须不存在。首次使用上述固定目录；重做部署时更换 `RUN_ID` 并重新设置派生路径，保留此前产物和报告。跨机器时跳过相邻训练仓库的 `MMD3D` 设置，直接填写绝对 `BF_EXPORT`。

## 2. 编译 SDK 与验收程序

使用独立开发构建目录，只启用 BEVFusionDet，开启测试和示例。默认使用对应主机架构的仓库 libspconv；外部兼容二进制可显式设置 `-DSPCONV_LIBRARY=/absolute/path/libspconv.so`。

~~~bash
cmake -S "$SDK_ROOT" -B "$BF_BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" \
  -DCUDAToolkit_ROOT="$CUDA_ROOT" \
  -DCMAKE_CUDA_ARCHITECTURES="$GPU_ARCH" \
  -DTENSORRT_ROOT="$TRT_ROOT" \
  -DTENSORRT_INCLUDE_DIR="$TRT_INCLUDE" \
  -DTENSORRT_LIBRARY="$TRT_LIB/libnvinfer.so" \
  -DTENSORRT_PLUGIN_LIBRARY="$TRT_LIB/libnvinfer_plugin.so" \
  -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF \
  -DPERCEPTION_ENABLE_BEVFUSION_DET=ON \
  -DPERCEPTION_ENABLE_GRAE_3DMOT=OFF \
  -DPERCEPTION_BUILD_MOCK=OFF \
  -DBUILD_TESTING=ON -DPERCEPTION_BUILD_EXAMPLES=ON \
  -DPERCEPTION_STRICT_WARNINGS=ON
cmake --build "$BF_BUILD" -j4
ctest --test-dir "$BF_BUILD" --output-on-failure
~~~

后续使用 `bevfusion_det_demo`、`bevfusion_det_module_probe`、`bevfusion_det_api_test` 三个程序。GPU 测试 SKIP/返回 77 不代表硬件验收通过。不要复用不同 TensorRT、GPU 架构或 Mock 配置的旧构建缓存。

## 3. 构建 Engine

先在目标 GPU 构建 FP32 基线。BEVFusionDet V2 的唯一部署构建入口不需要 TensorRT Python 绑定：

~~~bash
BF_DEPLOY="$BF_DEPLOY_ROOT/fp32"
"$PY_DEPLOY" -B "$SDK_ROOT/tools/bevfusion_det/build_bevfusion_det_engines.py" \
  --source "$BF_EXPORT" --output-dir "$BF_DEPLOY" \
  --precision fp32 --trtexec "$TRTEXEC" \
  --workspace-mib 2048 --optimization-level 3 --device "$DEVICE"
~~~

生成 `model.yaml`、`assets/{camera,bev_features,query_decoder}.engine`、`assets/lidar_sparse.onnx` 和三个 `*.build.log`。部署 manifest 保留 `model_spec`、图端口、Query 连接和 `source_provenance`。

此工具使用 `--skipInference`，只构建 Engine，不做数值验收。FP32 禁用 TF32；FP16 允许混合精度，普通模块外部 Float32 I/O 和 Int64 Query ID 不变，稀疏 libspconv 图始终使用 FP16。不要将 `lidar_sparse.onnx` 交给 trtexec。

可选混合 FP16 使用独立目录，不能沿用 FP32 验证结论：

~~~bash
BF_DEPLOY_FP16="$BF_DEPLOY_ROOT/fp16"
"$PY_DEPLOY" -B "$SDK_ROOT/tools/bevfusion_det/build_bevfusion_det_engines.py" \
  --source "$BF_EXPORT" --output-dir "$BF_DEPLOY_FP16" \
  --precision fp16 --trtexec "$TRTEXEC" \
  --workspace-mib 2048 --optimization-level 3 --device "$DEVICE"
~~~

已有合规 V2 部署包可直接使用其中的 `model.yaml` 和资产，无需重新构建或转换配置。

## 4. 验证冻结 case 的模块和原始输入整链

构建器不复制参考数据；运行时验证固定从 `PACKAGE/source/` 读取完整源包。先复制，再验证，不改写原 `export/`：

~~~bash
test ! -e "$BF_DEPLOY/source" && cp -a -- "$BF_EXPORT" "$BF_DEPLOY/source"
BF_VERIFY="$BF_DEPLOY_ROOT/verify-fp32"
"$PY_DEPLOY" -B "$SDK_ROOT/tools/bevfusion_det/validate_bevfusion_det_runtime.py" \
  --package "$BF_DEPLOY" --build-dir "$BF_BUILD" \
  --output-dir "$BF_VERIFY" --device "$DEVICE"
~~~

该工具覆盖冻结的正常/禁用相机 case，执行原始 JPEG/PNG/点云 → 公共 Infer、API 事务检查、独立模块探针、预处理、Geometry/Pooling、Query 及 Decode 对照。每个 case 使用自己的标定和禁用槽，不将中间张量当作公共 SDK 输入。输出阈值设为 0 做严格对照；模型自身的阈值仍生效。

正常完成比较后，查看 `$BF_VERIFY/validation-report.json`：

| 字段 | 含义 |
|---|---|
| isolated_acceptance_passed | 固定参考输入的模块、预处理、Geometry/Pooling、Query 选择器及 Decode 检查均通过 |
| strict_end_to_end_acceptance_passed | 原始输入整链的 Query 候选集合、类别、检测数及全部输出误差满足门槛 |
| stage3_complete | 上述两项同时通过；为 true 时命令才返回 0 |

严格整链要求候选集合一致、类别及数量一致，全部匹配框的位置/尺寸误差不超过 0.02 m、Yaw 不超过 0.02 rad、分数不超过 0.001。返回非零须区分数值失败和执行异常：报告已生成时检查失败项、Query added/removed 及 LiDAR-only 对照；未生成时先查看终端和各 case 日志。不要用 `|| true` 掩盖失败，启用 `set -e` 的终端会在非零返回处停止。

2026-12-11 的历史原模型 FP32 严格整链 FAIL、混合 FP16 模块及整链 FAIL 仍保留在 [验证状态](VALIDATION.md)；本次源包必须重新验证，不能以导出侧通过替代 SDK 结果，也不预填本次 SDK 结论。

对第 3 节可选 FP16 包独立验证：

~~~bash
test ! -e "$BF_DEPLOY_FP16/source" && cp -a -- "$BF_EXPORT" "$BF_DEPLOY_FP16/source"
"$PY_DEPLOY" -B "$SDK_ROOT/tools/bevfusion_det/validate_bevfusion_det_runtime.py" \
  --package "$BF_DEPLOY_FP16" --build-dir "$BF_BUILD" \
  --output-dir "$BF_DEPLOY_ROOT/verify-fp16" --device "$DEVICE"
~~~

如需手动运行包内原始 case，使用 `tools/bevfusion_det/prepare_bevfusion_det_cases.py --package ... --output-dir ... --device ...` 生成各 case 的 `.config.yaml` 和 `.frame.yaml`，再将对应的一对文件交给 Demo。该准备器启用诊断目录，重复运行须重新准备到新目录，或显式更换/关闭配置的 `diagnostic_directory`；已有 `infer_1/` 会被拒绝。

## 5. 运行 Xtreme1 样例并输出 BEV 图

此节使用 SDK 仓库内两帧 Xtreme1 原始传感器数据，与第 4 节冻结参考 case 分开。可用于接口和完整推理烟测；没有 GT，不能证明 mAP 或数值等价。即使严格验收失败，也可单独运行此节诊断，但不能据此改写验收结论。

~~~bash
BF_PREPARED="$BF_DEPLOY_ROOT/xtreme1-prepared"
"$PY_DEPLOY" -B "$SDK_ROOT/tools/bevfusion_det/prepare_bevfusion_det_xtreme1.py" \
  --data-dir "$SDK_ROOT/tests/data/bevfusion" \
  --model-config "$BF_DEPLOY/model.yaml" --output-dir "$BF_PREPARED" \
  --device "$DEVICE" --score-threshold 0.3

"$PY_DEPLOY" -B "$SDK_ROOT/tools/bevfusion_det/run_bevfusion_det_xtreme1.py" \
  --prepared-dir "$BF_PREPARED" --model-config "$BF_DEPLOY/model.yaml" \
  --demo "$BF_BUILD/bevfusion_det_demo" \
  --output-dir "$BF_DEPLOY_ROOT/xtreme1-run-score03" \
  --score-threshold 0.3 --range-m 20 --keep-library-env
~~~

准备器输出 `runtime.yaml`、`jobs.yaml`、各帧 `.frame.yaml` 和 Float32 XYZIH 点文件；运行器通过公共 Demo 批量推理，输出 `detections.jsonl`、运行配置和每帧 `*.bev.png`。`--keep-library-env` 保留第 1 节设置的动态库路径。

本实验五个槽为 `camera_image_0`…`camera_image_4`，与 Xtreme1 样例同名，不需要映射。其他模型槽名称不一致时，显式增加 `--slot-map mapping.yaml`（模型槽 → Xtreme1 槽，一一对应），不按位置猜测。准备器使用单位 `T_ego_from_lidar`，仅适用于将输出坐标定义为与模型 LiDAR 相同的烟测；真实部署必须填写实际外参、标定、参考系、时间约束和禁用槽。切换设备须重新准备配置。

### 本地 nuScenes 风格 Recording

`prepare_bevfusion_det_nus.py` 支持本地 Recording 导出目录（`sample.json`、`sample_data.json`、`sensor.json`、`calibrated_sensor.json`、`samples/LIDAR/` 与各相机目录），不支持官方 nuScenes 的微秒时间戳及原始 LiDAR BIN。通过 token 关联传感器记录和显式文件路径，按 `sample.frame_index` 排序，保留各传感器真实 `timestamp_ns`；不按文件名或时间戳近似匹配。

~~~bash
"$PY_DEPLOY" -B "$SDK_ROOT/tools/bevfusion_det/prepare_bevfusion_det_nus.py" \
  --dataset-root /absolute/path/recording_exported \
  --runtime /absolute/path/runtime.yaml \
  --model-config "$BF_DEPLOY/model.yaml" \
  --output-dir "$BF_DEPLOY_ROOT/recording-prepared" \
  --device "$DEVICE" --score-threshold 0.3
~~~

`--runtime` 必须提供与该 Recording 和模型槽位匹配、已确认的真实标定（包括原始鱼眼 K/D、矫正后 K' 和尺寸、外参）；工具不估算标定或复制其他车辆的参数。点云必须已位于 Ego 系，runtime 中两个 frame_id 均为 `ego` 且 `T_ego_from_lidar` 为单位变换；工具复用 PCD 解析器（仅剔除非有限 XYZ），不重复变换、运动补偿、范围过滤或下采样。原始图像保留绝对路径，由 SDK 根据 runtime 进行去畸变。

默认 BF1111 模型槽位映射为 `camera_image_0..4` 分别对应 `CAM_BACK`、`CAM_FRONT`、`CAM_FRONT_EXT`、`CAM_LEFT`、`CAM_RIGHT`。其他相机布局通过 `--slot-map` 提供模型槽 → 物理目录的 YAML 映射，并同步使用匹配的 runtime。若元数据文件引用和传感器名称不能唯一确定目录，可通过 `--sensor-map` 显式提供物理目录 → sensor token 的 YAML 映射。不固定 Recording token 或帧数。

默认转换全部 Sample；可用 `--start`、`--count` 选择子序列，`--expected-frames` 核对源数据总帧数。输出包括 `runtime.yaml`、`jobs.yaml`、前最多20帧的 `jobs_smoke.yaml`、`camera_slot_map.yaml`、各帧配置和 XYZIH 点文件，可直接用于现有 Benchmark 和批量可视化工具。源图像不复制，移动数据目录后需更新路径或重新准备。EgoPose 不用于本检测准备器，不生成虚假的运动补偿。

## 6. 安装后使用公共 C++ 示例

正式 SDK 使用独立目录，关闭测试和示例构建；依赖设置沿用第 2 节，可按 [构建与安装](BUILD_AND_RUN.md) 安装到自定义前缀。安装本身不代表模型数值验收完成。安装包提供 SDK 库、头文件、CMake 配置和版本查询，不包含 Python 工具或示例程序。

独立应用通过 `find_package(Perception 0.4.0 EXACT CONFIG REQUIRED COMPONENTS BEVFusionDet)` 链接 `Perception::perception`。单帧和持续推理的构建/调用命令见 [minimal](../examples/minimal_bevfusion_det/README.md)、[streaming](../examples/streaming_bevfusion_det/README.md)；可使用第 5 节的 `runtime.yaml`、任一 `.frame.yaml` 或 `jobs.yaml`。核对消费者加载的是安装前缀中的 `libperception.so`，并保留相同 CUDA/TensorRT 库环境。

正式 C++ Infer 需要部署 `model.yaml`、其引用的 `assets/` 和实际 `runtime.yaml`；`source/`、NPZ、ONNX Runtime、Python 和模块探针是离线交接/验证资产。移动目录后核对运行配置中的模型与数据路径。安装和性能分别见 [打包](PACKAGING.md)、[Benchmark](BENCHMARK.md)。

## 部署配置与公共输入

[models/bevfusion_det/runtime.example.yaml](../models/bevfusion_det/runtime.example.yaml) 是部署配置模板：`model_config` 指向部署 manifest；填入真实标定、坐标和设备参数后使用。

| 项目 | 契约 |
|---|---|
| 点云 | Host/HostPinned 交错 Float32，字段 x/y/z/intensity/has_intensity，允许重排和 stride；输入已在 model_frame_id；容量及体素采样遵循模型规格和实现上限 |
| 图像 | Host/HostPinned 单平面 RGB8，按 model_spec.camera_slots 的 ID 匹配，支持 row stride，不支持 BGR/NV12/Device 图像；可按槽选择原始鱼眼输入 |
| 标定 | cameras 表示模型使用的矫正后针孔 K'、尺寸和外参；可选 camera_undistortions 表示原始鱼眼 K/D/尺寸。它们不能与 model_calibrations 同时使用 |
| 坐标 | T_ego_from_lidar 为显式竖直刚体变换；输出 Ego FLU，几何中心、m/rad |
| 时间 | 非负时间戳，与 Context 差不超过 max_time_delta_ns；上游负责同步和运动补偿，去畸变由 BEVFusionDet 按配置执行 |
| 输出 | DetectionResult；不输出 OCC、轨迹或未确认语义的速度 |

`cameras` 中的 `width`、`height`、`intrinsic` 始终描述模型训练时看到的矫正后针孔图像。若对应槽位出现在 `camera_undistortions` 中，输入 `ImageView.width/height` 必须匹配原始图像尺寸，SDK 在 GPU 上先执行 ROI Remap，再复用现有 Bicubic Resize 和 Normalize；没有该项的槽位仍要求输入已矫正图像。每个槽位可独立选择，两种输入可在同一模型中混用。

`camera_undistortions` 只接受 `model: opencv_fisheye`，`source_intrinsic` 顺序为 `[fx, fy, cx, cy]`，`coefficients` 顺序为 `[k1, k2, k3, k4]`。插值和边界规则固定为 OpenCV `INTER_LINEAR` / `BORDER_CONSTANT`，`border_rgb` 默认为黑色；第一版矫正旋转固定为单位矩阵。`cameras.intrinsic` 必须提供训练预处理实际使用的目标 K'，SDK 不会自动估算焦距、balance 或 ROI。该配置仅适用于 `cameras` 标定方式，不适用于预先计算矩阵的 `model_calibrations`。

Remap Plan 在实例初始化时生成并缓存，只为现有预处理 Crop ROI 生成映射；每帧上传原始 RGB8、执行 CUDA Remap，再进入原有两阶段 Bicubic 和 Normalize。不会生成完整的中间矫正图像，也不会改变 Sparse Depth、Frustum Geometry、Pooling 或 V2 模型资产。训练侧的目标 K'、输出尺寸、边界和插值必须与运行配置一致。

输入布局、内存容量及数值必须合法。图像缓冲区覆盖最后一行有效字节即可。不允许通过 clamp 或补最小尺寸修正不合法检测结果。

分数过滤有两层：模型阈值 `model_spec.score_threshold` 为 0/null 时关闭分数过滤，否则严格 score > threshold；按模型 bottom center 做闭区间范围过滤，再转几何中心和 Ego。公共 `score_threshold` 默认 0.3，范围 [0,1]，最终 score >= threshold，设 0 只关闭最终过滤，不改变模型过滤或 Query 排序。

~~~cpp
#include <perception/bevfusion_det.hpp>
perception::BEVFusionDetConfig cfg;
auto status = perception::LoadBEVFusionDetConfig("runtime.yaml", cfg);
std::unique_ptr<perception::IBEVFusionDet> detector;
if (status.ok()) status = perception::CreateBEVFusionDet(cfg, detector);
perception::DetectionResult result;
if (status.ok()) status = detector->Infer(frame, result); // frame: FrameBundle
~~~

实例只创建一次，使用 `required_camera_ids()` 和 `object_classes()` 查询元数据。每帧同步串行 Infer；输入借用、输出拥有，失败保留旧结果，调用者不得将旧结果发布为当前帧。[API](API_SPEC.md) 与 [数据](DATA_SPEC.md) 定义错误及所有权。YAML/BIN/JPEG/PNG 读取器属于示例而非 SDK。

## 执行路径与数值约束

~~~text
点云 → GPU Voxelization/VFE → LiDAR SparseEncoder ─┐
   └→ GPU Sparse Depth ─┐                          │
图像 → 可选 GPU ROI Remap → Bicubic/Normalize → Camera → BEV Pooling ┤
                  实例私有双 Stream / Event 汇合 ──┘
                            ↓
             BEV Features → CPU Top-Q → Query Decoder → Decode
~~~

相机几何、Resize 系数及 Pooling 计划按实例缓存。Voxelization 保留点序与每体素前 max_points 个点；Bicubic 保留两次滤波间的 UInt8 舍入。Sparse Depth 重复像素覆盖写不保证固定仲裁。稀疏 ONNX 的空间参数、残差坐标血缘、Z 折叠及 output_bound 加载时校验；加载后按 ONNX lineage 编译容量计划。普通稀疏卷积的输出上界为输出网格容量与输入上界乘最大合法候选数中的较小值；SubM 继承输入占用数量。只有上界仍可能超限的节点才需要运行时检查。直接依赖 VFE 的节点按实际体素数判定是否需要 GPU 位图精确去重计数，根 SubM 可直接检查数量；检查结果合并进 VFE 元数据同步。若仍有需要中间坐标传播的动态节点，或 GPU 检查工作区超过有限预算（位图 8 MiB、轴映射累计 262144 项、单轴预计算 65536 次、候选上界 32 Mi 项），回退完整 CPU 精确传播。两条路径均在向网络提交前保护所有 output_bound，超限不截断额外坐标。不做跨帧流水线调度。
