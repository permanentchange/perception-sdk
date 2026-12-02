# TensorRT 离线构建与 BEVFusionDet 模型

本工具只处理离线资产，不改变 CenterPoint、IBEVFusion/BEVFusionResult 或公共
数据/错误约定，不提供 BEVFusionDet Infer。标准 ONNX 构建器不包含任何
CenterPoint Head 的名称、数量、shape 或 dtype 假设。

## 显式环境

当前实现支持 Linux、TensorRT 10.3+（major 10）、CUDA 12。需要 Python 3.8+
以及 NumPy、PyYAML、ONNX；数值验证需要 ONNX Runtime，明确使用 CPU provider。
当前机器已验证 `openmmlab_py38` 的这些依赖可用；工具不导入 PyTorch。

必须传入 `--tensorrt-root` 和 `--cuda-root`。工具从 TensorRT 原始发行目录中
选择当前 Python ABI 的 wheel，校验后解压到私有 cache，不运行 pip、不覆盖
环境中已安装的 TensorRT。子进程只使用显式 TRT/CUDA 库搜索目录，并检查
Python 版本、NvInferVersion.h、实际 `/proc/self/maps` 中加载的 nvinfer/parser/
cudart 路径，拒绝混装。报告记录实际库哈希、GPU/SM、CUDA Runtime/Driver API、
nvcc、驱动、绑定 wheel 和命令。

```bash
TRT_PYTHON=/home/zhouxiufeng/miniconda3/envs/openmmlab_py38/bin/python
TRT_ROOT=/home/zhouxiufeng/TensorRT-10.3.0.26
CUDA_ROOT=/usr/local/cuda-12.8

"$TRT_PYTHON" -B tools/tensorrt_model.py environment \
  --tensorrt-root "$TRT_ROOT" --cuda-root "$CUDA_ROOT" --device 0
```

Engine 不承诺跨平台、跨 TensorRT 版本或其他 GPU 架构兼容；目标端应重新构建。
不要把默认 PATH 的 trtexec 8.6 与本工具的 10.3 资产混用。

## 通用 ONNX → Engine

```bash
"$TRT_PYTHON" -B tools/tensorrt_model.py build \
  --tensorrt-root "$TRT_ROOT" --cuda-root "$CUDA_ROOT" --device 0 \
  --onnx /path/model.onnx --output-dir /path/model_engine_NEW \
  --precision fp32 --workspace-mib 4096 --optimization-level 3
```

输出是独立、不可覆盖的资产目录：`model.engine`、`build.json`、`builder.log`、
`engine-inspector.json`、`load.log`、`timing.cache`、`SHA256SUMS`。FP32 关闭
TF32；FP16 开启混合精度 tactics，默认仍保留原 ONNX IO 类型。构建后实际反序列化
并记录 Tensor 名称、输入输出方向、dtype、shape、profile、format、location。
“构建且加载”不等于“执行且数值验证”，四种状态独立记录。

支持任意数量的普通数据输入/输出、任意 rank、静态 shape、多动态 profile，
以及 FP32/FP16/Int32/Int64/Int8/UInt8/Bool 线性 IO。动态输入需 `--profiles`：

```yaml
- x: {min: [1, 3], opt: [2, 3], max: [8, 3]}
  y: {min: [1, 3], opt: [2, 3], max: [8, 3]}
```

profile 的键必须覆盖全部动态数据输入，固定维度不可改变，min≤opt≤max。
运行 case 可指定 `profile: 0`。当前不支持显式 shape-tensor 输入、零维长度、
数据依赖输出分配和 BF16/FP8 NumPy IO，遇到这些情况明确拒绝。

`--io-types` 可显式指定边界类型，示例：

```yaml
inputs: {x: float16}
outputs: {y: float32}
```

这是一项显式接口适配，必须另行验证，runner 不做隐式 dtype 转换。BEVFusionDet
构建不启用该适配，Query IDs 保持 Int64。`--constraints` 支持：

```yaml
- pattern: '/norm\d*/(ReduceMean|Sub|Pow|Add|Sqrt|Div|Mul)(?:_\d+)?$'
  precision: float32
```

约束必须匹配至少一层；使用 OBEY_PRECISION_CONSTRAINTS，实际匹配列表和
engine inspector 层格式被保存。它只约束执行精度，不修改 ONNX 运算、权重或
拓扑。`--timing-cache` 可复用兼容缓存，拒绝不兼容缓存。外部权重 ONNX 的
external data 必须位于模型目录内，额外记录其哈希，构建期间输入变化会失败。

## Engine 检查与固定输入验证

```bash
"$TRT_PYTHON" -B tools/tensorrt_model.py inspect \
  --tensorrt-root "$TRT_ROOT" --cuda-root "$CUDA_ROOT" \
  --engine /path/model_engine/model.engine --report /tmp/inspect_NEW.json

"$TRT_PYTHON" -B tools/tensorrt_model.py validate \
  --tensorrt-root "$TRT_ROOT" --cuda-root "$CUDA_ROOT" \
  --engine /path/model_engine/model.engine --onnx /path/model.onnx \
  --cases /path/cases.yaml --report /tmp/validation_NEW.json
```

case 文件格式（数组支持 NPY 或带 key 的 NPZ）：

```yaml
cases:
  - id: frame0
    profile: 0
    inputs:
      x: {file: inputs.npz, key: input_x}
    outputs:
      y: {file: reference.npz, key: original_output}
threshold: {mode: allclose, atol: 0.0001, rtol: 0.0001}
```

传入 ONNX 时实际运行 CPU ONNX Runtime；传入 outputs 时还比较固定原始参考。
输出 shape/dtype 必须相同，整数/Bool 必须精确相等。记录 max absolute error、
MAE、relative L2、max error/reference peak、每个阈值和误差最大 Tensor。
非有限输出明确失败，报告保持可解析。Norm 模式示例：

```yaml
threshold: {mode: norm, relative_l2: 0.02, max_abs_over_reference_peak: 0.05}
output_thresholds:
  probability: {mode: norm, relative_l2: 0.02, max_abs_over_reference_peak: 0.05, max_abs: 0.02}
```

所有输入（包括 Query IDs）原样固定，不在验证时重做排序。CUDA Event 时间
只统计 execute，排除主机传输；默认预热 2 次、执行 10 次，不是生产性能验收。
数值失败返回非零并保留报告；报告应写在封包目录外。

## BEVFusionDet 轻量 Engine 构建（含 Orin）

在目标 GPU 上，使用与 SDK 匹配的系统 TensorRT（10.3 或更新的 10.x）、trtexec 和 Python 3/PyYAML。无需独立 TensorRT wheel、ONNX Python 包或参考样本。先 source 对应安装的 env.sh，确保库路径和工具一致。

```bash
SOURCE=/path/to/onnx_export
OUT="$PWD/test_outputs/bevfusion_det"
python3 -B tools/build_bevfusion_det_engines.py \
  --source "$SOURCE" --output-dir "$OUT/fp32" --precision fp32
python3 -B tools/build_bevfusion_det_engines.py \
  --source "$SOURCE" --output-dir "$OUT/fp16" --precision fp16
```

默认 workspace 上限 2048 MiB，可通过 `--workspace-mib` 调整；`--trtexec` 指定实际工具（Orin 通常为 /usr/src/tensorrt/bin/trtexec）。每次仅构建所选精度的三个 Engine，复制原始 sparse ONNX，生成轻量 model.yaml；目录须不存在，失败保留构建日志，不生成可用配置。FP16 允许 TensorRT 混合精度，不保证全层 FP16；两种精度均禁用 TF32，保留原图 I/O 契约，由 SDK 加载时核对。SparseEncoder 仍由 libspconv 以 FP16 运行。此入口不做数值验收或应用开发侧逐层精度策略；应使用真实输入推理并比较 FP16 与 FP32 检测结果。

准备 Xtreme1 后，可用 `tools/benchmark_bevfusion_det.py --model-config "$OUT/fp16/model.yaml" --mode sequence --profile`（将 model.yaml 换为 FP32 路径即可比较）。详见 [Benchmark](BENCHMARK.md)。

## BEVFusionDet deployment bundle

```bash
"$TRT_PYTHON" -B tools/build_bevfusion_det_model.py \
  --tensorrt-root "$TRT_ROOT" --cuda-root "$CUDA_ROOT" --device 0 \
  --source /path/to/onnx_export \
  --output-dir /path/deployment_bundle_NEW \
  --deploy-precision fp32 \
  --build-policy models/bevfusion_det/engine-build.example.yaml \
  --spconv-probe build-bevfusion-det-model/spconv-probe/spconv_model_probe
```

此节是可选的开发侧 Engine 构建和数值对照工具，不是 SDK 的运行依赖。
直接读取 export.yaml 的图定义和 execution_plan，不要求输入封包、SHA256SUMS 或外部语义检查器。
按计划识别三个普通网络，不从文件名推断执行顺序。保留原始 sparse ONNX，绝不送入
普通 ONNX Parser。每个网络实际构建 FP32 和 FP16，检查 Engine 契约，并用
两帧固定主参考同时比较 CPU ONNX Runtime 和原 PyTorch 输出。默认 FP32
atol=rtol=1e-4；FP16 默认 relative L2≤2%、max error/peak≤5%，概率与 score
另有绝对误差上限。不会因原模型非确定性而放宽这些标准。

部署目录结构：

```text
deployment_bundle/
├── model.yaml
├── assets/{camera,bev_features,query_decoder}.engine
├── assets/lidar_sparse.onnx
├── reports/
│   ├── build-report.json
│   ├── validation-report.json
│   ├── libspconv.json
│   └── modules/<module>/<fp32|fp16>/  # 每个 Engine、日志、inspector、输出和报告
├── source/                           # 可选离线数值对照所需的原始导出和参考
├── provenance.json
└── README.md
```

`model.yaml` 保留全部原契约和数据连线，将三个 ONNX stage 显式替换为 TensorRT。
相机 mask、Camera-first、YX、图外 Voxelization/VFE、Depth/Geometry/Pooling、
Query 稳定排序、Score/Box Decode、原始导出无分数过滤/无最终 NMS、底部到几何中心、类别
和未确认速度单位均不丢失。稀疏 FP16→融合输入 FP32 的 cast stage 保持显式。

`--deploy-precision` 所选三个 Engine 必须全部通过才发布。非选中 FP16 变体
可以保留失败结果，但有明确 status，不作为部署资产。`--deploy-precision fp16`
在任何模块不通过时失败；不要把“6 个 Engine 已构建”写成“6 个数值验证通过”。
当前实验发现直接 FP16 的 Camera LayerNorm 和 BEV Local Scores 存在误差：
示例 policy 对 Camera LayerNorm 保持 FP32，经实测可显著降低误差。BEV FP16
Local Scores 在禁用相机帧仍可能不通过，默认部署选 FP32，不能靠放宽阈值通过。
`--tolerances` 如需显式改动，内容会出现在逐 Tensor 验证记录中。

输出先写 staging，失败保留 FAILURE.json、已构建资产与日志，不覆盖已有目录。
构建报告仍可记录 Engine 来源、构建参数和哈希以便开发排查，但不强制文件清单校验。
SDK 运行时无需 source/、reports/、provenance.json 或 SHA256SUMS；
已有 Engine 可直接通过 `tools/convert_bevfusion_det_model.py` 生成轻量推理配置。

独立复验部署包，不依赖训练仓库或原数据集：

```bash
"$TRT_PYTHON" -B tools/validate_bevfusion_det_model.py \
  --tensorrt-root "$TRT_ROOT" --cuda-root "$CUDA_ROOT" \
  --package /path/deployment_bundle --report /tmp/bevfusion_det_reload_NEW.json
```

默认验证选中的三个部署 Engine。加 `--all-variants` 会要求所有 FP32/FP16
变体通过；任何变体不合格则返回 1，即使默认部署的 FP32 全部合格。
原始同输入复跑差异保留在 `source/validation/reports/original_repeatability.json`，
不重新生成 Sparse Depth，不使用其他复跑结果替代主参考。

## libspconv 加载探针

这是离线 Parser/加载工具，不是 C++ Infer。编译使用 SDK 现有 Parser 源码：

```bash
cmake -S tools/spconv_probe -B build-bevfusion-det-model/spconv-probe \
  -DCUDAToolkit_ROOT=/usr/local/cuda-12.8 \
  -DSPCONV_LIBRARY=/path/perception-sdk/third_party/libspconv/lib/x86_64_cuda12.8/libspconv.so \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-bevfusion-det-model/spconv-probe -j4
```

需 SDK 既有 Protobuf/protoc 开发依赖。BEVFusionDet 构建时可传 `--spconv-probe`，记录
Parser 源码哈希、libspconv commit、实际库路径/哈希、加载状态和 IO 数量。
探针不执行 forward，不宣称稀疏数值通过；完整 libspconv 数值对照属于后续阶段。

## 测试和回归

```bash
"$TRT_PYTHON" -B -m unittest discover -s tests -p '*_test.py'

"$TRT_PYTHON" -B tests/tensorrt_gpu_test.py \
  --tensorrt-root "$TRT_ROOT" --cuda-root "$CUDA_ROOT" --device 2 \
  --output-dir build-bevfusion-det-model/generic_gpu_tests_NEW

ctest --test-dir build-x86_64.iSjLqN --output-on-failure
```

CPU 测试覆盖 profile/类型误差策略、错误环境、完整性、目录冲突与失败恢复，
也包含原有 CenterPoint 转换测试。真实 GPU 测试另构建静态单输入/输出和动态
多输入/输出模型，FP32/FP16、Int64 Gather、Bool 输出、两个 profile 的 min/opt/max
及实际 IO 类型约束；实际拒绝非法 ONNX、非法 profile、TensorRT 不支持的
LpPool p=3。模拟构建器测试不计入真实 GPU 结果。

## 运行时边界

BEVFusionDet 使用独立 Detection-only API，保留原 IBEVFusion Detection+OCC API。
首先对固定参考复现图外步骤及模块连接，再验证 Query、底部框过滤、坐标映射、
相机禁用和异常帧。原 Sparse Depth 重复写、Pooling 累加顺序、速度单位、
实际标定同步、FP16 对 Query 选择的影响及端到端 mAP 仍需独立验收。
