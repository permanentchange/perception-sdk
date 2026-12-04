# GRAE-3DMOT TensorRT Runtime

本阶段实现独立的私有 C++ Runtime，不实现完整 Tracker。启用 `PERCEPTION_ENABLE_GRAE_3DMOT=ON` 后，`LoadGRAETrackerConfig` 真实加载部署和模型配置；`CreateGRAETracker` 仍返回 `NotSupported`。关闭 GRAE 时保留原不可用行为，Mock 使用原有独立实现。所有公开头文件与 API 保持不变。

模型来源为 [GRAE-3DMOT 固定提交](https://github.com/altkddhfcjs/GRAE-3DMOT/tree/63def8bde5e199a4e77fdf4fab76a4b3511fe132)。仅消费已经构建的 TensorRT 10.3 FP16 mixed Engine，外部 IO 为 FP32；不导出 ONNX，不重建 Engine。

## 模块职责

- `config.hpp/.cpp`：检查模型 schema、固定类别顺序、128 维特征、N/M Profile、Engine 文件以及部署配置；相对路径从所属 YAML 文件目录解析，失败保留原对象。公共 `object_classes` 为独立类别表，本阶段不执行类别映射。
- `engine.hpp/.cpp`：GRAE 专属 TensorRT 10 name-based adapter；检查真实 Engine 的精确端口数量、名称、方向、FP32 dtype、device/linear 格式、动态维度声明和唯一 Profile 的 MIN/OPT/MAX。检查 Context 推导出的输出 Shape，然后执行 `enqueueV3`。
- `runtime.hpp/.cpp`：每实例持有设备、单 CUDA Stream、两个 Engine/Context 和可复用设备 Buffer，提供私有 Spatial、Temporal、Cascade 入口。级联使用拥有存储的 Host 中间结果，按同一 Stream 同步传递；成功输出拥有自身存储，失败保留旧结果。校验失败可重试，CUDA/推理失败后需重建实例。仅支持同实例串行调用。
- `tools/grae_3dmot_module_probe.cpp`：链接同一 Runtime Object Library，真实执行 C++ 推理；不调用 trtexec 或 Python。私有符号不导出，未新增 SDK API。
- `cmake/GpuRuntimeDependencies.cmake`：CUDA Runtime、TensorRT nvinfer 和 yaml-cpp；检测器的 CUDA kernel、libspconv、Protobuf、插件依赖仍在 `GpuDependencies.cmake` 中。

Spatial 端口为 `coordinate_info [N,18]`、`spatial_info [N,N,19]`、`spatial_dist [N,N]` → `instance_feature [N,128]`。

Temporal 为 `instance_feature [N,128]`、`temporal_info [N,M,12]`、**`temporal_dist [M,N]`**、`tracked_feature [M,128]` → `motion_feature [N,128]`、**`affinity_logits [N,M]`**。Logits 不做 Sigmoid 或匹配。

模型配置声明范围 N=1/64/128、M=1/48/256，创建时与真实 Engine Profile 比较。运行时拒绝越界、错误 Shape/元素数和非有限输入，不截断。内部 Tensor 的 Shape 必须完整，包括零维轴；`N=0` 时返回 `[0,128]` 特征与 `[0,M]` affinity；`M=0,N>0` 时仅运行 Spatial，motion 等于 instance，affinity 为 `[N,0]`。直接调用 Temporal 且 M=0 时拷贝输入 instance。空输入不会提交给 TensorRT。

## 资产与构建（SmartCudaa 同样适用）

从仓库根目录执行。Engine、checkpoint、ONNX 和 reference 不进入 Git。下面的 `assets` 目录已被忽略，软链接仅建立一次，不覆盖已有文件。

```bash
export GRAE_ASSETS="$HOME/workspace/openmmlab/grae-deploy/artifacts"
export TRT_ROOT="$HOME/TensorRT-10.3.0.26/targets/x86_64-linux-gnu"
mkdir -p models/grae_3dmot/assets
ln -s "$GRAE_ASSETS/trt10.3-sm89-fp16/grae_spatial.engine" models/grae_3dmot/assets/
ln -s "$GRAE_ASSETS/trt10.3-sm89-fp16/grae_temporal.engine" models/grae_3dmot/assets/

cmake -S . -B build/grae -DCMAKE_BUILD_TYPE=Release \
  -DPERCEPTION_STRICT_WARNINGS=ON \
  -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF \
  -DPERCEPTION_ENABLE_BEVFUSION_DET=OFF \
  -DPERCEPTION_ENABLE_GRAE_3DMOT=ON \
  -DCUDAToolkit_ROOT=/usr/local/cuda \
  -DTENSORRT_ROOT="$TRT_ROOT" \
  -DPERCEPTION_GRAE_MODEL_CONFIG="$PWD/models/grae_3dmot/model.example.yaml" \
  -DPERCEPTION_GRAE_REFERENCE_DIR="$GRAE_ASSETS/reference"
cmake --build build/grae -j8
ctest --test-dir build/grae --output-on-failure
build/grae/perception-sdk-version --version
```

GRAE 默认 OFF；GRAE-only 不启用 CUDA 编译语言、不需要 NVCC 编译 kernel，也不需要 libspconv、Protobuf、Eigen 或 nvinfer_plugin。C++17、CUDA Runtime 开发包、TensorRT 10.3+（major 10）与 yaml-cpp 必需。实际 Engine 必须与部署 GPU 和 TensorRT 兼容。GRAE 与 Mock 同时启用会在 CMake 明确拒绝。

## C++ 诊断

`--model` 指定模型 YAML，`--device` 指定 GPU（默认 0）；`--deployment` 可附加验证公开配置加载器。单项模式的输入目录包含已有的 row-major FP32 `*.bin`。N 从 `coordinate_info.bin` 或 `instance_feature.bin` 元素数推导，M 从 `tracked_feature.bin` 推导；随后检查全部文件大小和 Runtime Shape。

```bash
build/grae/grae_3dmot_module_probe \
  --model models/grae_3dmot/model.example.yaml \
  --deployment models/grae_3dmot/deployment.example.yaml \
  --device 0 --mode load

# 分别替换 MODE 为 spatial、temporal、cascade
MODE=cascade
build/grae/grae_3dmot_module_probe \
  --model models/grae_3dmot/model.example.yaml --device 0 \
  --mode "$MODE" --input "$GRAE_ASSETS/reference/n64_m48"

# 完整基础验收：小/常规规模、切换 Shape、空输入、首帧、非法输入、生命周期
build/grae/grae_3dmot_module_probe \
  --model models/grae_3dmot/model.example.yaml \
  --deployment models/grae_3dmot/deployment.example.yaml \
  --device 0 --mode suite --input "$GRAE_ASSETS/reference"

# 可选上界烟测，使用已有 reference
build/grae/grae_3dmot_module_probe \
  --model models/grae_3dmot/model.example.yaml --device 0 \
  --mode cascade --input "$GRAE_ASSETS/reference/n128_m256"
```

Suite 在同一实例执行 `n1_m1 → n64_m48 → n1_m1` 的三个模式，验证输出 Shape/有限值；验证 N=0（M=0 和 M>0）、M=0、N/M 越界、负维度、错误元素数量、反置 temporal_dist、NaN 输入、失败保留旧结果和可重试。它还比较显式 Spatial→Temporal 与 Cascade 的连接结果，并重建/销毁三次。此比较仅检查连接，不设置模型精度误差阈值。

退出码 0=PASS，1=FAIL，77=SKIP。未提供外部模型配置时测试明确 SKIP；资产配置有效但没有 GPU/驱动时也 SKIP。显式提供配置但资产缺失、Engine 加载失败、Profile/端口不符、执行失败或 NaN/Inf 均 FAIL。没有外部资产时，GRAE CTest 仍存在并以 SKIP 返回，不伪造推理。

## 回归命令

```bash
cmake -S . -B build/grae-cpu -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF \
  -DPERCEPTION_STRICT_WARNINGS=ON
cmake --build build/grae-cpu -j8
ctest --test-dir build/grae-cpu --output-on-failure

cmake -S . -B build/grae-mock -DPERCEPTION_BUILD_MOCK=ON \
  -DPERCEPTION_STRICT_WARNINGS=ON
cmake --build build/grae-mock -j8
ctest --test-dir build/grae-mock --output-on-failure

# 三个模块同时构建，现有检测器算法测试一起执行
cmake -S . -B build/grae-all -DCMAKE_BUILD_TYPE=Release \
  -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=ON \
  -DPERCEPTION_ENABLE_BEVFUSION_DET=ON -DPERCEPTION_ENABLE_GRAE_3DMOT=ON \
  -DPERCEPTION_STRICT_WARNINGS=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DTENSORRT_ROOT="$TRT_ROOT" \
  -DPERCEPTION_GRAE_MODEL_CONFIG="$PWD/models/grae_3dmot/model.example.yaml" \
  -DPERCEPTION_GRAE_REFERENCE_DIR="$GRAE_ASSETS/reference"
cmake --build build/grae-all -j8
ctest --test-dir build/grae-all --output-on-failure
python3 -m unittest discover -s tests -p 'test_*.py'
```

## 本次实测结果（2026-12-04）

基于 `origin/main b883d8b`，Ubuntu x86_64、RTX 4090/SM89、CUDA 12.8.61、TensorRT 10.3.0.26，使用已有外部 Engine 和 reference。所有 C++ 构建启用严格警告。

| 检查 | 结果 |
|---|---|
| GRAE-only CTest | 10/10 PASS，无 SKIP |
| CPU/no-backend CTest | 9/9 PASS |
| Mock CTest | 11/11 PASS |
| CenterPoint + BEVFusionDet + GRAE CTest | 17/17 PASS，无 SKIP，含检测器 GPU 算子测试 |
| Python `test_*.py`（含架构边界） | 23/23 PASS |
| GRAE 真实 Spatial / Temporal / Cascade | n1_m1、n64_m48 全部 PASS，Shape 正确、全部有限 |
| GRAE 上界真实 Cascade | n128_m256 PASS，输出 `[128,128]`、`[128,128]`、`[128,256]`，全部有限 |
| GRAE 首帧/空输入/非法输入/切换 Shape/反复构造销毁 | Suite PASS；GPU 0 的 CTest 和 GPU 1 的直接诊断均 PASS |
| 错误 Profile、损坏 Engine、缺失配置、非法 Device | 诊断工具均返回 FAIL/1，符合预期 |
| 未指定模型、通过 CUDA_VISIBLE_DEVICES 隐藏 GPU | 均明确 SKIP/77，符合预期 |
| 现有检测器完整 C++ 烟测 | 联合构建的 BEVFusionDet 对已有两帧均 Infer 成功，0 失败；CenterPoint 对已有点云 Infer 成功（空检测），无数值验收 |
| 公共 API / 模块边界 / 资产隔离 | 公共头文件、检测器源码、Mock、公共 CUDA 工具无修改；无私有 GRAE 导出符号；GRAE-only 的直接依赖无 libspconv/Protobuf；模型及软链接不进入 Git |

这批结果仅验证流程、契约与基本生命周期，不代表跟踪精度或模型数值精度验收。现有检测器烟测日志位于本机忽略目录 `test_outputs/grae-detector-regression-dlit9v9y/`，CTest 结果位于各构建目录的 `Testing/Temporary/LastTest.log`。

## 本阶段之外

不实现 Geometry、Ego/Odom、Detection 转换、类别映射执行、运动预测、Sigmoid/关联、LAPJV、Track Manager、ID 或历史管理，不实现 `ITracker::Update` 或检测器到 Tracker 的链路。未进行 PyTorch/TensorRT 数值精度专项验证、性能优化、长时稳定性或 Orin 验证。
