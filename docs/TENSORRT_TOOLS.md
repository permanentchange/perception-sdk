# TensorRT 离线工具

这些工具在**目标 GPU** 上构建、检查和验证 Engine，不属于 SDK 推理时依赖。Engine 不能假定跨设备、跨 GPU 架构或跨 TensorRT 版本可直接复用。

## BEVFusionDet 常规部署

已完成 `exp20261111` 训练侧导出的接入流程见 [BEVFusionDet](BEVFUSION_DET.md)，从已有 `work_dirs/deploy/exp20261111_epoch50/export` 开始。两条构建入口共用 `tools/bevfusion_det_contract.py`，接受完整 `export.yaml` / ONNX 源包（含实际 Float32 `frustum_axes`），输出部署 `model.yaml`。源协议为 `format_version: 2`、`architecture: bevfusion_det`，部署协议为 `deployment_format_version: 2`、`kind: bevfusion_det`；不兼容或缺少字段时须重新导出。构建前检查模型规格、类别、相机槽、图端口和连接，不依赖训练环境。

推荐轻量入口，仅需目标机 `trtexec`、Python 3/PyYAML：

~~~bash
# 在 perception-sdk 根目录执行；依赖路径按目标机实际安装设置。
EXPORT="$(cd ../mmdetection3d && pwd -P)/work_dirs/deploy/exp20261111_epoch50/export"
OUT="$PWD/test_outputs/bevfusion_det/exp20261111_epoch50"
TRTEXEC=/usr/src/tensorrt/bin/trtexec
python3 -B tools/build_bevfusion_det_engines.py \
  --source "$EXPORT" --output-dir "$OUT/fp32" --precision fp32 \
  --trtexec "$TRTEXEC" --device 0
# 可选：混合 FP16 变体，使用独立目录。
python3 -B tools/build_bevfusion_det_engines.py \
  --source "$EXPORT" --output-dir "$OUT/fp16" --precision fp16 \
  --trtexec "$TRTEXEC" --device 0
~~~

每次构建三个普通 TensorRT Engine，保留 libspconv SparseEncoder ONNX，并生成轻量 `model.yaml` 和三个构建日志。FP32 禁用 TF32；FP16 允许混合精度，Engine 外部 Float32 I/O 和 Int64 Query ID 保持不变，稀疏 libspconv 图仍为 FP16。不要把稀疏 ONNX 交给 trtexec。输出目录必须不存在；重做时更换输出父目录，不覆盖已有资产。

此入口使用 `--skipInference`，**构建成功不等于数值精度验收通过**。`model.yaml` 保留 `model_spec`、Query 连接和 `source_provenance`。常规路径的严格验证使用 `tools/validate_bevfusion_det_runtime.py`：先把完整源包复制到部署目录的 `source/`，再运行编译好的 Demo、API 测试和模块探针。完整命令、验证依赖和报告含义见 [严格验证](BEVFUSION_DET.md#4-验证冻结-case-的模块和原始输入整链)。FP32 与 FP16 必须分别验证。

## BEVFusionDet 可选完整参考构建

`tools/build_bevfusion_det_model.py` 是常规轻量构建的另一条路径，不必重复执行。它构建并对照 FP32/FP16 两种稠密 Engine，只有 `--deploy-precision` 选中的变体通过模块门槛才发布成功部署目录；保存 `source/`、Engine 变体、端口、构建环境和逐模块报告。

该路径需要完整 TensorRT 发行目录，包含 `include/`、`lib/`、`python/` 下与当前 Python ABI/架构匹配的 TensorRT wheel，以及可用的 `nvidia-smi`；另需 NumPy、PyYAML、ONNX 和 ONNX Runtime。工具隔离加载发行目录的 Python 绑定，不使用环境中其他 TensorRT Python 包。系统 `/usr` 布局不自动满足这些条件，尤其在 Orin 上应先核对完整依赖。

~~~bash
# 沿用上一节 EXPORT/OUT；完整发行目录和 CUDA 路径按目标机设置。
TRT_ROOT=/path/to/TensorRT-10.3
CUDA_ROOT=/usr/local/cuda-12.8
RICH="$OUT/reference-build-fp32"
python3 -B tools/build_bevfusion_det_model.py \
  --source "$EXPORT" --output-dir "$RICH" \
  --tensorrt-root "$TRT_ROOT" --cuda-root "$CUDA_ROOT" --device 0 \
  --deploy-precision fp32 --workspace-mib 4096 \
  --optimization-level 3 --warmup 2 --iterations 10

# 重新加载所选变体，以新报告文件保存复验结果。
python3 -B tools/validate_bevfusion_det_model.py \
  --package "$RICH" --tensorrt-root "$TRT_ROOT" --cuda-root "$CUDA_ROOT" \
  --device 0 --report "$OUT/reference-selected-recheck.json"
~~~

`validate_bevfusion_det_model.py` 的 `--all-variants` 可要求所有 FP32/FP16 变体都通过。它依赖完整参考构建记录的 `source_contract`、`engine_variants` 和阈值报告，**不能用于轻量构建包**；仅补 `source/` 也不会生成这些字段。完整参考构建仍需按 [严格验证](BEVFUSION_DET.md#4-验证冻结-case-的模块和原始输入整链) 使用 `validate_bevfusion_det_runtime.py` 验证原始输入 C++ 整链，无需再次复制已有的 `source/`。

构建器分别记录 built/loaded/executed/numerically_validated；可选 `--spconv-probe` 仅检查稀疏加载，不能替代数值执行。层级精度策略可通过 `--build-policy models/bevfusion_det/engine-build.example.yaml` 设置，但其中层名和门槛须针对实际模型核对。完整参考构建的模块报告与 C++ 运行时严格门槛分别判断，不能互相替代。

`tools/convert_bevfusion_det_model.py --model-config ... --output ...` 只精简已有部署 manifest，不迁移、复制或重建 Engine；它不能把源 `export.yaml` 直接变成可运行模型。转换后保留模型规格、类别/相机槽、Query 连接和来源信息，资产路径相对新 YAML 调整；迁移时仍须携带它引用的 Engine/ONNX。

## 通用 TensorRT Engine 工具

`tools/tensorrt_model.py` 需显式指定兼容的 `TRT_ROOT` 和 `CUDA_ROOT`，以及 Python 3、NumPy、PyYAML、ONNX；数值验证还需 ONNX Runtime。它为当前 Python ABI 选择 TensorRT wheel，隔离运行库搜索路径，不修改系统安装。

~~~bash
PY=python3
TRT_ROOT=/path/to/TensorRT-10.3
CUDA_ROOT=/usr/local/cuda-12.8

"$PY" -B tools/tensorrt_model.py environment \
  --tensorrt-root "$TRT_ROOT" --cuda-root "$CUDA_ROOT" --device 0

"$PY" -B tools/tensorrt_model.py build \
  --tensorrt-root "$TRT_ROOT" --cuda-root "$CUDA_ROOT" \
  --onnx /path/model.onnx --output-dir /path/new_engine_dir \
  --precision fp32 --workspace-mib 4096

"$PY" -B tools/tensorrt_model.py inspect \
  --tensorrt-root "$TRT_ROOT" --cuda-root "$CUDA_ROOT" \
  --engine /path/new_engine_dir/model.engine --report /path/inspect.json
~~~

可通过 `validate` 命令及固定 NPY/NPZ case 对照 Engine 输出与参考值，检查 IO 张量名、Shape、类型、profile、格式、非有限结果和误差阈值。对于动态输入须显式声明各 optimization profile；工具不会在运行时隐式转换模型 dtype。

## 测试边界

- `tests/tensorrt_tools_test.py` 是通用工具的离线单元测试，不需要 TensorRT GPU。
- `tests/tensorrt_gpu_test.py` 是需显式环境和真实 GPU 的独立工具测试，不应与 CPU CI 结果混淆。
- 构建日志、Engine Inspector 与数值报告应留在独立输出目录；不要覆盖原 ONNX 或直接改写模型权重。
- `test_outputs/` 以及构建结果由 Git 忽略，不能代替版本受控的源码或模型许可。

部署前仍需运行真实传感器输入，并参考 [验证状态](VALIDATION.md) 确认精度与长稳验收。
