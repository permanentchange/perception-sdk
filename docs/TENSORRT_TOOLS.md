# TensorRT 离线工具

这些工具在**目标 GPU** 上构建、检查和验证 Engine，不属于 SDK 推理时依赖。Engine 不能假定跨设备、跨 GPU 架构或跨 TensorRT 版本可直接复用。

## BEVFusionDet V2 部署

已完成 `exp20261111` 训练侧导出的接入流程见 [BEVFusionDet](BEVFUSION_DET.md)，从已有 `work_dirs/deploy/exp20261111_epoch50/export` 开始。部署构建入口 `tools/bevfusion_det/build_bevfusion_det_engines.py` 使用 `tools/bevfusion_det/bevfusion_det_contract.py`，接受完整 `export.yaml` / ONNX 源包（含实际 Float32 `frustum_axes`），输出部署 `model.yaml`。源协议为 `format_version: 2`、`architecture: bevfusion_det`，部署协议为 `deployment_format_version: 2`、`kind: bevfusion_det`；不兼容或缺少字段时须重新导出。构建前检查模型规格、类别、相机槽、图端口和连接，不依赖训练环境。

仅需目标机 `trtexec`、Python 3/PyYAML：

~~~bash
# 在 perception-sdk 根目录执行；依赖路径按目标机实际安装设置。
EXPORT="$(cd ../mmdetection3d && pwd -P)/work_dirs/deploy/exp20261111_epoch50/export"
OUT="$PWD/test_outputs/bevfusion_det/exp20261111_epoch50"
TRTEXEC=/usr/src/tensorrt/bin/trtexec
python3 -B tools/bevfusion_det/build_bevfusion_det_engines.py \
  --source "$EXPORT" --output-dir "$OUT/fp32" --precision fp32 \
  --trtexec "$TRTEXEC" --device 0
# 可选：混合 FP16 变体，使用独立目录。
python3 -B tools/bevfusion_det/build_bevfusion_det_engines.py \
  --source "$EXPORT" --output-dir "$OUT/fp16" --precision fp16 \
  --trtexec "$TRTEXEC" --device 0
~~~

每次构建三个普通 TensorRT Engine，保留 libspconv SparseEncoder ONNX，并生成 `model.yaml` 和三个构建日志。FP32 禁用 TF32；FP16 允许混合精度，Engine 外部 Float32 I/O 和 Int64 Query ID 保持不变，稀疏 libspconv 图仍为 FP16。不要把稀疏 ONNX 交给 trtexec。输出目录必须不存在；重做时更换输出父目录，不覆盖已有资产。

此入口使用 `--skipInference`，**构建成功不等于数值精度验收通过**。`model.yaml` 保留 `model_spec`、Query 连接和 `source_provenance`。严格验证使用 `tools/bevfusion_det/validate_bevfusion_det_runtime.py`：先把完整源包复制到部署目录的 `source/`，再运行编译好的 Demo、API 测试和模块探针。完整命令、验证依赖和报告含义见 [严格验证](BEVFUSION_DET.md#4-验证冻结-case-的模块和原始输入整链)。FP32 与 FP16 必须分别验证。

已有合规 V2 部署包可直接使用 `model.yaml` 和它引用的 Engine/ONNX。移动部署包时保持相对资产路径，更新应用运行配置中的 `model_config`，无需转换 manifest。独立 Engine 的检查与数值诊断使用下述通用工具，不另建 BEVFusionDet 部署流程。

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
