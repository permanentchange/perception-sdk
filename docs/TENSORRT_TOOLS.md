# TensorRT 离线工具

这些工具在**目标 GPU** 上构建、检查和验证 Engine，不属于 SDK 推理时依赖。Engine 不能假定跨设备、跨 GPU 架构或跨 TensorRT 版本可直接复用。

## BEVFusionDet 常规部署

BEVFusionDet 两条构建入口统一使用 `tools/bevfusion_det_contract.py`，只接受完整的源格式 V2（含原始 Float32 `frustum_axes`），输出部署格式 V2；V1 和缺少采样轴的旧 V2 明确拒绝。类别、相机槽、图端口、连接及溢出检查在构建前完成，不引入训练环境依赖。

推荐的轻量入口只依赖目标机的 `trtexec`、Python 3/PyYAML 和已有 `export.yaml` / ONNX：

~~~bash
EXPORT=/path/to/onnx_export
OUT="$PWD/test_outputs/bevfusion_det"
python3 -B tools/build_bevfusion_det_engines.py \
  --source "$EXPORT" --output-dir "$OUT/fp32" --precision fp32 \
  --trtexec /usr/src/tensorrt/bin/trtexec
python3 -B tools/build_bevfusion_det_engines.py \
  --source "$EXPORT" --output-dir "$OUT/fp16" --precision fp16 \
  --trtexec /usr/src/tensorrt/bin/trtexec
~~~

每次构建三个普通 TensorRT Engine，保留 libspconv SparseEncoder ONNX，并生成轻量 `model.yaml`。FP16 允许混合精度，Engine 外部 Float32 I/O 和 Int64 Query ID 保持不变；禁用 TF32。输出目录必须不存在。**构建成功不等于数值精度验收通过。**

也可用 `tools/convert_bevfusion_det_model.py` 将已有的 V2 部署模型 YAML 转成不复制资产的轻量运行配置。模型与推理示例见 [BEVFusionDet](BEVFUSION_DET.md)。

## 通用 TensorRT Engine 工具

高级路径使用 `tools/tensorrt_model.py`，需显式指定兼容的 `TRT_ROOT` 和 `CUDA_ROOT`，以及 Python 3、NumPy、PyYAML、ONNX；数值验证还需 ONNX Runtime。它为当前 Python ABI 选择 TensorRT wheel，隔离运行库搜索路径，不修改系统安装。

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

`tools/build_bevfusion_det_model.py` 是可选的高级完整导出包/逐模块数值对照入口，可能需要导出参考、ONNX Runtime 和独立 libspconv 探针；**它不是通常部署所必需的步骤**。相关构建策略样例见 `models/bevfusion_det/engine-build.example.yaml`。

## 测试边界

- `tests/tensorrt_tools_test.py` 是通用工具的离线单元测试，不需要 TensorRT GPU。
- `tests/tensorrt_gpu_test.py` 是需显式环境和真实 GPU 的独立工具测试，不应与 CPU CI 结果混淆。
- 构建日志、Engine Inspector 与数值报告应留在独立输出目录；不要覆盖原 ONNX 或直接改写模型权重。
- `test_outputs/` 以及构建结果由 Git 忽略，不能代替版本受控的源码或模型许可。

部署前仍需运行真实传感器输入，并参考 [验证状态](VALIDATION.md) 确认精度与长稳验收。

BEVFusionDet 规格全部来自模型，不能通过修改版本号复用 V1 或给缺失字段补旧值。`model.yaml` 保留 `model_spec`、Query 连接和 `source_provenance`；转换器不重建/迁移 Engine。参考构建器继续分别记录 FP32/FP16 的 built/loaded/executed/numerically_validated，稀疏加载探针不能代替数值执行。当前 V2 数值失败和平台范围见 [VALIDATION](VALIDATION.md)。
