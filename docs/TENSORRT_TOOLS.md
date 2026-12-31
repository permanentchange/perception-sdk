# TensorRT 离线工具

在目标 GPU 上构建、检查和验证 Engine；不属于 SDK Runtime。不要假定跨 GPU 架构或 TensorRT 版本的 Engine 可直接复用。

## 算法部署入口

| 算法 | 入口与说明 |
|---|---|
| BEVFusionDet V2 | `tools/bevfusion_det/build_bevfusion_det_engines.py`：完整源 export.yaml/ONNX → 三个 TensorRT Engine、libspconv ONNX、model.yaml。仅需 trtexec 和 PyYAML，不依赖 TensorRT Python。完整命令、配置和严格验证见 [BEVFusionDet](BEVFUSION_DET.md)。 |
| CenterPointVoxel | `tools/centerpoint_voxel/convert_centerpoint_model.py`：已支持的 v8.0 导出 → 独立部署包（含 Head Engine、稀疏 ONNX、manifest）；见 [CenterPoint](CENTERPOINT_VOXEL.md)。 |
| GRAE-3DMOT / GRAEKF | `tools/grae_3dmot/deploy.py`：两个已有 ONNX → Spatial/Temporal 目标平台 Engine、构建日志及 build.json；调用 trtexec，统一生成动态 Profile，保持 FP32/LINEAR IO。输入输出见 [GRAE](GRAE_3DMOT.md#从-onnx-构建-tensorrt-engine)。 |

各工具只构建或准备部署资产；不自动证明数值一致。SparseEncoder ONNX 不交给 TensorRT。需要冻结输入的模块和整链验证时使用相应算法诊断工具，不另建平行 BEVFusionDet 部署流程。

## 通用 TensorRT Engine 工具

`tools/tensorrt_model.py` 需显式指定匹配的 TensorRT 安装包和 CUDA 根目录，以及 Python 3、NumPy、PyYAML、ONNX；数值验证另需 ONNX Runtime。自动选择当前 Python ABI 的 TensorRT wheel，隔离运行库搜索路径，不修改系统安装。

~~~bash
PY=python3
TRT_ROOT=/path/to/TensorRT-10.3
CUDA_ROOT=/usr/local/cuda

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

`validate` 对照固定 NPY/NPZ case 的 Engine 输出与参考值，检查 IO 名称、Shape、类型、profile、格式、非有限结果和误差阈值；动态输入须显式声明 optimization profile。具体参数可用各子命令 --help 查看。

通用工具 CPU 单元测试为 `tests/tensorrt_tools_test.py`，GPU 测试为 `tests/tensorrt_gpu_test.py`（需要显式配置和真实 GPU）。构建日志、Engine Inspector、验证报告放在独立输出目录，不覆盖输入资产。最终部署验收见 [VALIDATION](VALIDATION.md)。
