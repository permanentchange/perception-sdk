# 工具入口

这些是源码树中的离线部署或开发工具，不是 SDK Runtime 依赖。C++ 应用只需公共头文件和 `Perception::perception`；最短调用示例见 [examples](../examples/README.md)。模型、数据和输出放在外部或忽略目录，以下导航不表示需要重新构建已有可用 Engine。

## 推荐入口

| 任务 | 主要入口 | 资产、依赖和说明 |
|---|---|---|
| 查询已安装 SDK 能力 | `perception-sdk-version --version`（源码 `perception_version.cpp`） | 正式安装工具，不加载 GPU 库；[构建](../docs/BUILD_AND_RUN.md) |
| CenterPoint v8 模型部署包 | `convert_centerpoint_model.py` | 已导出模型、PyYAML、目标机 trtexec；显式声明模型坐标；[CenterPoint](../docs/CENTERPOINT_VOXEL.md) |
| BEVFusionDet 常规 Engine 准备 | `build_bevfusion_det_engines.py` | 完整 V2 export.yaml/ONNX（含 frustum_axes）、PyYAML、目标机 trtexec；指定 FP32/FP16，输出新目录；[TensorRT 工具](../docs/TENSORRT_TOOLS.md) |
| 已有 BEV 资产生成轻量配置 | `convert_bevfusion_det_model.py` | 已有 V2 部署模型 YAML 和 Engine；保留 model_spec/来源，拒绝 V1，不复制或重建资产 |
| 检查/构建通用 Engine | `tensorrt_model.py environment/build/inspect/validate` | 显式 CUDA/TRT 环境、NumPy/PyYAML/ONNX；参考验证另需 ONNX Runtime；离线工具，不是通用 SDK Engine 框架 |
| 原始 Xtreme1 传感器准备 | `prepare_bevfusion_det_xtreme1.py` | PCD/JPEG/标定、NumPy/Pillow/PyYAML；只生成 prepared 输入；[BEVFusionDet](../docs/BEVFUSION_DET.md) |
| 重跑 prepared 输入及 BEV 图 | `run_bevfusion_det_xtreme1.py` | 真实 C++ Demo、已准备资产、NumPy/Pillow/PyYAML；CLI 阈值写入报告 |
| 场景内检测跟踪序列 | `prepare_grae_tracking_sequence.py` | 本地 nuScenes 风格 PCD/JPEG 元数据；不支持直接把官方微秒数据当纳秒；[检测跟踪](../docs/DETECTION_TRACKING.md) |
| CenterPoint/BEV 完整 Infer 计时 | `benchmark_centerpoint_voxel.py` / `benchmark_bevfusion_det.py` | 对应 C++ Demo、模型和真实输入；`benchmark_common.py` 为内部报告辅助；[Benchmark](../docs/BENCHMARK.md) |
| GRAE 完整 Update 计时 | `benchmark_grae_3dmot.py` | `grae_3dmot_benchmark`、模型及构造/真实连续序列，实际 N/M；[Benchmark](../docs/BENCHMARK.md#grae-3dmot) |
| 公开检测结果比较 | `compare_detections.py` | 已保存 JSON/JSONL；不执行模型，不是 mAP/MOT 指标 |

已有 GRAE SM89 Engine 直接按 [GRAE](../docs/GRAE_3DMOT.md) 配置，无需另建 GRAE 导出入口。上述 Python CLI 可用 `--help` 查看完整参数；本表不替代模型契约或实际验证记录。

## 开发诊断与专用工具

| 入口 | 用途 |
|---|---|
| C++ `centerpoint_reference` | 私有模块/参考结果诊断，需真实 CenterPoint 构建、模型和输入；不作为普通用户 API |
| C++ `bevfusion_det_module_probe` | 单模块 C++ 诊断；SDK 运行时不链接其 `module_probe.cpp` |
| C++ `grae_3dmot_module_probe` | load/spatial/temporal/cascade/suite/geometry/tracking；`grae_3dmot_tracking_probe.cpp` 是同一程序的实现，不是另一个 CLI |
| C++ `grae_3dmot_benchmark` | 私有开发计时工具，复用正式 GRAE 对象代码及公共 Update，观察实际 N/M；不安装 |
| `spconv_probe/` | 独立的 libspconv/ONNX 诊断工程，用于完整导出验证；不是 SDK 安装组件 |
| `run_hardware_checks.sh` | CenterPoint Host/Device 输入技术烟测和环境记录；需测试及示例目标，不是全模块硬件验收 |
| `build_bevfusion_det_model.py`、`validate_bevfusion_det_model.py` | V2 完整导出包/逐模块参考对照路径，需要额外参考与验证依赖；常规部署优先使用轻量入口 |
| `validate_bevfusion_det_runtime.py` | 真实 C++ 原始输入和模块探针参考对照，需 NumPy、PyYAML、ONNX Runtime、SciPy 和冻结参考包；失败报告不能解释为精度通过 |
| `prepare_bevfusion_det_cases.py` | 从 V2 冻结参考包准备公共 API JPEG/PNG 原始文件样例；NPZ 仅用于标定，保留供参考验证使用 |
| `prepare_bevfusion_det_output_test.py`、`summarize_bevfusion_det_output_test.py` | 特定训练导出/数据集的 Batch 输出检查及汇总；后者额外依赖 SciPy。不是通用部署步骤 |
| `trt_toolkit/` | TensorRT CLI 的内部 Python 实现包，没有独立部署入口 |

上述 SDK C++ 诊断程序在对应后端启用，且 `BUILD_TESTING` 或 `PERCEPTION_BUILD_EXAMPLES` 至少一项开启时构建。生产构建关闭两项，不构建 probe/reference/benchmark；测试命令和验证边界见 [构建](../docs/BUILD_AND_RUN.md)、[VALIDATION](../docs/VALIDATION.md)。安装消费者和连续链路检查入口位于 `tests/`，不另造一套推理实现。

BEVFusionDet 的 V2 接入使用专属 `bevfusion_det_contract.py`，与其他算法无私有实现依赖。Xtreme1 槽名不匹配时须显式 `--slot-map`；不存在隐式 V1 回退或旧常量补全。严格数值验收见 [VALIDATION](../docs/VALIDATION.md)。
