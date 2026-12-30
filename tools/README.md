# 工具入口

工具按算法分目录，公共工具直接位于 `tools/`；独立诊断工程和通用 Python 实现包保留自己的子目录。除安装后的版本查询外，这些工具不属于 SDK Runtime。C++ 应用只需公共头文件和 `Perception::perception`；调用示例见 [examples](../examples/README.md)。下列源码路径均相对于 `tools/`，模型、数据和输出保存在外部或 Git 忽略目录。

## BEVFusionDet：`bevfusion_det/`

只支持 V2 模型契约。已有合规 V2 `model.yaml` 和资产可直接使用，无需重建 Engine；旧 runtime 字段或相机结构需显式离线迁移。完整部署及验证步骤见 [BEVFusionDet](../docs/BEVFUSION_DET.md)。

| 文件 | 用途 |
|---|---|
| `bevfusion_det/build_bevfusion_det_engines.py` | 从 V2 export.yaml/ONNX 使用目标机 trtexec 构建一套 FP32 或 FP16 Engine 和 model.yaml |
| `bevfusion_det/bevfusion_det_contract.py` | 内部模型契约与 runtime 坐标字段校验；不作为独立 CLI |
| `bevfusion_det/migrate_bevfusion_det_runtime.py` | 显式迁移旧坐标字段和相机结构，输出到新文件；保留已确认的坐标值和新版预处理 |
| `bevfusion_det/validate_bevfusion_det_runtime.py` | 冻结参考包严格模块及原始输入整链验证；需真实 C++ 程序、NumPy、PyYAML、ONNX Runtime、SciPy |
| `bevfusion_det/prepare_bevfusion_det_cases.py` | 从冻结参考包准备公共 API 原始 JPEG/PNG/点云输入；NPZ 仅用于标定 |
| `bevfusion_det/bevfusion_det_module_probe.cpp` | 单模块 C++ 诊断，构建为 `bevfusion_det_module_probe` |
| `bevfusion_det/prepare_bevfusion_det_xtreme1.py` | 原始 PCD/JPEG/标定 → prepared 输入；槽名不同时显式指定 `--slot-map` |
| `bevfusion_det/prepare_bevfusion_det_nus.py` | 本地 nuScenes 风格 Recording（纳秒元数据、PCD/JPEG/PNG）→ prepared；复用已确认的 runtime 坐标与标定，保持 XYZ |
| `bevfusion_det/run_bevfusion_det_xtreme1.py` | 批量运行 prepared 输入并输出 BEV 图 |
| `bevfusion_det/benchmark_bevfusion_det.py` | 复用 prepared 输入，以真实 C++ Demo 测量 Infer；见 [Benchmark](../docs/BENCHMARK.md) |

## CenterPointVoxel：`centerpoint_voxel/`

| 文件 | 用途 |
|---|---|
| `centerpoint_voxel/convert_centerpoint_model.py` | 从已有 v8 模型导出生成部署包，需声明模型坐标并使用目标机 trtexec；见 [CenterPoint](../docs/CENTERPOINT_VOXEL.md) |
| `centerpoint_voxel/benchmark_centerpoint_voxel.py` | 使用真实 C++ Demo 计时 |
| `centerpoint_voxel/centerpoint_reference.cpp` | 私有模块/参考结果诊断，构建为 `centerpoint_reference` |
| `centerpoint_voxel/run_hardware_checks.sh` | Host/Device 输入技术烟测及环境记录，需测试和示例目标；不是完整硬件验收 |

## GRAE-3DMOT：`grae_3dmot/`

| 文件 | 用途 |
|---|---|
| `grae_3dmot/prepare_grae_tracking_sequence.py` | 从本地纳秒时间戳的 nuScenes 风格元数据准备连续检测跟踪序列；BEV 输入复用其 V2 准备器；见 [检测跟踪](../docs/DETECTION_TRACKING.md) |
| `grae_3dmot/benchmark_grae_3dmot.py` | 真实序列或构造输入的 Update 计时；见 [Benchmark](../docs/BENCHMARK.md#grae-3dmot) |
| `grae_3dmot/visualize_grae_3dmot.py` | 已保存的跟踪结果、固定参考系历史轨迹、PNG/HTML/MP4 |
| `grae_3dmot/grae_3dmot_module_probe.cpp`、`grae_3dmot/grae_3dmot_tracking_probe.cpp` | 同一 C++ 模块诊断程序的实现，构建为 `grae_3dmot_module_probe` |

GRAE 部署使用已有 Engine 与配置，见 [GRAE](../docs/GRAE_3DMOT.md)。三个 Demo 统一链接共享 SDK，显式 batch/benchmark 模式；Python 只用 --demo 指定执行文件，不获取私有 N/M。原三帧程序和独立 consumer 工程已替换为文件输入 Demo。

## 检测 + 跟踪：`centerpoint_grae/`、`bevfusion_det_grae/`

| 文件 | 用途 |
|---|---|
| `centerpoint_grae/benchmark_centerpoint_grae.py` | Ego PCD Recording → 真实 CenterPoint Infer → GRAE Update |
| `centerpoint_grae/visualize_centerpoint_grae.py` | 消费联合 benchmark，显示跟踪、可选检测及历史轨迹/MP4 |
| `bevfusion_det_grae/benchmark_bevfusion_det_grae.py` | 现有 prepared 传感器输入 + Recording 位姿 → BEVFusionDet Infer → GRAE Update |
| `bevfusion_det_grae/visualize_bevfusion_det_grae.py` | 消费联合 benchmark，显示跟踪、可选检测及历史轨迹/MP4 |

完整输入、类别映射、planar 姿态及使用步骤见 [检测跟踪](../docs/DETECTION_TRACKING.md)。

## 公共工具

| 文件或目录 | 用途 |
|---|---|
| `benchmark_common.py` | 检测及跟踪工具共享的进程执行、环境和基本统计辅助，不是独立 CLI |
| `tracking_data.py` | 本地 Recording 时间/位姿索引、统一检测结果和显式输入适配 |
| `tracking_benchmark.py` | 跟踪应用共享的参数、资产记录、报告和联合入口编排 |
| `tracking_visualization.py` | 已保存跟踪结果的点云读取、历史轨迹渲染与视频编码 |
| `compare_detections.py` | 已保存检测结果的逐帧关联和几何/分数误差分析，不执行模型，不是 mAP/MOT 指标 |
| `install_common.sh` | 根目录两种平台安装入口的共享实现 |
| `perception_version.cpp` | 正式安装的 `perception-sdk-version --version` |
| `tensorrt_model.py` | 通用 Engine environment/build/inspect/validate 工具；见 [TensorRT 工具](../docs/TENSORRT_TOOLS.md) |
| `trt_toolkit/` | 通用 TensorRT CLI 内部 Python 实现包 |
| `spconv_probe/` | 独立 libspconv/ONNX 加载诊断工程，不依赖完整 SDK，不执行数值推理 |

Python CLI 可通过 `--help` 查看参数。C++ 诊断程序在对应后端启用且 `BUILD_TESTING` 或 `PERCEPTION_BUILD_EXAMPLES` 至少一项开启时构建；生产构建关闭两项，不安装开发诊断程序。测试和验证边界见 [构建](../docs/BUILD_AND_RUN.md)、[VALIDATION](../docs/VALIDATION.md)。
