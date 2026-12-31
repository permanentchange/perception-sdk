# 离线工具入口

工具是源码应用，不属于 SDK Runtime。C++ 业务程序只依赖公共头文件和 `Perception::perception`；文件读取、数据集索引、计时和可视化由应用完成。模型、数据和生成输出保存在外部或 Git 忽略目录。

## 日常部署与执行

| 目录 | 工具 | 用途 |
|---|---|---|
| centerpoint_voxel | convert_centerpoint_model.py | v8 模型导出 → 目标机部署包；明确模型坐标与 trtexec |
| centerpoint_voxel | benchmark_centerpoint_voxel.py | 部署 YAML + --nus-root / --pcd-file / --pcd-dir → 真实 Infer |
| centerpoint_voxel | visualize_centerpoint_voxel.py | 保存检测结果 → BEV PNG/HTML/MP4 |
| bevfusion_det | build_bevfusion_det_engines.py | V2 export.yaml/ONNX → 目标机 Engine 和 model.yaml |
| bevfusion_det | benchmark_bevfusion_det.py | --runtime + --nus-root → 原始 PCD/图像直接 Infer |
| bevfusion_det | visualize_bevfusion_det.py | 保存检测结果 → BEV PNG/HTML/MP4，不执行推理 |
| grae_3dmot | deploy.py | 两个已有 ONNX → Spatial/Temporal Engine、日志及构建记录；使用 trtexec，详见 [输入输出](../docs/GRAE_3DMOT.md#从-onnx-构建-tensorrt-engine) |
| grae_3dmot | benchmark_grae_3dmot.py | 已有检测 + Recording 位姿，或外部 replay/构造输入 → Update |
| grae_3dmot | visualize_grae_3dmot.py | 保存跟踪结果 → 公共轨迹、速度、历史轨迹和视频 |
| centerpoint_grae | benchmark_centerpoint_grae.py / visualize_centerpoint_grae.py | 原始 Ego PCD → ICenterPointGRAETracker::Infer；离线绘图 |
| bevfusion_det_grae | benchmark_bevfusion_det_grae.py / visualize_bevfusion_det_grae.py | --runtime + --nus-root → IBEVFusionDetGRAETracker::Infer；离线绘图 |

不需要单独准备传感器文件。Recording 入口针对本地纳秒元数据及 PCD/JPEG/PNG，不是官方 nuScenes 输入。模型转换或 Engine 构建仍需事先完成；GRAE 使用单文件部署 YAML，包含 model、业务类别绑定及算法参数。相机标定及图像预处理来自已确认的 runtime，不由文件名猜测。

用法见 [检测 Benchmark](../docs/BENCHMARK.md)、[BEVFusionDet](../docs/BEVFUSION_DET.md)、[CenterPoint](../docs/CENTERPOINT_VOXEL.md) 和 [检测跟踪](../docs/DETECTION_TRACKING.md)。Python 统一用 --demo 选择执行文件；visualize 仅消费保存结果，--mp4/--rate 控制视频。

## 验证与诊断

| 工具 | 用途 |
|---|---|
| bevfusion_det/bevfusion_det_contract.py | 模型/runtime 契约校验内部模块 |
| bevfusion_det/migrate_bevfusion_det_runtime.py | 显式迁移旧配置，写新文件，不覆盖原配置 |
| bevfusion_det/validate_bevfusion_det_runtime.py | 冻结参考包的模块及原始输入整链数值验证 |
| bevfusion_det/prepare_bevfusion_det_cases.py | 严格验证专用的冻结 case 文件描述；不是日常数据准备 |
| bevfusion_det/bevfusion_det_module_probe.cpp | C++ 模块诊断 |
| centerpoint_voxel/centerpoint_reference.cpp | 私有模块/参考结果诊断 |
| centerpoint_voxel/run_hardware_checks.sh | Host/Device 技术烟测及环境记录 |
| grae_3dmot/grae_3dmot_module_probe.cpp、grae_3dmot_tracking_probe.cpp | GRAE 模块和状态诊断实现 |
| compare_detections.py | 已保存检测结果比较；不执行推理，也不是 mAP/MOT 指标 |
| spconv_probe/ | 独立 libspconv/ONNX 加载诊断工程 |

严格验证按需安装 NumPy、Pillow、PyYAML、ONNX Runtime、SciPy。C++ probe/reference 仅在对应后端启用且 BUILD_TESTING 或 PERCEPTION_BUILD_EXAMPLES 开启时构建；生产库不依赖它们。验证状态以 [VALIDATION](../docs/VALIDATION.md) 为准。

## 内部辅助与通用工具

| 文件 | 职责 |
|---|---|
| recording_data.py | 共享的元数据读取、PCD 时间索引、输入快照与帧选择 |
| bevfusion_det/recording.py | BEVFusion 相机槽/传感器关联及原文件描述 |
| point_cloud_io.py | 可视化用 PCD 读取；不执行模型 |
| benchmark_common.py | 检测及跟踪进程执行、统计和环境记录 |
| tracking_data.py / tracking_benchmark.py | EgoPose、保存检测的适配与跟踪应用编排 |
| tracking_visualization.py | 公共跟踪结果和历史轨迹渲染 |
| install_common.sh | x86_64 / Orin 平台安装流程 |
| perception_version.cpp | 安装后的 perception-sdk-version |
| tensorrt_model.py / trt_toolkit/ | 通用 Engine 构建、检查和验证，见 [TensorRT 工具](../docs/TENSORRT_TOOLS.md) |

辅助模块不是独立用户入口。Python CLI 可通过 --help 查看参数。

检测＋跟踪＋预测提供 `centerpoint_grae_cv_predictor_demo`、`bevfusion_det_grae_cv_predictor_demo`，通过公开整体接口执行。对应工具位于 `tools/centerpoint_grae_cv_predictor/`、`tools/bevfusion_det_grae_cv_predictor/`；支持独立 `--predictor-config`、历史实线/未来虚线及 MP4 `--rate`。配置、调用与 CPU 独立预测见 [CVPredictor](../docs/CV_PREDICTOR.md)。

[GRAEKF](../docs/GRAE_KF.md) 提供独立跟踪、两种检测跟踪及其 CV 预测组合；各入口分别使用自己的 *_demo，保留已有输入、历史、MP4 和 --rate。原 GRAE 的行为不变。
