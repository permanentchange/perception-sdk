# 离线工具入口

工具是源码应用，不属于 SDK Runtime。C++ 业务程序只依赖公共头文件和 `Perception::perception`；文件读取、数据集索引、计时和可视化由应用完成。模型、数据和生成输出保存在外部或 Git 忽略目录。

## 统一命令约定

算法目录内统一使用 `benchmark.py`（执行并记录推理）、`deploy.py`（构建模型资产）、`visualize.py`（读取保存结果并绘图）。仅 CenterPointVoxel、BEVFusionDet 和 GRAE 提供部署工具；GRAEKF 复用 GRAE Engine。组合算法没有额外模型转换步骤。根目录通用工具保留描述性名称。

| 参数 | 含义 |
|---|---|
| `--config`, `-c` | 唯一完整算法配置 YAML；组合直接内嵌 detector/tracker/predictor；CenterPoint 可视化可用它补充类别名称 |
| `--input`, `-i` | 部署源、可视化结果目录或诊断包；具体文件/目录类型由入口规定 |
| `--output`, `-o` | 实际输出目录或文件，路径必须不存在；不是父目录 |
| `--iterations`, `-n` | 测量调用数；连续跟踪只截取前缀，不循环 |
| `--demo` | 对应的 C++ 可执行文件 |
| `--score-threshold` | benchmark 中的检测输出阈值；visualize 中的显示阈值 |
| `--trail-sec` | 跟踪可视化显示的历史时长，受保存历史上限约束 |

数据源保留明确名称：检测使用 `--nus-root`，CenterPoint 还支持互斥的 `--pcd-dir` / `--pcd-file`；独立跟踪使用 `--detections-dir`（配合 Recording 位姿）、`--sequence` 或 `--objects`。各入口只提供实际支持的参数。带单位的名称保留单位，如 `--range-m`、`--trail-sec`、`--workspace-mib`；仅上述四项提供短别名，不支持隐式缩写。

省略 `--output` 时，benchmark 在当前工作目录的 `test_outputs/<算法目录名>/benchmark/` 下创建唯一目录，visualize 在输入结果目录下创建唯一 `bev-*` 目录。部署及诊断目录必须显式指定。迁移的输出为 YAML 文件，通用 TensorRT inspect/validate 和检测比较的输出为 JSON 文件；inspect/compare 可省略文件输出并打印到标准输出。`--reuse-images` 是复用已有图像的专用入口，不与 `--output` 混用。

检测默认预热 10 次；Recording 跟踪默认且只允许 0 次；独立跟踪的构造输入和外部 replay 可消费连续前缀预热。详细时序见 [Benchmark](../docs/BENCHMARK.md)。此次 CLI 一次性切换，不保留旧文件名或旧参数别名；历史结果目录仍可读取。C++ Demo 名称保持原有约定；组合 Demo 改为一个完整配置参数。

```bash
python3 tools/centerpoint_voxel/deploy.py -i /path/to/v8_export -c models/centerpoint_voxel/config.example.yaml -o /path/to/new_model --assume-ego
python3 tools/centerpoint_voxel/benchmark.py -c /path/to/new_model/config.yaml --nus-root /path/to/recording --profile
python3 tools/bevfusion_det/benchmark.py -c /path/to/config.yaml --nus-root /path/to/recording --profile
python3 tools/centerpoint_grae_kf_cv_predictor/benchmark.py -c /path/to/config.yaml \
  --nus-root /path/to/recording
python3 tools/centerpoint_grae_kf_cv_predictor/visualize.py -i /path/to/run --mp4 --rate 1
```

## 日常部署与执行

| 目录 | 工具 | 用途 |
|---|---|---|
| centerpoint_voxel | deploy.py | v8 模型导出 → 目标机部署包；明确模型坐标与 trtexec |
| centerpoint_voxel | benchmark.py | 部署 YAML + --nus-root / --pcd-file / --pcd-dir → 真实 Infer |
| centerpoint_voxel | visualize.py | 保存检测结果 → BEV PNG/HTML/MP4 |
| bevfusion_det | deploy.py | V2 export.yaml/ONNX → 目标机 Engine 和完整 config.yaml |
| bevfusion_det | benchmark.py | --config + --nus-root → 原始 PCD/图像直接 Infer |
| bevfusion_det | visualize.py | 保存检测结果 → BEV PNG/HTML/MP4，不执行推理 |
| grae_3dmot | deploy.py | 两个已有 ONNX → Spatial/Temporal Engine、日志及构建记录；使用 trtexec，详见 [输入输出](../docs/GRAE_3DMOT.md#从-onnx-构建-tensorrt-engine) |
| grae_3dmot | benchmark.py | 已有检测 + Recording 位姿，或外部 replay/构造输入 → Update |
| grae_3dmot | visualize.py | 保存跟踪结果 → 公共轨迹、速度、历史轨迹和视频 |
| centerpoint_grae | benchmark.py / visualize.py | 原始 Ego PCD → ICenterPointGRAETracker::Infer；离线绘图 |
| bevfusion_det_grae | benchmark.py / visualize.py | --config + --nus-root → IBEVFusionDetGRAETracker::Infer；离线绘图 |
| grae_kf | benchmark.py / visualize.py | 已有检测 → IGRAEKFTracker::Update；离线绘图 |
| centerpoint_grae_kf / bevfusion_det_grae_kf | benchmark.py / visualize.py | 检测 + GRAEKF 整体推理；离线绘图 |
| centerpoint_grae_cv_predictor / bevfusion_det_grae_cv_predictor | benchmark.py / visualize.py | 检测 + GRAE + CV 整体推理；历史与未来轨迹 |
| centerpoint_grae_kf_cv_predictor / bevfusion_det_grae_kf_cv_predictor | benchmark.py / visualize.py | 检测 + GRAEKF + CV 整体推理；历史与未来轨迹 |

不需要单独准备传感器文件。Recording 入口针对本地纳秒元数据及 PCD/JPEG/PNG，不是官方 nuScenes 输入。模型转换或 Engine 构建仍需事先完成；GRAE 使用单文件部署 YAML，包含 model、业务类别绑定及算法参数。相机标定及图像预处理来自已确认的 runtime，不由文件名猜测。

用法见 [检测 Benchmark](../docs/BENCHMARK.md)、[BEVFusionDet](../docs/BEVFUSION_DET.md)、[CenterPoint](../docs/CENTERPOINT_VOXEL.md) 和 [检测跟踪](../docs/DETECTION_TRACKING.md)。Python 统一用 --demo 选择执行文件；visualize 仅消费保存结果，--mp4/--rate 控制视频。

## 验证与诊断

| 工具 | 用途 |
|---|---|
| bevfusion_det/bevfusion_det_contract.py | 模型/runtime 契约校验内部模块 |
| migrate_config.py | 显式迁移旧配置或组装完整组合配置，写新文件，不覆盖原配置 |
| bevfusion_det/validate.py | 冻结参考包的模块及原始输入整链数值验证 |
| bevfusion_det/prepare_cases.py | 严格验证专用的冻结 case 文件描述；不是日常数据准备 |
| bevfusion_det/bevfusion_det_module_probe.cpp | C++ 模块诊断 |
| centerpoint_voxel/centerpoint_reference.cpp | 私有模块/参考结果诊断 |
| centerpoint_voxel/run_hardware_checks.sh | Host/Device 技术烟测及环境记录 |
| grae_3dmot/grae_3dmot_module_probe.cpp、grae_3dmot_tracking_probe.cpp | GRAE 模块和状态诊断实现 |
| compare_detections.py | `--reference REF --input RESULT [--output REPORT.json]`；已保存检测结果比较，不执行推理，也不是 mAP/MOT 指标 |
| spconv_probe/ | 独立 libspconv/ONNX 加载诊断工程 |

严格验证按需安装 NumPy、Pillow、PyYAML、ONNX Runtime、SciPy。C++ probe/reference 仅在对应后端启用且 BUILD_TESTING 或 PERCEPTION_BUILD_EXAMPLES 开启时构建；生产库不依赖它们。验证状态以 [VALIDATION](../docs/VALIDATION.md) 为准。

## 内部辅助与通用工具

| 文件 | 职责 |
|---|---|
| algorithm_config.py | 单文件算法配置读取、路径解析与有效配置快照 |
| cli_common.py | 公共 CLI 参数、禁止隐式缩写及输出路径机制 |
| recording_data.py | 共享的元数据读取、PCD 时间索引、输入快照与帧选择 |
| bevfusion_det/recording.py | BEVFusion 相机槽/传感器关联及原文件描述 |
| point_cloud_io.py | 可视化用 PCD 读取；不执行模型 |
| benchmark_common.py | 检测及跟踪进程执行、统计和环境记录 |
| tracking_data.py / tracking_benchmark.py | EgoPose、保存检测的适配与跟踪应用编排 |
| tracking_visualization.py | 公共跟踪结果和历史轨迹渲染 |
| install_common.sh | x86_64 / Orin 平台安装流程 |
| perception_version.cpp | 安装后的 perception-sdk-version |
| tensorrt_model.py / trt_toolkit/ | 通用 Engine 构建、检查和验证，见 [TensorRT 工具](../docs/TENSORRT_TOOLS.md) |

辅助模块不是独立用户入口。Python CLI 可通过 --help 查看参数。完整单文件契约、模板和迁移见 [CONFIGURATION](../docs/CONFIGURATION.md)。

检测＋跟踪＋预测提供 `centerpoint_grae_cv_predictor_demo`、`bevfusion_det_grae_cv_predictor_demo`，通过公开整体接口执行。对应工具位于 `tools/centerpoint_grae_cv_predictor/`、`tools/bevfusion_det_grae_cv_predictor/`；predictor 模块控制未来采样，支持历史实线/未来虚线及 MP4 `--rate`。配置、调用与 CPU 独立预测见 [CVPredictor](../docs/CV_PREDICTOR.md)。

[GRAEKF](../docs/GRAE_KF.md) 提供独立跟踪、两种检测跟踪及其 CV 预测组合；各入口分别使用自己的 *_demo，保留已有输入、历史、MP4 和 --rate。原 GRAE 的行为不变。
