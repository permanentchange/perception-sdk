# 算法单文件配置

每个已实现的独立算法或固定组合只加载一份 `config.yaml`。配置顶层为 `schema_version: 2` 与明确的 `kind`；模型、运行和调参字段按模块保存，不引用其他配置文件。Engine、ONNX、训练导出描述、输入清单和构建报告是独立资产或应用数据。

## 文件结构

| kind | 模块 |
|---|---|
| centerpoint_voxel | model、runtime、postprocess |
| bevfusion_det | model、runtime |
| grae_3dmot / grae_kf | model、runtime、object_classes、可选 class_mapping、history、association、lifecycle；KF 另有 kalman |
| cv_predictor | prediction |
| centerpoint_grae / bevfusion_det_grae 及各自 _kf 变体 | detector、tracker |
| 上述四种组合的 _cv_predictor 变体 | detector、tracker、predictor |

每个组合子模块都是同一算法的完整 schema-2 配置，包含自己的 schema_version/kind。例如 centerpoint_grae_kf_cv_predictor 的 detector.kind 为 centerpoint_voxel、tracker.kind 为 grae_kf、predictor.kind 为 cv_predictor。模板位于 `models/<kind>/config.example.yaml`；CenterPoint 组合目录前缀为 centerpoint。BEVFusion 模板中的空 model 由部署工具填写，空相机标定必须由使用方补齐，不能直接推理。

独立 Tracker 必填实际输入类别表 object_classes；组合中可省略，由检测器绑定实际类别。class_mapping 仍由使用方明确确认。detector/tracker 的 runtime.device_id、runtime.ego_frame_id 必须相同，不做隐式继承。历史默认 6 秒；CV 的 prediction.horizon_sec 默认 6、prediction.rate_hz 默认 10。

CenterPoint 的设备/坐标与容量、Top-K 参数都在 runtime；最终阈值只有 postprocess.final_threshold。BEVFusion 的 model 内保留 deployment_format_version: 2、graphs、model_spec、query_inputs、classes 和 cameras.slots；runtime 包含设备、坐标、最终阈值、逐相机标定及预处理。GRAE 的设备和坐标放在 runtime，关联、生命周期与 KF 参数仍各归其算法模块。

相对资产路径以完整配置文件的目录解析，嵌套模块不会改变基准目录。直接构造 C++ 配置时，相对资产路径以进程工作目录解析。修改参数后重建实例；模型训练几何和端口不能按普通调参字段随意修改。

可选 tools.recording.slot_map 和 tools.recording.sensor_map 为内嵌映射，分别描述模型相机槽→Recording 目录、目录→sensor token。组合放在顶层 tools 中。SDK 不消费工具模块；Python 负责数据集索引，SDK 不依赖 Python。

## SDK 和工具

独立 Load*Config 读取完整文件；八种组合均有对应 Load*Config。组合加载器通过公共的子模块加载重载读取同一文件，不拆出临时配置。检测器配置以强类型 model 拥有模型契约；不再使用 model_config_path。

```cpp
perception::CenterPointGRAETrackerCVPredictorConfig config;
auto status = perception::LoadCenterPointGRAETrackerCVPredictorConfig("config.yaml", config);
std::unique_ptr<perception::ICenterPointGRAETrackerCVPredictor> algorithm;
if (status.ok()) status = perception::CreateCenterPointGRAETrackerCVPredictor(config, algorithm);
```

公共子模块重载形式为 `LoadXConfig(path, config, section)`，section 为顶层模块名；普通使用优先选择对应完整算法的两参数加载器。加载失败保留原配置，创建失败保留原实例。此次公共配置布局改变，消费者必须使用匹配头文件和共享库重新编译；预留 Detection+Occupancy 接口不在此次配置改造范围。

```bash
python3 tools/centerpoint_voxel/deploy.py -i /path/to/v8_export \
  -c models/centerpoint_voxel/config.example.yaml -o /path/to/new_package --assume-ego
python3 tools/bevfusion_det/deploy.py -i /path/to/export \
  -c /path/to/confirmed_template.yaml -o /path/to/new_package --precision fp16
python3 tools/grae_3dmot/deploy.py -i /path/to/onnx \
  -c /path/to/grae_template.yaml -o /path/to/new_package --precision fp16

python3 tools/centerpoint_grae_kf_cv_predictor/benchmark.py \
  -c /path/to/combined/config.yaml --nus-root /path/to/recording --profile
python3 tools/centerpoint_grae_kf_cv_predictor/visualize.py -i /path/to/run --mp4 --rate 1
```

部署工具从源资产生成模型契约，写入一份完整 config.yaml。GRAE N/M 构建 Profile 来自 model.profiles；构建精度和工作区仍由命令行控制。BEVFusion 必须在构建前提供明确的相机标定与预处理，不能从文件名猜测。配置模板与源模型的尺寸、端口和类别必须匹配。

正常 benchmark 只有 --config/-c 一个配置文件参数；不再接受 --model/--tracker/--predictor 或映射文件参数。保留 --score-threshold 临时覆盖并保存最终有效值。每次运行只保存 config.yaml 一份算法配置，资产路径转为绝对路径，benchmark 关闭诊断输出。inputs.yaml/jobs.yaml/sequences.yaml 是应用输入清单，继续保留。

## 一次性迁移

运行入口只接受 schema 2，不自动读取旧模型配置。显式迁移工具只写新文件，不覆盖旧配置、不复制模型、不重建 Engine。

```bash
python3 tools/migrate_config.py --kind centerpoint_voxel \
  -c /path/to/old/deployment.yaml -o /path/to/new/config.yaml
python3 tools/migrate_config.py --kind bevfusion_det \
  -c /path/to/old/runtime.yaml -o /path/to/new/config.yaml
python3 tools/migrate_config.py --kind centerpoint_grae_kf_cv_predictor \
  -c /path/to/detector.yaml --tracker /path/to/grae_kf.yaml \
  --predictor /path/to/cv.yaml -o /path/to/new/combined.yaml
```

迁移工具可读取当前旧配置及其模型引用，也可组装已完成迁移的独立配置。只有迁移入口保留 --tracker/--predictor/--slot-map/--sensor-map 文件参数。CV 组合省略迁移用 --predictor 时写入明确的 6 秒/10 Hz 配置。迁移按原文件目录解析资产路径并写为绝对路径；缺失模型契约或不能确定的标定报错。历史结果目录无需迁移，可视化保留旧读取路径。
