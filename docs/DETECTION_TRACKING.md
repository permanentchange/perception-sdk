# x86_64 检测器 + GRAE 公共接口链路

`centerpoint_grae_demo` 和 `bevfusion_det_grae_demo` 在 examples 层组合独立检测器与正式 `ITracker`。每个程序各自创建一次检测器和 Tracker，然后逐帧 `Infer → DetectionResult → Update → TrackingResult`。SDK 公共接口、检测器/GRAE 实现和 DEB 策略均不变，不存在新的公共 Pipeline API。

## 输入与调用约定

两个 CLI 的位置参数都是 `detector.yaml grae.yaml sequences.yaml output.jsonl`。CenterPoint 还必须显式提供 `--assume-ego`，确认 PCD 已在部署配置的 Ego 坐标系；不做隐式点云坐标转换。BEVFusionDet 使用现有 prepared BIN/JPEG、标定、`OwnedFrame::View` 和 jobs 读取器；准备方法见 [BEVFusionDet](BEVFUSION_DET.md)。

- 默认要求每帧提供有效位姿；仅显式 `--static-ego` 才构造静止测试参考系的单位变换。该选项不能覆盖已经提供的位姿，控制台和 JSONL 都标记 `explicit_static_ego_assumption`，不得视为实测车辆位姿。
- 时间来自清单的 int64 `timestamp_ns`，每个序列严格递增，不按文件排序生成时间。`sequence_id` 可显式提供，否则使用序列内逻辑下标；逻辑下标只用于序号。Detection、Context 和结果 Header 完全一致。
- 同一序列固定 `reference_frame_id`；序列边界调用 `Reset`，允许新序列重启时钟。Engine 保留，ID 开始新生命周期。无 warmup/repeat 模式，每帧只调用一次 Infer、一次 Update。
- 输入字节拥有者一直保留到同步 Infer 返回。Detector 失败不会消费旧 DetectionResult 或调用 Update；任何失败立即停止，退出 1，不继续使用可能失效的 GPU 实例。
- 不截断检测或轨迹来满足容量，也不增加 NMS、置信度后处理或类别匹配规则。可选 `--score-threshold VALUE` 只设置检测器已有公共配置，要求有限且在 [0,1]；覆盖值写入 metadata。本次未覆盖阈值，CenterPoint 资产最终阈值为 0.3，BEVFusionDet 配置为 0.3。

清单由应用提供，不属于 SDK 公共数据结构。相对路径从清单目录解析。CenterPoint 示例：

```yaml
sequences:
  - id: drive_a
    reference_frame_id: odom
    frames:
      - id: lidar_a
        timestamp_ns: 1700000000123456789
        sequence_id: 0
        pcd: points/a.pcd
        ego_pose:
          translation: [1, 2, 0]
          rotation: [1, 0, 0, 0]  # wxyz，单位四元数，当前帧时刻的位姿
      - id: lidar_b
        timestamp_ns: 1700000000623456789
        pcd: points/b.pcd
        ego_pose:
          translation: [1.1, 2, 0]
          rotation: [1, 0, 0, 0]
```

BEVFusionDet 序列增加 `jobs: prepared/jobs.yaml`，frames 中不提供 `pcd`。frames 的 ID、数量和顺序必须与既有 jobs 一致，时间戳必须与 prepared 帧内时间一致；不修改传感器采集时间。两种清单的 pose 均指 `T_reference_from_ego`，平移单位 m。静止模式清单省略 `ego_pose`，但仍须提供序列 ID、参考系及真实时间戳。清单不可包含未知/重复字段；不自动重新排序或跳过无效帧。

## 类别配置

Tracker 配置的 `object_classes` 在创建前用 **detector->object_classes()** 替换，支持 ID 仅从正式 `supported_class_ids()` 查询，按模型名称交给现有 GRAE 映射；应用不维护第二套模型类别映射。metadata 和 stderr 输出完整检测器表、实际支持的业务 ID，以及不支持类别。

当前 CenterPoint 清单的业务表为 `bi, ped, tri, car, sight`，只有业务 ID=3 的 car 被支持。示例不会自行把 ped、bi 解释为 pedestrian、bicycle。

当前 BEVFusionDet 原始清单使用同源训练标签 `human.pedestrian`、`vehicle.general` 等，精确名称均不被 GRAE 支持。下面的**本地部署清单**明确把这两项业务名称声明为 pedestrian、car，沿用 CenterPoint 已有的通用车辆→car 业务表达；保留 ID、类别顺序和全部模型文件。通用车辆声明不是细分车型精度保证，不从中推断 truck/bus。其余含混类别不改名、不匹配。该适配属于资产配置，不进入示例/GRAE 的映射逻辑；如部署业务语义不接受，应保留原名并明确报告过滤。

## SmartCudaa 资产与测试序列准备

从仓库根目录执行，沿用此前已准备好的模型和 GRAE Engine 软链接。以下输出均在忽略目录，不提交模型、原始数据或输出。准备工具拒绝覆盖已有目录；重复运行需选择新的目录，或直接复用已生成文件。

```bash
export TRT_ROOT="$HOME/TensorRT-10.3.0.26/targets/x86_64-linux-gnu"
export LD_LIBRARY_PATH="$TRT_ROOT/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 仅生成一份本地 BEVFusionDet 部署资产清单，不复制/构建 Engine。
python3 - <<'PY'
from pathlib import Path
import yaml
out = Path('test_outputs/grae-stage6')
out.mkdir(exist_ok=False)
source = Path('test_outputs/bevfusion_det/model.yaml').resolve()
model = yaml.safe_load(source.read_text())
for graph in model['graphs'].values():
    graph['file'] = str((source.parent / graph['file']).resolve())
names = {'human.pedestrian': 'pedestrian', 'vehicle.general': 'car'}
for item in model['classes']:
    item['name'] = names.get(item['name'], item['name'])
(out / 'bevfusion-model.yaml').write_text(yaml.safe_dump(model, sort_keys=False))
PY

# CenterPoint：同一元数据场景中相邻的三个稀疏采样帧；首两帧有 car。
python3 tools/prepare_grae_tracking_sequence.py \
  --backend centerpoint \
  --dataset-root "$HOME/workspace/openmmlab/nuscenes-3DNj-20261116002804" \
  --metadata-dir "$HOME/workspace/openmmlab/nuscenes-3DNj-20261116002804/v1.0-mini" \
  --scene scene_0 --start 7 --count 3 --timestamps-are-ns \
  --detector-config test_outputs/centerpoint_voxel/prepared/deployment.yaml \
  --tracker-config models/grae_3dmot/deployment.example.yaml \
  --output-dir test_outputs/grae-stage6/centerpoint

# BEVFusionDet：同一源数据场景的三个相邻采样帧，复用原准备工具。
python3 tools/prepare_grae_tracking_sequence.py \
  --backend bevfusion_det \
  --dataset-root /training/zhouxiufeng/data/zhonghengzhilian/20260419_pici1 \
  --metadata-dir /training/zhouxiufeng/data/zhonghengzhilian/20260419_pici1/v1.0-trainval \
  --scene reclustered_scene_0107 --count 3 --timestamps-are-ns \
  --model-config test_outputs/grae-stage6/bevfusion-model.yaml \
  --tracker-config models/grae_3dmot/deployment.example.yaml \
  --output-dir test_outputs/grae-stage6/bevfusion-scene0107
```

工具沿 `scene.json → sample.json` 的 prev/next 链选择帧，检查场景、时间、链长和 LiDAR sample_data 对应关系。时间戳来自原始 ns 元数据；`--timestamps-are-ns` 是对本地导出单位的显式确认，不能对官方 nuScenes 的微秒数据直接使用。元数据引用转换 BIN 时仅选取同一时间戳的原始 PCD 文件，不构造点云。BEVFusionDet 转换仍由 `prepare_bevfusion_det_xtreme1.py` 读取 PCD、标定和图像。该工具新增兼容真实训练数据的裸数组相机配置，原 Xtreme1 `{"items": [...]}` 格式保留，已有两帧测试同时覆盖两种格式。

准备工具不会把数据中全为单位变换、无实测来源的 EgoPose 导出为实测位姿。生成 `sequences.yaml`、`smoke.json`、`provenance.json`，明确要求 `--static-ego`。需要真实 EgoPose 时由应用提供前述清单。既有两帧 Xtreme1 烟测数据相隔约 35 分钟且缺少场景归属证明，本次不将其拼成连续跟踪序列。

## 联合构建和真实执行

```bash
cmake -S . -B build/grae-all -DCMAKE_BUILD_TYPE=Release \
  -DPERCEPTION_BUILD_MOCK=OFF -DPERCEPTION_BUILD_EXAMPLES=ON \
  -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=ON \
  -DPERCEPTION_ENABLE_BEVFUSION_DET=ON -DPERCEPTION_ENABLE_GRAE_3DMOT=ON \
  -DPERCEPTION_STRICT_WARNINGS=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCUDAToolkit_ROOT=/usr/local/cuda -DTENSORRT_ROOT="$TRT_ROOT" \
  -DPERCEPTION_GRAE_DEPLOYMENT_CONFIG="$PWD/models/grae_3dmot/deployment.example.yaml" \
  -DPERCEPTION_GRAE_MODEL_CONFIG="$PWD/models/grae_3dmot/model.example.yaml" \
  -DPERCEPTION_GRAE_REFERENCE_DIR="$HOME/workspace/openmmlab/grae-deploy/artifacts/reference" \
  -DPERCEPTION_CENTERPOINT_GRAE_SMOKE_CONFIG="$PWD/test_outputs/grae-stage6/centerpoint/smoke.json" \
  -DPERCEPTION_BEVFUSION_DET_GRAE_SMOKE_CONFIG="$PWD/test_outputs/grae-stage6/bevfusion-scene0107/smoke.json"
cmake --build build/grae-all -j8
ctest --test-dir build/grae-all --output-on-failure
python3 -m unittest discover -s tests -p 'test_*.py'

build/grae-all/centerpoint_grae_demo \
  test_outputs/centerpoint_voxel/prepared/deployment.yaml \
  models/grae_3dmot/deployment.example.yaml \
  test_outputs/grae-stage6/centerpoint/sequences.yaml \
  test_outputs/grae-stage6/centerpoint/tracks.jsonl --assume-ego --static-ego

build/grae-all/bevfusion_det_grae_demo \
  test_outputs/grae-stage6/bevfusion-scene0107/prepared/runtime.yaml \
  models/grae_3dmot/deployment.example.yaml \
  test_outputs/grae-stage6/bevfusion-scene0107/sequences.yaml \
  test_outputs/grae-stage6/bevfusion-scene0107/tracks.jsonl --static-ego
```

输出文件拒绝覆盖，重跑时指定新的文件名。组合示例只在 `PERCEPTION_BUILD_EXAMPLES` 和对应检测器/GRAE 同时启用时构建；GRAE-only、单独检测器、CPU、Mock 不引入组合目标。只链接现有共享 SDK 与示例静态 helper，没有新的 SDK 共享库或安装组件。

可选的 CTest smoke job 是生成的 JSON 配置，列出 detector_config、tracker_config、sequence、options 和 require_nonempty。未配置 job 时明确 SKIP/77；显式配置文件缺失、C++ 加载/推理失败、非有限输出返回 FAIL/1。无 GPU/驱动时 SKIP。默认要求至少两个非空轨迹帧，并存在“前帧有轨迹、本帧有支持类别检测”的历史路径；空检测成功不能冒充非空链路验收。验证通过标准库检查 JSONL，推理仍只在 C++ 公共 API 中执行。每次 CTest 在构建目录生成新的 `tracking-smoke-*/tracks.jsonl`，不会覆盖手动输出。

## JSONL 输出

首条 metadata 包含检测器配置、Tracker 配置、pose_source、PCD Ego 假设、公开分数阈值覆盖值、完整类别表、supported_class_ids、unsupported_classes。每个 frame 包含 sequence、id、timestamp_ns、sequence_id、Ego frame_id、EgoPose、detection_count、track_count、detections、tracks。Box 数组保持 SDK `[cx,cy,cz,length,width,height,yaw]`，单位 m/rad；velocity 为 Ego XY m/s，未知时为 null。预测轨迹直接保留 SDK 的分数，不再次衰减或过滤。

写入前检查 Header、目标数值、正尺寸和唯一非零 ID。输入/推理失败后，若已创建输出则追加 error 记录，包含阶段及错误信息；不写失败帧的成功记录。预检失败只返回 stderr/非零退出码，不创建结果文件。JSONL 可能保留失败前已成功的帧，调用方应检查退出码/error 记录。

## 数据来源与验证边界

已有烟测配置使用 CenterPoint `centerpoint.scn.onnx + prepared/head.engine`、BEVFusionDet `bf1111/epoch50/trt10.3-sm89-fp32` 四图资产和 GRAE SM89 FP16 Engine，未重新构建或导出模型。

CenterPoint 的 scene_0 三帧时间为 1788072950587040080、1788072961686970509、1788072972586838698 ns，是稀疏采样，首两帧间隔约 11.1 s。BEV 的 reclustered_scene_0107 三帧时间为 1776582548193447924、1776582549693447508、1776582550193446516 ns，间隔约 1.5 s、0.5 s。以上来自元数据，不按文件顺序生成时间。

当前测试结果、逐帧计数、源码版本和未验收范围统一见 [VALIDATION](VALIDATION.md)。历史阶段 6 记录可在 Git 提交 `0351c76` 中查阅，包括多序列 Reset、非法时序/缺少位姿、Infer 失败及 SKIP/FAIL 规则的当时验证；不将历史记录当作本次复测。

所有上述数据烟测均显式假设自车静止；不得据此宣称真实移动场景、MOT 指标、模型数值精度、性能或长时稳定性通过。类别名称声明也不表示训练类别语义或细分车型精度已验收。
