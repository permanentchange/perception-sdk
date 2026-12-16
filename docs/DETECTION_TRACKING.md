# 检测器 + GRAE

应用层通过公共 API 组合 CenterPointVoxel 或 BEVFusionDet 与 GRAE：

~~~text
传感器帧 → Detector::Infer → DetectionResult
                                 + FrameContext（EgoPose）
                                 ↓
                         ITracker::Update → TrackingResult
~~~

每个实例只创建一次，同实例串行；检测失败不调用 Update，跟踪失败不发布旧结果。检测器和 Tracker 不共享私有实现或状态。序列边界显式 Reset。

## 序列与类别契约

`centerpoint_grae_demo` 和 `bevfusion_det_grae_demo` 的参数为 detector.yaml grae.yaml sequences.yaml output.jsonl。

- CenterPoint 点云须已经位于 Ego，CLI 显式 `--assume-ego`。BEVFusionDet 使用 [部署模型与 prepared 输入](BEVFUSION_DET.md)，资产必须满足当前模型契约。
- 每帧提供真实且严格递增的 int64 纳秒时间戳，Detection 与 Context Header 一致；同序列参考系固定，序列边界 Reset。
- 默认要求有效 EgoPose；仅测试时显式 `--static-ego` 才使用静止假设，报告标明来源，不覆盖已提供的位姿。
- 创建 Tracker 前以 detector->object_classes() 提供实际输入类别表；GRAE 默认精确名称匹配，也可在自身部署配置中显式设置 class_mapping（须覆盖实际输入名称）。通过 supported_class_ids() 查询支持类别。应用负责提供真实类别语义；不自动猜测别名，不改写检测模型 manifest。多对一映射及输出 ID 语义见 [GRAE 类别适配](GRAE_3DMOT.md#输入类别适配)。
- 可选 `--score-threshold VALUE` 覆盖检测器公共最终阈值，范围 [0,1]；不改变模型过滤、NMS 或匹配规则。容量超限不截断。

示例序列清单（相对路径以清单目录解析）：

~~~yaml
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
          rotation: [1, 0, 0, 0]
      - id: lidar_b
        timestamp_ns: 1700000000623456789
        pcd: points/b.pcd
        ego_pose:
          translation: [1.1, 2, 0]
          rotation: [1, 0, 0, 0]
~~~

BEV 序列在 sequence 项中添加 `jobs: prepared/jobs.yaml`，frames 不含 pcd；ID、数量、顺序、时间必须与 prepared 帧一致。pose 为 T_reference_from_ego，m、wxyz。静止测试可省略 ego_pose；未知字段、重复字段和非法时序拒绝。

## 数据准备与运行

`tools/grae_3dmot/prepare_grae_tracking_sequence.py` 用于特定本地 nuScenes 风格元数据：沿 scene/sample 链选取场景内真实时间戳与 PCD，BEV 复用传感器准备工具。不支持直接使用官方微秒时间戳或原始 LiDAR BIN；仅在确认本地 ns 元数据时使用 `--timestamps-are-ns`。工具生成静止假设序列、smoke.json 与来源记录；移动场景需要应用提供真实位姿和清单。该工具的 BEV 分支仅支持 Xtreme1 风格 samples/camera_image_N 和 camera_config 文件，不直接读取本地 Recording 的 CAM_* 布局。对于 Recording，先用 `tools/bevfusion_det/prepare_bevfusion_det_nus.py` 生成 prepared，再由应用按上述格式生成对应序列清单及真实 EgoPose；不会自动从 ego_pose.json 生成跟踪输入。

以 CenterPoint 为例（BEV 改用 --backend bevfusion_det 和 --model-config 指向部署 model.yaml）：

~~~bash
python3 -B tools/grae_3dmot/prepare_grae_tracking_sequence.py \
  --backend centerpoint --dataset-root /path/to/dataset \
  --metadata-dir /path/to/metadata --scene scene_id --count 3 \
  --timestamps-are-ns --detector-config /path/to/deployment.yaml \
  --tracker-config /path/to/grae.yaml --output-dir /path/to/new_sequence
~~~

在 [构建指南](BUILD_AND_RUN.md) 基础上启用对应检测器、PERCEPTION_ENABLE_GRAE_3DMOT 与 PERCEPTION_BUILD_EXAMPLES。在实际构建目录运行：

~~~bash
BUILD_DIR=/path/to/build
"$BUILD_DIR/centerpoint_grae_demo" \
  /path/to/deployment.yaml /path/to/grae.yaml \
  /path/to/sequences.yaml /path/to/new_tracks.jsonl --assume-ego

"$BUILD_DIR/bevfusion_det_grae_demo" \
  /path/to/runtime.yaml /path/to/grae.yaml \
  /path/to/sequences.yaml /path/to/new_tracks.jsonl
~~~

仅无实测位姿的烟测加 --static-ego。每个序列一次 Infer/Update，不提供 warmup/repeat。输出不覆盖已有文件。可选 CTest 配置 PERCEPTION_CENTERPOINT_GRAE_SMOKE_CONFIG / PERCEPTION_BEVFUSION_DET_GRAE_SMOKE_CONFIG 指向生成的 smoke.json。未配置或无 GPU 时 SKIP；配置缺失、加载或推理失败均 FAIL。真实链路需包含非空首帧与历史帧，不以空检测冒充验证。

## 输出与验证

JSONL 首行 metadata 记录类别、配置、位姿来源与阈值；frame 记录时间、Header、EgoPose、detections 和 tracks，框为 [cx,cy,cz,length,width,height,yaw]，未知速度为 null。错误返回非零并在已创建的结果文件追加 error 记录，不写失败帧成功结果；历史成功帧可能保留。

真实移动场景、MOT 指标及联合链路验收见 [验证状态](VALIDATION.md)；静止自车假设仅供功能烟测。
