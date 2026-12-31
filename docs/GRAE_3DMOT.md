# GRAE-3DMOT Tracker

启用 `PERCEPTION_ENABLE_GRAE_3DMOT=ON` 后使用 `LoadGRAETrackerConfig → CreateGRAETracker → ITracker::Update → TrackingResult`；`Reset` 开始新生命周期。Tracker 可独立使用，也可通过 SDK 的 ICenterPointGRAETracker、IBEVFusionDetGRAETracker 固定组合执行，见 [组合接口](DETECTION_TRACKING.md#公共-c-组合接口)。算法参考[上游固定提交 63def8b](https://github.com/altkddhfcjs/GRAE-3DMOT/tree/63def8bde5e199a4e77fdf4fab76a4b3511fe132) 的模型与 predictor，使用 C++ 在线关联、预测及状态管理。

需要融合历史预测和当前框位置时，显式选择独立 [GRAEKFTracker](GRAE_KF.md)；原 GRAE 保留直接采用匹配检测位置的行为。两种算法可共用 Engine，但各自维护轨迹和配置。

## 模型与部署配置

| Engine | 输入（全 FP32） | 输出（全 FP32） |
|---|---|---|
| Spatial | coordinate_info [N,18]；spatial_info [N,N,19]；spatial_dist [N,N] | instance_feature [N,128] |
| Temporal | instance_feature [N,128]；temporal_info [N,M,12]；temporal_dist [M,N]；tracked_feature [M,128] | motion_feature [N,128]；affinity_logits [N,M] |

Runtime 核对实际 TensorRT Engine 的唯一 optimization profile、名称/方向、dtype、device/linear 格式及动态输出形状；输出原始 Logits，Sigmoid 在 Association。N 为有效检测数，M 为关联前历史数。N=0 不执行网络；N>0/M=0 仅执行 Spatial，motion 等于 instance，affinity 为 [N,0]。零轴不提交 Engine。

配置只使用一份 [部署 YAML](../models/grae_3dmot/config.example.yaml)：顶层 `schema_version: 2`、`kind: grae_3dmot`；`model` 内声明 Spatial/Temporal Engine、N/M Profile、feature_dimension=128 和固定类别顺序 `car, pedestrian, bicycle, bus, motorcycle, trailer, truck`；runtime 声明 device_id/ego_frame_id，同文件另含 object_classes、可选 class_mapping 及算法参数。旧 model_config 引用格式不支持。

默认样例的输入类别表及映射对应 CenterPoint 五类业务输出；BEVFusion 九类输出使用 [对应样例](../models/grae_3dmot/config.bevfusion_det.example.yaml)。两份配置使用相同网络类别契约，输入业务类别表不同。更换检测器时需同时核对 object_classes 与 class_mapping。

Engine 路径相对当前 YAML 解析；CenterPoint 和 BEVFusion 的跟踪配置可以引用同一组 Engine。N/M 支持 min=1、1≤opt≤max、N≤128、M≤256，声明必须匹配实际 Engine；超限拒绝，不截断检测或删除额外历史。模型类别、维度及特征构造是固定契约，不能通过修改配置适配其他网络。

C++ 使用 `GRAETrackerConfig::model`（GRAEModelConfig），成员为 spatial_engine_path、temporal_engine_path、n/m（GRAEOptimizationProfile 的 min/opt/max）、feature_dimension 和 classes；直接构造的相对路径按进程工作目录解析。配置创建后不可热更新，修改需要重建实例。

### 从 ONNX 构建 TensorRT Engine

使用 [tools/grae_3dmot/deploy.py](../tools/grae_3dmot/deploy.py)，在目标 GPU 上将已有的两个 ONNX 构建为 Engine，原 GRAE 和 GRAEKF 均可使用。训练、checkpoint 加载、PTH→ONNX 导出由模型侧负责；此工具只接收符合本页固定 IO 契约的 ONNX。部署时读取完整配置模板，构建后写出完整 config.yaml。

依赖 Python 3、ONNX 和与 SDK 运行环境匹配的 TensorRT 10.3+（主版本 10）trtexec。不需要 PyTorch、上游训练源码、ONNX Runtime 或 TensorRT Python。ONNX 如引用外部权重文件，须保留其相对路径和文件内容。

```bash
python3 tools/grae_3dmot/deploy.py \
  --input /path/to/onnx --config /path/to/grae_template.yaml \
  --output test_outputs/grae_3dmot/engines_fp16 \
  --trtexec /path/to/TensorRT/bin/trtexec \
  --precision fp16
```

| 参数 | 含义与默认值 |
|---|---|
| `--input` | 必填，目录内直接包含 grae_spatial.onnx、grae_temporal.onnx |
| `--output` | 必填，新的输出目录；拒绝已有路径，不覆盖已有模型或 Engine |
| `--config` | 必填，完整 schema-2 GRAE/GRAEKF 模板；N/M 读取 model.profiles |
| `--trtexec` | 默认在 PATH 查找 trtexec；可指定目标 TensorRT 安装中的可执行文件 |
| `--precision` | fp32 或 fp16，默认 fp32；FP16 只允许内部混合精度，IO 始终 FP32、LINEAR；关闭 TF32 |
| `--workspace-mib` | 构建 workspace 上限，默认 2048 MiB，必须大于零 |
| `--optimization-level` | TensorRT 构建优化级别，默认 3，范围 0～5 |
| `--device` | 进程可见 GPU 索引，默认取 runtime.device_id，必须非负 |

脚本在构建前检查两个 ONNX 的合法性、IO 名称、FP32 类型、秩、动态轴和固定输入维度；输出维度中尚未确定的常量宽度由 TensorRT 与 SDK 加载时解析检查。N/M 的 MIN 必须为 1，MIN≤OPT≤MAX，N≤128、M≤256；为每个 Engine 生成唯一 Profile，并按本页 IO 表展开维度，Temporal 的 temporal_dist 始终为 `[M,N]`。N/M=0 由 SDK 绕过网络处理，不提交 Engine。

| 相对输出路径 | 内容与使用方 |
|---|---|
| `grae_spatial.engine` | 目标 GPU / TensorRT 环境中的 Spatial Engine |
| `grae_temporal.engine` | 同一环境中的 Temporal Engine |
| `spatial.build.log` | Spatial 的完整 trtexec 命令及标准输出、错误输出 |
| `temporal.build.log` | Temporal 的完整 trtexec 命令及标准输出、错误输出 |
| `config.yaml` | 完整算法配置，Engine 路径改为本部署目录内的相对路径 |
| `build.json` | 两个 Engine 均成功生成后写入的构建记录：来源 ONNX 文件与 Engine SHA256、命令、精度、Profile、设备索引、IO 契约及构建状态 |

构建过程使用 `--skipInference`，不生成参考张量或执行业务推理。失败返回非零退出码，保留日志及已产生的文件，不写成功 build.json；重试选择新目录。build.json 的 status=BUILT 仅表示两个构建命令成功且 Engine 文件非空；numerical_validation=NOT RUN，不代替数值一致性、SDK 加载或精度验收。TensorRT 版本及目标设备详细信息见各构建日志。

使用生成的 Engine 时，在已有单文件部署 YAML 中更新 `model.spatial_engine`、`model.temporal_engine`，并将 `model.profiles.N/M` 与实际构建值保持一致；默认值与本仓库部署模板一致。路径相对 YAML 文件解析，也可填绝对路径。保留模型类别顺序、检测器业务类别映射、历史、关联、生命周期和 KF 参数，工具不自动生成或覆盖业务 YAML。需要独立检查 Engine 或对照已有参考张量做数值验证时，使用 [通用 TensorRT 工具](TENSORRT_TOOLS.md)。

### 算法参数

三个可选分组对应 C++ 的 GRAEHistoryConfig、GRAEAssociationConfig、GRAELifecycleConfig；省略字段采用下表默认值。独立 Tracker 与各固定组合采用相同参数。

| YAML 参数 | 默认值 | 含义与调整方向 |
|---|---:|---|
| history.duration_sec | 6 | 输出完整历史快照的秒数；0 关闭，不改变关联或轨迹保留 |
| association.high_score_threshold | 0.24 | score 严格大于此值的检测优先关联 |
| association.high_score_cost_limit | 0.9 | 高分关联最大代价，越大越宽松 |
| association.low_score_cost_limit | 0.8 | 低分关联最大代价，越大越宽松 |
| association.neural_affinity_weight | 0.5 | 网络关联权重，距离项权重为其补数 |
| association.distance_scale_m | 1.0 | 米；越大距离项衰减越慢 |
| lifecycle.new_track_score_threshold | 0.12 | 未匹配检测 score 严格大于此值才新建 |
| lifecycle.max_missed_frames | 11 | 最多保留的连续漏检帧数，默认第 12 次漏检删除 |
| lifecycle.prediction_output_frames | 1 | 允许输出预测的连续漏检帧数，只在有效检测非空时输出 |
| lifecycle.predicted_score_scale | 0.1 | 预测输出分数乘数，不修改内部原始分数 |

浮点参数须有限；分数、代价、权重和分数乘数在 [0,1]，历史时长≥0 且可表示为 int64 纳秒，距离尺度>0；帧数为整数，满足 `0 ≤ prediction_output_frames ≤ max_missed_frames ≤ INT32_MAX−1`。非法、未知或重复键报 InvalidConfig，失败保留旧配置/实例。Mock 对非默认算法参数返回 NotSupported。

速度先变换到固定参考系，优先采用检测器提供的物理速度；缺失时使用两次真实匹配观测的中心差 / 实际观测间隔。没有输入速度的新轨迹保持未知；漏检保留已有速度。SDK 不增加速度指数平滑、静止阈值或强制归零；检测抖动、位姿误差和关联错误需要分别排查。

公共 history 保存成功帧的完整输出及当时位姿，窗口默认 6 秒，和模型 M、轨迹生命周期无关。Reset 清空，失败不推进。多步未来由独立 [CVPredictor](CV_PREDICTOR.md) 提供，可通过检测跟踪预测组合一起使用。

### 输入类别适配

`object_classes` 应与检测器实际类别表相同，ID 为唯一有符号 int32，名称唯一。不声明的业务 ID 为输入错误。默认按名称精确匹配固定七类，已声明但不匹配的类别过滤。

可使用 `class_mapping` 显式映射业务名称 → 模型类别或 null（排除）。每个业务名称恰好一次、无额外键、至少一个支持类；值只能为固定模型类别或 null。多个业务类可共享一个模型类别，关联按模型类别进行，输出 ID 为实际输入业务 ID，匹配后随最新观测更新。轨迹预测保留最近观测 ID，不返回模型索引。

示例中的业务类仅用于展示语法，实际映射由用户确认：

~~~yaml
# 类别绑定片段；完整文件还需上方模板中的 schema_version/kind/model。
runtime:
  device_id: 0
  ego_frame_id: ego
object_classes:
  - {id: -7, name: walking_person}
  - {id: 21, name: passenger_car}
  - {id: 99, name: excluded_object}
class_mapping:
  walking_person: pedestrian
  passenger_car: car
  excluded_object: null
~~~

C++ 对应 `GRAETrackerConfig::class_mapping` 为 optional<GRAEClassMapping>，nullopt 表示默认名称匹配。只读映射在创建时建立，修改需重建实例；Mock 不支持显式映射。完整配置/ABI 规则见 [API](API_SPEC.md)。

## 执行流与几何

~~~text
DetectionResult + FrameContext
  → Geometry（验证、类别适配、参考系变换）
  → TrackManager::Prepare（首帧过滤、历史预测）
  → Features → Spatial/Temporal Runtime
  → Association / Assignment
  → TrackManager::Apply（候选状态）
  → 当前 Ego 公共输出 → 事务提交
~~~

模型编码/Runtime 位于 `src/models/grae/`；原跟踪决策与状态位于 `src/algorithms/grae_3dmot/`。Geometry/Features/Association/TrackManager 可单独进行 CPU 模块验证，不构成 CPU 推理后端。保留检测来源索引；先验证全部检测，包括随后被过滤的目标。模型固定 N 容量在类别过滤后、首帧低分过滤前检查，实际 Profile 限制在特征构建前检查；新 M 容量在候选状态提交前检查。

每帧需有效 EgoPose，Detection 与 Context Header 一致；时间严格递增，参考系取 EgoPose.reference_frame_id，同序列固定，空帧也不补虚假位姿。中心由 R*p+t 转至固定参考系；公共 yaw 构造 wxyz 四元数后左乘完整自车姿态，内部尺寸为 [width,length,height]，无半高偏移。保留完整姿态与四元数符号；输出转换回 Ego 时，仅接受局部 Z 与 Ego +Z 平行的 upright 姿态（容差 1e-6），无法表达则 UnsupportedFormat。

速度按源平面假设把 SDK XY 物理速度扩展为 (vx,vy,0) 再旋转；未知保持缺失，零垂向不是实测速度。坐标与内存约定见 [DATA_SPEC](DATA_SPEC.md)。

### 输入特征

- coordinate_info：`[center(3), quaternion(4), WLH(3), score, one_hot(7)]`。
- spatial_info[i,j]：`[center_i-center_j, quaternion_i-quaternion_j, WLH_i-WLH_j, score_j, one_hot_i-one_hot_j, distance]`；四元数分量直接相减，spatial_dist 为 sqrt(hypot(dx,dy,dz))，即平方和的四次方根。
- temporal_info[i,j]：检测−历史的 `[center(3), quaternion(4), WLH(3), score, age_seconds]` 差；当前检测 age=0，历史按实际观测时刻。纳秒先整数相减再换算秒；temporal_dist[j,i]=sqrt(hypot(dx,dy))，M×N。
- tracked_feature 按历史顺序复制。几何使用双精度，生成连续 FP32 Tensor；非有限值或溢出拒绝。

## 关联与状态

原始 affinity logit 经稳定 Sigmoid，融合关联值为：

`confidence = w * sigmoid(logit) + (1−w) * exp(-hypot(dx, dy) / scale)`，cost=1−confidence。w 为 neural_affinity_weight，scale 为 distance_scale_m。此处距离为普通 XY 欧氏距离，不是特征中的四次方根距离。

| 规则 | 默认行为（阈值可按上表调整） |
|---|---|
| 关联 | 模型类别不同禁止匹配；score>0.24 高分先配全部历史，cost limit 0.9；其余低分与剩余历史匹配，limit 0.8 |
| 分配 | 原生 C++ 匈牙利算法，虚拟未匹配端点各 cost_limit/2，最小化匹配代价与未匹配代价之和；超过 limit 的边提前排除。同代价选择确定但不保证等于 LAPJV |
| 新建 | 无历史时 score>0.12 才参与；存在历史时未匹配检测 score>0.12 才新建。ID 从 1 单调分配，不复用，溢出拒绝 |
| 命中 | age 重置为 1，保存当前观测；融合 Feature 为 old*(1−confidence)+current_motion*confidence |
| 漏检 | 每次未匹配推进预测并增加 age；最多保留 11 次连续漏检，第 12 次删除。删除前仍可被匹配挽回 |
| 输出预测 | 有效检测非空时，连续漏检第 1 帧输出 score*0.1，内部原始分数/Feature 不变；空检测或全不支持类时推进历史但输出空 |
| 速度 | 原始物理速度或真实观测差分；未知速度历史冻结位置，不伪造零速度 |
| 预测 | 从上次预测时刻积累真实 dt，仅 XY；无固定时间步长、角速度、垂向预测或 Kalman |
| Feature | 无历史新建使用 instance_feature，有历史新建使用 motion_feature；未匹配保留原 Feature |

内部保存本帧检测顺序，随后未匹配历史；下一帧快照与 Tensor 列同步。不存在第三方求解库或 Python Runtime 依赖。

## 事务与 Reset

Prepare 不改变历史，Apply 生成候选状态；完成容量检查及当前 Ego 公共结果转换后才提交时刻、历史、ID 和输出。非法输入、容量或可恢复主机错误不提前消耗时刻/ID。执行异常须排空已提交 GPU 工作；GPU 执行/分配或排空失败时实例失效，要求重建，不调用全局 cudaDeviceReset。Reset 对健康 Runtime 清空轨迹、ID、Feature、时间和参考系，不重载 Engine。公共错误契约见 [API](API_SPEC.md)。

## 资产、构建与运行

将匹配 GPU/TensorRT 的两个 Engine 放于应用模型目录，按上方模板提供单文件 config.yaml，不将模型资产提交 Git。GRAE-only 需要 CUDA Runtime 开发包、TensorRT 10.3+（major 10）和 yaml-cpp，不需要 NVCC/libspconv/Protobuf/Eigen 或 nvinfer_plugin。构建通用说明见 [BUILD_AND_RUN](BUILD_AND_RUN.md)。

开发构建示例（按实际路径设置；可选最后两个 CMake 变量为部署配置与参考数据路径，缺少时相应测试 SKIP）：

~~~bash
GRAE_DEPLOY=/absolute/path/to/config.yaml
GRAE_REF=/absolute/path/to/reference
TRT_ROOT=/absolute/path/to/TensorRT/targets/x86_64-linux-gnu

cmake -S . -B build/grae -DCMAKE_BUILD_TYPE=Release \
  -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF \
  -DPERCEPTION_ENABLE_BEVFUSION_DET=OFF -DPERCEPTION_ENABLE_GRAE_3DMOT=ON -DPERCEPTION_ENABLE_GRAE_KF=OFF -DPERCEPTION_ENABLE_CV_PREDICTOR=OFF \
  -DBUILD_TESTING=ON -DPERCEPTION_BUILD_EXAMPLES=ON \
  -DTENSORRT_ROOT="$TRT_ROOT" \
  -DPERCEPTION_GRAE_DEPLOYMENT_CONFIG="$GRAE_DEPLOY" \
  -DPERCEPTION_GRAE_REFERENCE_DIR="$GRAE_REF"
cmake --build build/grae -j8
build/grae/grae_3dmot_demo --batch "$GRAE_DEPLOY" /path/to/replay.jsonl /path/to/new_results.jsonl
~~~

实际配置目标平台的 CUDA/TensorRT 路径；Orin 可用显式 CMake include/library 路径或平台脚本。

开发诊断（reference 含 n1_m1 / n64_m48）：

~~~bash
build/grae/grae_3dmot_module_probe --deployment "$GRAE_DEPLOY" --mode suite --input "$GRAE_REF"
build/grae/grae_3dmot_module_probe --deployment "$GRAE_DEPLOY" --mode geometry
build/grae/grae_3dmot_module_probe --deployment "$GRAE_DEPLOY" --mode tracking
~~~

Probe 还支持 load/spatial/temporal/cascade，读取连续 FP32 bin，校验形状；Engine 和 device_id 均来自 --deployment 指定的单文件配置。构造帧诊断使用自己的固定类别和默认算法参数，以便比较行为；不代表传入业务配置的精度验收。Suite 验证形状切换、reference、错误后重试和重复创建；tracking 验证真实 Runtime 的连续构造帧、Feature、ID、漏检和 Reset。退出码 0=PASS、1=FAIL、77=SKIP；配置存在但资产或执行失败不视为 SKIP。

独立 C++ 接入见 [GRAE 示例](../examples/grae_3dmot/README.md)，实际 detector + Tracker 序列见 [DETECTION_TRACKING](DETECTION_TRACKING.md)，性能测量见 [BENCHMARK](BENCHMARK.md)。实机验收范围统一见 [VALIDATION](VALIDATION.md)；构造目标和静止自车功能验证不等于 MOT 精度。
