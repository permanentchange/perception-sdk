# GRAE-3DMOT Tracker

启用 `PERCEPTION_ENABLE_GRAE_3DMOT=ON` 后使用 `LoadGRAETrackerConfig → CreateGRAETracker → ITracker::Update → TrackingResult`；`Reset` 开始新生命周期。Tracker 与检测器独立，应用通过公共 DetectionResult 和 FrameContext 组合。算法参考[上游固定提交 63def8b](https://github.com/altkddhfcjs/GRAE-3DMOT/tree/63def8bde5e199a4e77fdf4fab76a4b3511fe132) 的模型与 predictor，使用 C++ 在线关联、预测及状态管理。

## 模型与部署配置

| Engine | 输入（全 FP32） | 输出（全 FP32） |
|---|---|---|
| Spatial | coordinate_info [N,18]；spatial_info [N,N,19]；spatial_dist [N,N] | instance_feature [N,128] |
| Temporal | instance_feature [N,128]；temporal_info [N,M,12]；temporal_dist [M,N]；tracked_feature [M,128] | motion_feature [N,128]；affinity_logits [N,M] |

Runtime 核对实际 TensorRT Engine 的唯一 optimization profile、名称/方向、dtype、device/linear 格式及动态输出形状；输出原始 Logits，Sigmoid 在 Association。N 为有效检测数，M 为关联前历史数。N=0 不执行网络；N>0/M=0 仅执行 Spatial，motion 等于 instance，affinity 为 [N,0]。零轴不提交 Engine。

- [模型示例](../models/grae_3dmot/model.example.yaml)：schema_version=1、kind=grae_3dmot、Spatial/Temporal 路径、N/M Profile、feature_dimension=128、固定类别顺序 `car, pedestrian, bicycle, bus, motorcycle, trailer, truck`。
- [部署示例](../models/grae_3dmot/deployment.example.yaml)：model_config、device_id、ego_frame_id、object_classes、可选 class_mapping。
- 路径相对各自 YAML 解析。支持 min=1、1≤opt≤max、N≤128、M≤256；采用实际 Engine Profile 上限，超限拒绝，不截断 N 或删除额外历史。
- GRAE 的关联阈值、轨迹保留及特征规则为当前实现固有语义，不是 YAML 参数。

### 输入类别适配

`object_classes` 应与检测器实际类别表相同，ID 为唯一有符号 int32，名称唯一。不声明的业务 ID 为输入错误。默认按名称精确匹配固定七类，已声明但不匹配的类别过滤。

可使用 `class_mapping` 显式映射业务名称 → 模型类别或 null（排除）。每个业务名称恰好一次、无额外键、至少一个支持类；值只能为固定模型类别或 null。多个业务类可共享一个模型类别，关联按模型类别进行，输出 ID 为实际输入业务 ID，匹配后随最新观测更新。轨迹预测保留最近观测 ID，不返回模型索引。

示例中的业务类仅用于展示语法，实际映射由用户确认：

~~~yaml
model_config: model.yaml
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

模块位于 `src/algorithms/grae_3dmot/`。Geometry/Features/Association/TrackManager 可单独进行 CPU 模块验证，不构成 CPU 推理后端。保留检测来源索引；先验证全部检测，包括随后被过滤的目标。模型固定 N 容量在类别过滤后、首帧低分过滤前检查，实际 Profile 限制在特征构建前检查；新 M 容量在候选状态提交前检查。

每帧需有效 EgoPose，Detection 与 Context Header 一致；时间严格递增，参考系取 EgoPose.reference_frame_id，同序列固定，空帧也不补虚假位姿。中心由 R*p+t 转至固定参考系；公共 yaw 构造 wxyz 四元数后左乘完整自车姿态，内部尺寸为 [width,length,height]，无半高偏移。保留完整姿态与四元数符号；输出转换回 Ego 时，仅接受局部 Z 与 Ego +Z 平行的 upright 姿态（容差 1e-6），无法表达则 UnsupportedFormat。

速度按源平面假设把 SDK XY 物理速度扩展为 (vx,vy,0) 再旋转；未知保持缺失，零垂向不是实测速度。坐标与内存约定见 [DATA_SPEC](DATA_SPEC.md)。

### 输入特征

- coordinate_info：`[center(3), quaternion(4), WLH(3), score, one_hot(7)]`。
- spatial_info[i,j]：`[center_i-center_j, quaternion_i-quaternion_j, WLH_i-WLH_j, score_j, one_hot_i-one_hot_j, distance]`；四元数分量直接相减，spatial_dist 为 sqrt(hypot(dx,dy,dz))，即平方和的四次方根。
- temporal_info[i,j]：检测−历史的 `[center(3), quaternion(4), WLH(3), score, age_seconds]` 差；当前检测 age=0，历史按实际观测时刻。纳秒先整数相减再换算秒；temporal_dist[j,i]=sqrt(hypot(dx,dy))，M×N。
- tracked_feature 按历史顺序复制。几何使用双精度，生成连续 FP32 Tensor；非有限值或溢出拒绝。

## 关联与状态

原始 affinity logit 经稳定 Sigmoid，融合关联值为：

`confidence = 0.5 * sigmoid(logit) + 0.5 * exp(-hypot(dx, dy))`，cost=1−confidence。此处距离为普通 XY 欧氏距离，不是特征中的四次方根距离。

| 规则 | 当前实现 |
|---|---|
| 关联 | 模型类别不同禁止匹配；score>0.24 高分先配全部历史，cost limit 0.9；其余低分与剩余历史匹配，limit 0.8 |
| 分配 | 原生 C++ 匈牙利算法，虚拟未匹配端点各 cost_limit/2，最小化匹配代价与未匹配代价之和；超过 limit 的边提前排除。同代价选择确定但不保证等于 LAPJV |
| 新建 | 无历史时 score>0.12 才参与；存在历史时未匹配检测 score>0.12 才新建。ID 从 1 单调分配，不复用，溢出拒绝 |
| 命中 | age 重置为 1，保存当前观测；融合 Feature 为 old*(1−confidence)+current_motion*confidence |
| 漏检 | 每次未匹配推进预测并增加 age；更新前 age<12 保留，第 12 次连续漏检删除。匹配仍可挽回 age=12 的历史 |
| 输出预测 | 普通非空检测帧、未匹配且更新前 age<2 的轨迹输出 score*0.1，内部原始分数/Feature 不变；空检测或全不支持类时推进历史但输出空 |
| 速度 | 已知物理速度直接使用；否则匹配由两次真实观测中心差 / 实际 dt 估算。未知速度历史冻结位置，不伪造零速度 |
| 预测 | 从上次预测时刻积累真实 dt，仅 XY；无固定时间步长、角速度、垂向预测或 Kalman |
| Feature | 无历史新建使用 instance_feature，有历史新建使用 motion_feature；未匹配保留原 Feature |

内部保存本帧检测顺序，随后未匹配历史；下一帧快照与 Tensor 列同步。不存在第三方求解库或 Python Runtime 依赖。

## 事务与 Reset

Prepare 不改变历史，Apply 生成候选状态；完成容量检查及当前 Ego 公共结果转换后才提交时刻、历史、ID 和输出。非法输入、容量或可恢复主机错误不提前消耗时刻/ID。执行异常须排空已提交 GPU 工作；GPU 执行/分配或排空失败时实例失效，要求重建，不调用全局 cudaDeviceReset。Reset 对健康 Runtime 清空轨迹、ID、Feature、时间和参考系，不重载 Engine。公共错误契约见 [API](API_SPEC.md)。

## 资产、构建与运行

将匹配 GPU/TensorRT 的两个 Engine 放于应用模型目录，按上方模板提供 model.yaml 与 deployment.yaml，不将模型资产提交 Git。GRAE-only 需要 CUDA Runtime 开发包、TensorRT 10.3+（major 10）和 yaml-cpp，不需要 NVCC/libspconv/Protobuf/Eigen 或 nvinfer_plugin。构建通用说明见 [BUILD_AND_RUN](BUILD_AND_RUN.md)。

开发构建示例（按实际路径设置；可选最后三个 CMake 变量分别为模型/参考的真实 CTest 配置，缺少时相应测试 SKIP）：

~~~bash
GRAE_MODEL=/absolute/path/to/model.yaml
GRAE_DEPLOY=/absolute/path/to/deployment.yaml
GRAE_REF=/absolute/path/to/reference
TRT_ROOT=/absolute/path/to/TensorRT/targets/x86_64-linux-gnu

cmake -S . -B build/grae -DCMAKE_BUILD_TYPE=Release \
  -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF \
  -DPERCEPTION_ENABLE_BEVFUSION_DET=OFF -DPERCEPTION_ENABLE_GRAE_3DMOT=ON \
  -DBUILD_TESTING=ON -DPERCEPTION_BUILD_EXAMPLES=ON \
  -DTENSORRT_ROOT="$TRT_ROOT" \
  -DPERCEPTION_GRAE_DEPLOYMENT_CONFIG="$GRAE_DEPLOY" \
  -DPERCEPTION_GRAE_MODEL_CONFIG="$GRAE_MODEL" \
  -DPERCEPTION_GRAE_REFERENCE_DIR="$GRAE_REF"
cmake --build build/grae -j8
build/grae/grae_3dmot_demo --batch "$GRAE_DEPLOY" /path/to/replay.jsonl /path/to/new_results.jsonl
~~~

实际配置目标平台的 CUDA/TensorRT 路径；Orin 可用显式 CMake include/library 路径或平台脚本。

开发诊断（reference 含 n1_m1 / n64_m48）：

~~~bash
build/grae/grae_3dmot_module_probe --model "$GRAE_MODEL" --mode suite --input "$GRAE_REF"
build/grae/grae_3dmot_module_probe --model "$GRAE_MODEL" --mode geometry
build/grae/grae_3dmot_module_probe --model "$GRAE_MODEL" --mode tracking
~~~

Probe 还支持 load/spatial/temporal/cascade，读取连续 FP32 bin，校验形状；--device 默认 0，--deployment 可核对配置。Suite 验证形状切换、reference、错误后重试和重复创建；tracking 验证真实 Runtime 的连续构造帧、Feature、ID、漏检和 Reset。退出码 0=PASS、1=FAIL、77=SKIP；配置存在但资产或执行失败不视为 SKIP。

独立 C++ 接入见 [GRAE 示例](../examples/grae_3dmot/README.md)，实际 detector + Tracker 序列见 [DETECTION_TRACKING](DETECTION_TRACKING.md)，性能测量见 [BENCHMARK](BENCHMARK.md)。实机验收范围统一见 [VALIDATION](VALIDATION.md)；构造目标和静止自车功能验证不等于 MOT 精度。
