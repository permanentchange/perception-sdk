# GRAE-3DMOT Tracker

启用 `PERCEPTION_ENABLE_GRAE_3DMOT=ON` 后，通过正式 `LoadGRAETrackerConfig → CreateGRAETracker → ITracker::Update → TrackingResult` 连续跟踪；`Reset` 开始新生命周期。关闭时真实工厂返回 `NotSupported`，不回退 Mock。同实例串行调用、所有权和错误契约见 [API](API_SPEC.md)，坐标及公共数据定义见 [DATA_SPEC](DATA_SPEC.md)。

模型依据 [官方固定提交 63def8b](https://github.com/altkddhfcjs/GRAE-3DMOT/tree/63def8bde5e199a4e77fdf4fab76a4b3511fe132) 的 `trainer/predictor.py`、数据转换与模型实现。已验证的模型资产为 TensorRT 10.3 FP16 mixed Engine，外部 I/O 全部 FP32。资产独立于源码；匹配部署环境的 Engine 可直接使用。

## 模型与配置

| Engine | 输入 | 输出 |
|---|---|---|
| Spatial | coordinate_info [N,18]；spatial_info [N,N,19]；spatial_dist [N,N] | instance_feature [N,128] |
| Temporal | instance_feature [N,128]；temporal_info [N,M,12]；**temporal_dist [M,N]**；tracked_feature [M,128] | motion_feature [N,128]；**affinity_logits [N,M]** |

Runtime 返回原始 Logits，Sigmoid 属于 Association。示例 Profile 为 N=1/64/128、M=1/48/256；唯一 Profile 的 MIN/OPT/MAX、端口数量/名称/方向、dtype、device/linear 格式、动态声明和解析输出 Shape 均与真实 Engine 核对。

- [model.example.yaml](../models/grae_3dmot/model.example.yaml) 描述 schema、Engine 相对路径、Profile、固定 feature_dimension=128 和模型类别顺序：`car, pedestrian, bicycle, bus, motorcycle, trailer, truck`。
- [deployment.example.yaml](../models/grae_3dmot/deployment.example.yaml) 描述 model_config、device_id、ego_frame_id、object_classes 和可选 class_mapping。路径相对所属 YAML 解析；加载失败保留旧配置。
- `object_classes` 是输入业务表，ID 可为完整有符号 int32_t，不等于模型索引。实例创建时建立一次只读映射，公共支持 ID 按配置声明顺序缓存。不支持类别过滤，未声明业务 ID 拒绝，历史业务/模型类别必须一致。
- 私有 `contract.hpp` 集中固定维度、类别及实现上限。合法较小 Profile 仍支持；真实 Engine 验证后的实际 N/M 上限传入 Features 和 TrackManager。固定 N 上限在类别过滤后、首帧分数过滤前检查；实际 N 在特征构建前检查；下一历史 M 在提交前检查，不截断或暗中删除轨迹。
- N=0 不执行 TensorRT，输出 [0,128] 特征与 [0,M] affinity；N>0、M=0 仅执行 Spatial，motion 等于 instance，affinity 为 [N,0]。零轴只表示逻辑空 Tensor，不提交 Engine。


### 输入类别适配

`class_mapping` 是 GRAE 自身的部署配置，与检测器实现无关，不属于模型 manifest 或 SDK 公共类别机制。

- 省略时保留按名称精确匹配的行为，不匹配的已声明类别过滤。
- 显式提供时必须覆盖 `object_classes` 中所有名称且没有额外键；值为固定七类别之一或 YAML null（不参与跟踪）。空映射、重复键、缺项、未知名称或非法模型类别均返回 InvalidConfig；不做模糊匹配或业务别名猜测。
- C++ 使用 `GRAETrackerConfig::class_mapping`（`std::optional<GRAEClassMapping>`）；nullopt 表示使用默认规则。加载和创建采用相同校验，失败保留旧配置或实例。映射在实例生命周期内不变，修改需重新创建。
- 多个输入名称可映射到同一模型类别，仍使用 GRAE 原有模型类别约束进行关联；匹配成功时同一 Track ID 的 class_id 可随最新观测改变，预测保留最后观测 ID。输出始终使用输入业务 ID，不返回模型索引。配置者负责类别语义正确性及多对一关联的适用性。

以下仅为假设输入类别的配置示例，不是针对任何检测模型的推荐映射：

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

C++ 对应字段可直接赋值：

~~~cpp
config.class_mapping = perception::GRAEClassMapping{
    {"walking_person", "pedestrian"},
    {"passenger_car", "car"},
    {"excluded_object", std::nullopt},
};
~~~

`GRAETrackerConfig` 新增成员改变了其 ABI；使用该类型、加载器或工厂的消费者须以同一 SDK 版本源码重新编译、重新链接，不可混用新旧头文件与二进制。其他算法的配置、公共数据和 ITracker 接口未改变。Mock 不实现显式类别映射，请求时返回 UnsupportedFormat。

## 内部职责和执行流

```text
Create: 配置 → 只读类别映射 + Runtime → Tracker
Update: DetectionResult + FrameContext
          → Geometry（一次验证、映射、坐标转换）
          → GeometryFrame
          → TrackManager::Prepare（首帧过滤、历史副本预测）
          → PrepareInputs(GeometryFrame) → BuildFeatures
          → Runtime::Cascade（Spatial → Temporal）
          → Association / Assignment
          → TrackManager::Apply 候选状态
          → Tracker 使用 GeometryToEgo 转换完整公共候选结果
          → 无异常移动提交状态、时间、ID 和输出
```

| 私有模块 | 职责 |
|---|---|
| config / contract | 资产校验、固定模型规格 |
| geometry | SDK Ego ↔ 固定参考系、完整姿态、WLH、来源索引 |
| features | 连续 FP32 Tensor 构建，不预测或更新轨迹 |
| engine / runtime | TensorRT 资源、契约、动态 Shape、同步推理和执行健康状态 |
| assignment / association | 可选全局分配、类别约束、两阶段融合匹配 |
| track_manager | CPU 预测、速度、历史 Feature、ID/age、候选状态与提交 |
| pipeline | 串行组织既有模块，持有实例唯一的只读类别映射 |
| tracker | 公共 ITracker 封装、元数据和 Ego 输出转换 |

正式路径不重建 DetectionResult 或重新转换 GeometryFrame。原检测索引、类别过滤及首帧低分过滤索引保留；支持类别低分目标在存在历史时仍参与关联。所有检测先验证，包括将被过滤的目标。

诊断入口 `PrepareInputs(DetectionResult, FrameContext, config, snapshots, ...)` 独立验证并构建一次映射，然后复用同一 GeometryFrame 入口。CPU Geometry/Features/Association/TrackManager 不依赖 GPU 执行；CPU 测试不代表提供了 CPU 推理后端。

## 几何与特征语义

参考系来自 EgoPose.reference_frame_id，不硬编码 Odom/Global。需要有效匹配的 EgoPose，空帧也不补单位变换。SDK upright yaw 先构造 `[cos(yaw/2),0,0,sin(yaw/2)]`，再左乘完整自车四元数；中心为 R*p+t，尺寸为局部 `[width,length,height]`，无半高度偏移。内部保留完整 wxyz 姿态，仅归一化舍入误差，不翻转 q/-q 符号；应用应保持位姿符号约定一致。

SDK XY 速度采用明确的源平面假设 `(vx,vy,0)` 再旋转，内部标记该假设，垂向零不表示实测；未知速度保持未知。逆向输出仅接受可表达为 SDK upright yaw 的姿态（局部 Z 与 Ego +Z 平行，容差 1e-6），倾斜预测框返回 `UnsupportedFormat`，不投影为 yaw。

- coordinate_info：`[center(3), quaternion(4), WLH(3), score, one_hot(7)]`。
- spatial_info[i,j]：`[center_i-center_j, quaternion_i-quaternion_j, WLH_i-WLH_j, score_j, one_hot_i-one_hot_j, distance]`。四元数直接分量相减；spatial_dist 为 `sqrt(hypot(dx,dy,dz))`，即平方和的四次方根。
- Temporal 临时向量：`[center(3), quaternion(4), WLH(3), score, age_seconds]`。int64 纳秒先相减，再转双精度秒和 FP32，最后做 detection−track；当前检测 age=0，历史采用实际观测时间。temporal_dist[j,i] 为 `sqrt(hypot(dx,dy))`，保持 M×N。
- tracked_feature 按历史顺序原样复制；Features 不融合或更新它。几何运算采用双精度，Tensor 连续 FP32，非有限值和溢出拒绝。

## Association 与状态更新

- 稳定 Sigmoid 使用 `exp(-abs(logit))`，避免大正/负 Logits 溢出。
- `affinity=0.5*sigmoid(logit)+0.5*exp(-hypot(dx,dy))`，这里为普通 XY 欧氏距离，**不是模型输入的四次方根距离**；`cost=1-affinity`。
- 模型类别不同的边设为禁止，不使用距离或类别近似绕过；显式映射的多个业务别名可共享模型类别，关联规则不变。高分 score>0.24 先与全部历史匹配，limit=0.9；低分 score≤0.24 仅与剩余历史匹配，limit=0.8；检测和轨迹索引映射回原 Tensor 顺序。
- 仓库没有可复用的 LAPJV。私有原生 C++ 匈牙利求解器采用 `N+M` 方阵：真实边为 cost，真实行→虚拟列及虚拟行→真实列各为 limit/2，虚拟→虚拟为 0。最小化 `sum(matched costs)+unmatched endpoints*limit/2`，与 `lap.lapjv(extend_cost=True,cost_limit=...)` 的核心数学目标一致。禁止边及超过 limit 的边在求解前排除；不是强制匹配后过滤，也不最大化匹配数量或使用贪心。
- 求解器面向 GRAE 的非负代价和 [0,1] limit，支持矩形及零行/列矩阵。按行列升序扫描，严格小于时更新最短路径，不添加扰动。相同代价时结果确定，但不承诺与 LAPJV 的同成本选择相同；等于 limit 的边可能与虚拟未匹配方案并列。
- 没有引入第三方求解器源码、库或 Python Runtime。

### 官方算法的在线适配

核心分组、阈值、融合公式和 Feature 更新依据固定提交 `trainer/predictor.py::_test_mini_seq`；保留原算法，不引入其他 MOT 后端。

- ID 从 1 单调分配，删除后不复用，全部轨迹删除也不重置计数；不复制官方每批创建的额外加一及空历史重新从零编号。UINT64_MAX 可分配一次，随后以内部 0 sentinel 明确拒绝继续分配，防止回绕。Reset 开始新生命周期，ID 重新从 1；允许更换时间域和参考系。
- 新建或成功匹配轨迹保存 age=1、observed=true。未匹配轨迹 observed=false：检查更新前 age<12 才保留并加一，即连续第 1..11 次漏检后保存 age=2..12，第 12 次漏检删除。匹配成功重置 age=1；age=12 的历史在本帧仍可匹配挽回。
- 普通非空检测帧，对更新前 age<2 的未匹配轨迹输出预测几何和 `score*0.1` 的副本；内部原始分数、Feature 不变。空检测或过滤后全不支持的帧推进预测/老化，但不输出预测结果。统一两条分支对保存位置、预测时刻、age 的更新，修正官方空帧分支位置与状态推进差异。
- 检测提供速度时采用 Geometry 变换后的参考系物理速度；否则匹配后以两次**真实观测**的 XY 位置差除以真实观测时间差估算，不使用预测中心。新轨迹无速度时保持未知，预测冻结当前位置，不把未知标为零速度。
- 不使用官方首帧 `velocity*0.5` 或历史 offset 的固定步长；每帧从最后一次预测时刻累计本次实际 dt，避免重复积分。只预测 XY，不做垂向、角速度、Kalman、平滑等模型；速度的平面假设仍由 `Velocity.source_plane_assumption` 记录。
- 首帧/无历史新建轨迹使用 `instance_feature`；存在历史时的新轨迹使用当前 `motion_feature`。已匹配轨迹严格保存 `old*(1-confidence)+current_motion*confidence`，confidence 为融合关联值，不是 cost 或检测 score。未匹配轨迹保留历史 Feature。
- 内部检测与状态顺序保持来源关系（本帧检测顺序，随后未匹配历史），不照搬官方高低分拼接造成的检测重排；下一帧快照和 Tensor 列同步使用该保存顺序。新鲜预测输出按分数稳定降序；不引入官方可视化 500 条截断。

## 事务、错误和 Reset

Prepare 不修改状态；Apply 构造完整候选，完成容量检查和公共输出转换后才提交。倾斜框转换、非法输入、容量或主机分配错误不提前消耗时间/ID，可恢复后重试同一合法时刻。Plan 绑定实例和 revision，提交或 Reset 后不可再次使用，调用方不得修改 Plan。

Runtime 是 GPU 执行健康状态的唯一来源。Engine 异常路径在借用输入和输出仍存活时主动排空；成功则保留原始异常，排空失败保留 CUDA 与原始诊断并使 Runtime 失效。输入错误、排空成功的主机 OutOfMemory 可恢复；GPU 分配/执行或排空失败后要求重建。后续 Update/Reset 返回 InvalidState，不调用全局 cudaDeviceReset；析构仅尽力清理。

Reset 直接检查 Runtime 状态，健康时清空轨迹、时间、参考系、历史 Feature，ID 从 1 开始，不重载 Engine。多个实例互不共享状态。

## 资产与构建

从仓库根目录执行。Engine、checkpoint、ONNX 和 reference 不进入 Git。下面的 `assets` 目录已被忽略，软链接仅建立一次，不覆盖已有文件。

```bash
export GRAE_ASSETS=/path/to/grae_assets
export TRT_ROOT=/path/to/TensorRT/targets/x86_64-linux-gnu
export LD_LIBRARY_PATH="$TRT_ROOT/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p models/grae_3dmot/assets
test -e models/grae_3dmot/assets/grae_spatial.engine || \
  ln -s "$GRAE_ASSETS/trt10.3-sm89-fp16/grae_spatial.engine" models/grae_3dmot/assets/
test -e models/grae_3dmot/assets/grae_temporal.engine || \
  ln -s "$GRAE_ASSETS/trt10.3-sm89-fp16/grae_temporal.engine" models/grae_3dmot/assets/

cmake -S . -B build/grae -DCMAKE_BUILD_TYPE=Release \
  -DPERCEPTION_STRICT_WARNINGS=ON \
  -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF \
  -DPERCEPTION_ENABLE_BEVFUSION_DET=OFF \
  -DPERCEPTION_ENABLE_GRAE_3DMOT=ON \
  -DCUDAToolkit_ROOT=/usr/local/cuda \
  -DTENSORRT_ROOT="$TRT_ROOT" \
  -DPERCEPTION_GRAE_DEPLOYMENT_CONFIG="$PWD/models/grae_3dmot/deployment.example.yaml" \
  -DPERCEPTION_GRAE_MODEL_CONFIG="$PWD/models/grae_3dmot/model.example.yaml" \
  -DPERCEPTION_GRAE_REFERENCE_DIR="$GRAE_ASSETS/reference"
cmake --build build/grae -j8
ctest --test-dir build/grae --output-on-failure
build/grae/perception-sdk-version --version
```

GRAE 默认 OFF；可通过平台安装脚本或手工 CMake 独立启用，支持普通安装和 DEB，见 [构建](BUILD_AND_RUN.md) 与 [打包](PACKAGING.md)。GRAE-only 生产构建不启用 CUDA 编译语言、不需要 NVCC 编译 kernel，也不需要 libspconv、Protobuf、Eigen 或 nvinfer_plugin。C++17、CUDA Runtime 开发包、TensorRT 10.3+（major 10）与 yaml-cpp 必需。实际 Engine 必须与部署 GPU 和 TensorRT 兼容。GRAE 与 Mock 同时启用会在 CMake 明确拒绝。

## 公共调用和开发验证

最小公共示例见 [examples/grae_3dmot](../examples/grae_3dmot/README.md)，真实检测组合见 [DETECTION_TRACKING](DETECTION_TRACKING.md)。

```bash
build/grae/grae_3dmot_demo models/grae_3dmot/deployment.example.yaml

# 开发诊断：suite 使用已有 n1_m1 / n64_m48 reference；其余两项构造 SDK 输入。
build/grae/grae_3dmot_module_probe --model models/grae_3dmot/model.example.yaml \
  --mode suite --input "$GRAE_ASSETS/reference"
build/grae/grae_3dmot_module_probe --model models/grae_3dmot/model.example.yaml --mode geometry
build/grae/grae_3dmot_module_probe --model models/grae_3dmot/model.example.yaml --mode tracking
```

Probe 只在后端启用且 BUILD_TESTING 或 PERCEPTION_BUILD_EXAMPLES 至少一项开启时构建；关闭两项不构建诊断程序。还支持 `load/spatial/temporal/cascade`，单项模式输入目录含连续 FP32 `*.bin`，N/M 从文件大小推导后严格校验。`--device` 默认 0，`--deployment` 可验证部署配置加载。

Suite 检查 n1_m1 → n64_m48 → n1_m1、三个推理入口、空输入/首帧、非法输入后重试、输出保持、重复创建销毁。tracking 模式真实执行 Runtime 并检查连续帧、Feature 传递、ID、漏检、过期和 Reset。诊断构造的输入不属于正式轨迹生成逻辑，也不替代真实数据精度验证。

退出码 0=PASS、1=FAIL、77=SKIP。未配置模型或无 GPU/驱动时 SKIP；明确提供的配置/资产缺失或加载执行失败为 FAIL。`grae_runtime_errors` 只给定错误码测试排空错误传播，没有真实 GPU 故障注入。完整 CPU/Mock/联合构建方式见 [BUILD_AND_RUN](BUILD_AND_RUN.md)。

## 性能测量

公共 Profiling 默认关闭，可在 Update 调用线程按需开启；GRAE 使用相同 CPU/ CUDA Event 基础设施，不增加同步或改变关联策略。独立 Benchmark 支持构造序列和外部检测/EgoPose JSONL，记录实际 N/M、Update 延迟、分阶段耗时及资产哈希。命令和口径见 [Benchmark](BENCHMARK.md)。

## 验证范围与限制

平台、模型、数值、移动自车及长时验收状态统一见 [VALIDATION](VALIDATION.md)。静止自车烟测、ID 延续、CPU 错误分类测试不代表生产质量验收。
