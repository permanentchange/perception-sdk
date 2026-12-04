# GRAE-3DMOT Tracker 与 TensorRT Runtime

当前已实现正式公共 `ITracker`：启用 `PERCEPTION_ENABLE_GRAE_3DMOT=ON` 后，`LoadGRAETrackerConfig` 加载配置，`CreateGRAETracker` 初始化真实 Engine，并通过 `Update` 连续跟踪、返回当前 Ego 坐标系的 `TrackingResult`，支持 `Reset`。私有 Geometry/Features/Association/Assignment/Track Manager/Pipeline 继续复用。关闭 GRAE 时保留 `NotSupported`，Mock 使用原有独立实现。所有公共头文件和 API 签名保持不变。

模型来源为 [GRAE-3DMOT 固定提交](https://github.com/altkddhfcjs/GRAE-3DMOT/tree/63def8bde5e199a4e77fdf4fab76a4b3511fe132)。仅消费已经构建的 TensorRT 10.3 FP16 mixed Engine，外部 IO 为 FP32；不导出 ONNX，不重建 Engine。

## 模块职责

- `config.hpp/.cpp`：检查模型 schema、固定类别顺序、128 维特征、N/M Profile、Engine 文件以及部署配置；相对路径从所属 YAML 文件目录解析，失败保留原对象。公共 `object_classes` 为独立类别表，Geometry 按名称映射业务 ID，不直接作为 one-hot 索引。
- `geometry.hpp/.cpp`：SDK Ego 检测到固定参考系、完整四元数、WLH 尺寸、可选速度、类别映射与来源索引；提供逆变换及严格 upright 导出辅助函数。
- `features.hpp/.cpp`：纯 CPU 特征构建和 `PrepareInputs`，消费外部历史快照，不维护轨迹状态，不调用 Engine。
- `engine.hpp/.cpp`：GRAE 专属 TensorRT 10 name-based adapter；检查真实 Engine 的精确端口数量、名称、方向、FP32 dtype、device/linear 格式、动态维度声明和唯一 Profile 的 MIN/OPT/MAX。检查 Context 推导出的输出 Shape，然后执行 `enqueueV3`。
- `runtime.hpp/.cpp`：每实例持有设备、单 CUDA Stream、两个 Engine/Context 和可复用设备 Buffer，提供私有 Spatial、Temporal、Cascade 入口。级联使用拥有存储的 Host 中间结果，按同一 Stream 同步传递；成功输出拥有自身存储，失败保留旧结果。校验失败可重试，CUDA/推理失败后需重建实例。仅支持同实例串行调用。
- `association.hpp/.cpp`、`assignment.hpp/.cpp`：纯 CPU 融合关联、类别约束、两阶段全局分配。
- `track_manager.hpp/.cpp`：纯 CPU 轨迹预测、观测速度估算、历史特征更新、ID 与 age 生命周期及事务提交。
- `pipeline.hpp/.cpp`：私有连续帧入口，调用原 Geometry/Features/Runtime，支持提交前候选结果校验。
- `tracker.cpp`：正式 `ITracker` 封装与工厂，缓存业务类别与支持 ID，用 `GeometryToEgo` 转换公共输出；不重复实现跟踪算法。
- `tools/grae_3dmot_module_probe.cpp`、`tools/grae_3dmot_tracking_probe.cpp`：链接同一 Runtime Object Library，真实执行 C++ 推理；不调用 trtexec 或 Python。私有符号不导出，未新增 SDK API。
- `cmake/GpuRuntimeDependencies.cmake`：CUDA Runtime、TensorRT nvinfer 和 yaml-cpp；检测器的 CUDA kernel、libspconv、Protobuf、插件依赖仍在 `GpuDependencies.cmake` 中。

Spatial 端口为 `coordinate_info [N,18]`、`spatial_info [N,N,19]`、`spatial_dist [N,N]` → `instance_feature [N,128]`。

Temporal 为 `instance_feature [N,128]`、`temporal_info [N,M,12]`、**`temporal_dist [M,N]`**、`tracked_feature [M,128]` → `motion_feature [N,128]`、**`affinity_logits [N,M]`**。Runtime 保留原始 Logits，由 Association 做 Sigmoid 和匹配。

模型配置声明范围 N=1/64/128、M=1/48/256，创建时与真实 Engine Profile 比较。固定模型维度、类别顺序及支持上限集中于私有 `contract.hpp`。兼容的较小 Profile 仍受支持；Runtime 在验证真实 Engine 后，把实际 N/M 最大值传给 Features 和 TrackManager，当前输入及下一历史状态都必须符合该容量，超出时不提交时间、ID 或输出。业务类别 ID 支持完整有符号 int32_t，只有模型类别索引受 0..6 限制。运行时拒绝越界、错误 Shape/元素数和非有限输入，不截断。内部 Tensor 的 Shape 必须完整，包括零维轴；`N=0` 时返回 `[0,128]` 特征与 `[0,M]` affinity；`M=0,N>0` 时仅运行 Spatial，motion 等于 instance，affinity 为 `[N,0]`。直接调用 Temporal 且 M=0 时拷贝输入 instance。空输入不会提交给 TensorRT。

## 资产与构建（SmartCudaa 同样适用）

从仓库根目录执行。Engine、checkpoint、ONNX 和 reference 不进入 Git。下面的 `assets` 目录已被忽略，软链接仅建立一次，不覆盖已有文件。

```bash
export GRAE_ASSETS="$HOME/workspace/openmmlab/grae-deploy/artifacts"
export TRT_ROOT="$HOME/TensorRT-10.3.0.26/targets/x86_64-linux-gnu"
export LD_LIBRARY_PATH="$TRT_ROOT/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p models/grae_3dmot/assets
ln -s "$GRAE_ASSETS/trt10.3-sm89-fp16/grae_spatial.engine" models/grae_3dmot/assets/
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

GRAE 默认 OFF；GRAE-only 不启用 CUDA 编译语言、不需要 NVCC 编译 kernel，也不需要 libspconv、Protobuf、Eigen 或 nvinfer_plugin。C++17、CUDA Runtime 开发包、TensorRT 10.3+（major 10）与 yaml-cpp 必需。实际 Engine 必须与部署 GPU 和 TensorRT 兼容。GRAE 与 Mock 同时启用会在 CMake 明确拒绝。

## C++ 诊断

`--model` 指定模型 YAML，`--device` 指定 GPU（默认 0）；`--deployment` 可附加验证公开配置加载器。单项模式的输入目录包含已有的 row-major FP32 `*.bin`。N 从 `coordinate_info.bin` 或 `instance_feature.bin` 元素数推导，M 从 `tracked_feature.bin` 推导；随后检查全部文件大小和 Runtime Shape。

```bash
build/grae/grae_3dmot_module_probe \
  --model models/grae_3dmot/model.example.yaml \
  --deployment models/grae_3dmot/deployment.example.yaml \
  --device 0 --mode load

# 分别替换 MODE 为 spatial、temporal、cascade
MODE=cascade
build/grae/grae_3dmot_module_probe \
  --model models/grae_3dmot/model.example.yaml --device 0 \
  --mode "$MODE" --input "$GRAE_ASSETS/reference/n64_m48"

# 完整基础验收：小/常规规模、切换 Shape、空输入、首帧、非法输入、生命周期
build/grae/grae_3dmot_module_probe \
  --model models/grae_3dmot/model.example.yaml \
  --deployment models/grae_3dmot/deployment.example.yaml \
  --device 0 --mode suite --input "$GRAE_ASSETS/reference"

# 可选上界烟测，使用已有 reference
build/grae/grae_3dmot_module_probe \
  --model models/grae_3dmot/model.example.yaml --device 0 \
  --mode cascade --input "$GRAE_ASSETS/reference/n128_m256"
```

Suite 在同一实例执行 `n1_m1 → n64_m48 → n1_m1` 的三个模式，验证输出 Shape/有限值；验证 N=0（M=0 和 M>0）、M=0、N/M 越界、负维度、错误元素数量、反置 temporal_dist、NaN 输入、失败保留旧结果和可重试。它还比较显式 Spatial→Temporal 与 Cascade 的连接结果，并重建/销毁三次。此比较仅检查连接，不设置模型精度误差阈值。

退出码 0=PASS，1=FAIL，77=SKIP。未提供外部模型配置时测试明确 SKIP；资产配置有效但没有 GPU/驱动时也 SKIP。显式提供配置但资产缺失、Engine 加载失败、Profile/端口不符、执行失败或 NaN/Inf 均 FAIL。没有外部资产时，GRAE CTest 仍存在并以 SKIP 返回，不伪造推理。

## 回归命令

```bash
cmake -S . -B build/grae-cpu -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF \
  -DPERCEPTION_STRICT_WARNINGS=ON
cmake --build build/grae-cpu -j8
ctest --test-dir build/grae-cpu --output-on-failure

cmake -S . -B build/grae-mock -DPERCEPTION_BUILD_MOCK=ON \
  -DPERCEPTION_STRICT_WARNINGS=ON
cmake --build build/grae-mock -j8
ctest --test-dir build/grae-mock --output-on-failure

# 三个模块同时构建，现有检测器算法测试一起执行
cmake -S . -B build/grae-all -DCMAKE_BUILD_TYPE=Release \
  -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=ON \
  -DPERCEPTION_ENABLE_BEVFUSION_DET=ON -DPERCEPTION_ENABLE_GRAE_3DMOT=ON \
  -DPERCEPTION_STRICT_WARNINGS=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DTENSORRT_ROOT="$TRT_ROOT" \
  -DPERCEPTION_GRAE_DEPLOYMENT_CONFIG="$PWD/models/grae_3dmot/deployment.example.yaml" \
  -DPERCEPTION_GRAE_MODEL_CONFIG="$PWD/models/grae_3dmot/model.example.yaml" \
  -DPERCEPTION_GRAE_REFERENCE_DIR="$GRAE_ASSETS/reference"
cmake --build build/grae-all -j8
ctest --test-dir build/grae-all --output-on-failure
python3 -m unittest discover -s tests -p 'test_*.py'
```

## Runtime 阶段实测结果（2026-12-04，上一阶段）

基于 `origin/main b883d8b`，Ubuntu x86_64、RTX 4090/SM89、CUDA 12.8.61、TensorRT 10.3.0.26，使用已有外部 Engine 和 reference。所有 C++ 构建启用严格警告。

| 检查 | 结果 |
|---|---|
| GRAE-only CTest | 10/10 PASS，无 SKIP |
| CPU/no-backend CTest | 9/9 PASS |
| Mock CTest | 11/11 PASS |
| CenterPoint + BEVFusionDet + GRAE CTest | 17/17 PASS，无 SKIP，含检测器 GPU 算子测试 |
| Python `test_*.py`（含架构边界） | 23/23 PASS |
| GRAE 真实 Spatial / Temporal / Cascade | n1_m1、n64_m48 全部 PASS，Shape 正确、全部有限 |
| GRAE 上界真实 Cascade | n128_m256 PASS，输出 `[128,128]`、`[128,128]`、`[128,256]`，全部有限 |
| GRAE 首帧/空输入/非法输入/切换 Shape/反复构造销毁 | Suite PASS；GPU 0 的 CTest 和 GPU 1 的直接诊断均 PASS |
| 错误 Profile、损坏 Engine、缺失配置、非法 Device | 诊断工具均返回 FAIL/1，符合预期 |
| 未指定模型、通过 CUDA_VISIBLE_DEVICES 隐藏 GPU | 均明确 SKIP/77，符合预期 |
| 现有检测器完整 C++ 烟测 | 联合构建的 BEVFusionDet 对已有两帧均 Infer 成功，0 失败；CenterPoint 对已有点云 Infer 成功（空检测），无数值验收 |
| 公共 API / 模块边界 / 资产隔离 | 公共头文件、检测器源码、Mock、公共 CUDA 工具无修改；无私有 GRAE 导出符号；GRAE-only 的直接依赖无 libspconv/Protobuf；模型及软链接不进入 Git |

这批结果仅验证流程、契约与基本生命周期，不代表跟踪精度或模型数值精度验收。现有检测器烟测日志位于本机忽略目录 `test_outputs/grae-detector-regression-dlit9v9y/`，CTest 结果位于各构建目录的 `Testing/Temporary/LastTest.log`。

## 阶段 3：几何特征与 SDK 适配

数据流为 `DetectionResult + FrameContext + GRAETrackerConfig + TrackSnapshot[] → PrepareInputs → PreparedInput → Runtime::Cascade`。全部位于 GRAE 私有目录，不改变公共 API、检测器或 TensorRT Engine/Runtime。CPU 模块编译为内部 Object Library，仅在启用 GRAE 时链接进 SDK；CPU 测试可在 no-backend/Mock 构建单独链接，不向 Mock 库混入真实后端。

`ObjectGeometry` 保存完整姿态、三维中心、局部 WLH 尺寸、分数、业务/模型类别、实际观测时间、可选速度及原始检测索引。`header` 表示几何所在坐标系及几何时刻。`GeometryFrame` 在 N=0 时仍保存参考帧，并记录被过滤的原始索引。`TrackSnapshot.predicted.header` 必须等于当前固定参考帧 header；位置已经由调用方预测，`observation_time_ns` 是上一次实际观测时间，不能用预测时间覆盖。`motion_feature` 为固定 128 维数组，按输入轨迹顺序原样复制。

最小内部调用方式（不作为公共 SDK 接口安装）：

```cpp
perception::grae::PreparedInput prepared;
auto status = perception::grae::PrepareInputs(detections, context, config, snapshots, prepared);
perception::grae::Output output;
if (status.ok()) {
    status = runtime.Cascade(prepared.features.spatial, prepared.features.history, output);
}
// output 第 i 行对应 prepared.detections.objects[i].original_detection_index；
// affinity 第 j 列对应 snapshots[j]。成功后才消费 output。
```

### 与官方输入语义的对应及必要适配

依据本地固定提交的 `trainer/predictor.py::spatial_feature/temporal_feature/setup_instance/_test_mini_seq`、`tools/convert_dataset.py`、`dataset/nuscenes_dataset.py`、`models/main.py`：

- 官方直接消费 NuScenes 序列中的中心、四元数、WLH 尺寸及类别。本 SDK 从 upright Ego box 构造 `q_ego_from_box = [cos(yaw/2),0,0,sin(yaw/2)]`，再用 `q_reference_from_ego * q_ego_from_box` 左乘变换；中心为 `R*p+t`，局部尺寸保持不变，重排为 `[width,length,height]`。几何中心不做半高度偏移。
- 参考系来自当前 EgoPose 的 `reference_frame_id`，不绑定 NuScenes Global、Odom 或固定字符串。Detection/Context 的时间、sequence_id、frame_id 必须一致；EgoPose 时间必须匹配。位姿必须存在且有限，四元数范数误差允许 1e-6，计算时仅归一化舍入误差，**不翻转 q/-q 符号**。调用方应保持参考系和位姿四元数符号约定稳定；本阶段不评估不同参考系下的模型精度。
- 完整姿态保留到特征输入。`GeometryToEgo` 先做逆变换，仅当目标局部 Z 与 Ego +Z 平行（1e-6 容差）时返回 upright box，否则 `UnsupportedFormat`；不把倾斜框静默投影为无损 yaw。检测对象本身无 header，未来结果 header 应采用已验证的 `context.header`。未知速度保持 `nullopt`。对 SDK 已提供的 XY 物理速度，本适配器明确采用源平面运动假设 `(vx,vy,0)` 再旋转，`Velocity.source_plane_assumption=true` 记录该假设，垂向零不是实测值；不加平移、不估计速度。逆向只输出 SDK 能表达的 XY 分量。
- 按配置类别名称建立非连续业务 ID→固定模型索引的映射，精确匹配七个类别。已声明但不支持的类别过滤并记录原索引；未声明 ID 返回 `InvalidArgument`。历史快照必须已是受支持类别且业务/模型索引一致，历史顺序保持不变。不执行官方数据准备阶段的 NMS、0.1 过滤或 predictor 的匹配阈值。
- `coordinate_info` 为 `[center(3), quaternion(4), WLH(3), score(1), one_hot(7)]`。`spatial_info[i,j]` 为 `[center_i-center_j, quaternion_i-quaternion_j, WLH_i-WLH_j, score_j, one_hot_i-one_hot_j, distance]`。四元数分量直接相减；距离为 `sqrt(hypot(dx,dy,dz))`，即平方和的四次方根。
- Temporal 临时向量为 `[center(3), quaternion(4), WLH(3), score(1), age_seconds(1)]`。先以 int64 纳秒做 `current-observation`，转换为双精度秒再转 FP32，然后逐分量计算 detection−track。当前 SDK 检测 age=0；历史 age 使用实际观测时间。`temporal_dist[j,i]=sqrt(hypot(dx,dy))`，忽略 Z，保持 **M×N**。历史 feature 不融合、不更新。
- 几何变换使用双精度，最终 Tensor 为连续 FP32；溢出/非有限值明确拒绝。N 上限在类别过滤后检查，不截断支持类别；M 上限按提供快照数检查。首帧不构造 Temporal 临时关系，仅保留 Runtime 要求的零轴 Tensor 描述；N=0 使用原 Runtime 空输入路径。缺失位姿即使在空帧中也报错。

### SmartCudaa 编译与验证

沿用前文资产软链接与 GRAE-only CMake 命令，**直接使用已有 SM89 FP16 Engine**。增加的 CPU 单元测试无需模型、YAML、GPU 或 TensorRT：

```bash
cmake -S . -B build/grae-features-cpu \
  -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF \
  -DPERCEPTION_ENABLE_CONFIG_TESTS=OFF -DPERCEPTION_BUILD_EXAMPLES=OFF \
  -DPERCEPTION_STRICT_WARNINGS=ON
cmake --build build/grae-features-cpu --target grae_features_test -j8
ctest --test-dir build/grae-features-cpu -R '^grae_features$' --output-on-failure

# 重新配置已有 GRAE 构建以注册新测试
cmake -S . -B build/grae
cmake --build build/grae -j8
ctest --test-dir build/grae --output-on-failure

# 无需 --input 或 reference 文件：从合法 SDK 数据生成真实特征
build/grae/grae_3dmot_module_probe \
  --model models/grae_3dmot/model.example.yaml --device 0 --mode geometry

# 回归上一阶段 + 新几何测试；三模块构建方法见上文
cmake --build build/grae-all -j8
ctest --test-dir build/grae-all --output-on-failure
python3 -m unittest discover -s tests -p 'test_*.py'
```

`geometry` 模式仅在诊断工具中构造测试用检测、Context 和外部历史快照：非平凡平移/倾斜姿态、非连续类别 ID、类别过滤、N=2/M=0、N=2/M=3、N=0/M=3 和 N=M=0，分别调用真实 Spatial、Temporal 和 Cascade，并检查 Shape 与有限值。诊断 fixture 的历史位置及 128 维 Feature 是明确构造的测试输入，不属于正式轨迹生成、预测或更新逻辑。`--deployment` 保持上一阶段的配置加载检查用途；geometry fixture 使用工具中明确指定的测试类别表。

### 阶段 3 实测结果（2026-12-04）

在上一阶段提交 `78229b4` 上继续开发，RTX 4090、CUDA 12.8.61、TensorRT 10.3.0.26，严格 C++ 警告开启：

| 检查 | 结果 |
|---|---|
| CPU/no-backend CTest | 10/10 PASS，包含新 `grae_features` |
| 独立 CPU Geometry/Features（关闭 YAML 配置测试，ASan+UBSan） | 1/1 PASS，无 sanitizer 报错 |
| GRAE-only CTest | 12/12 PASS，0 FAIL、0 SKIP，保留上一阶段全部测试 |
| Mock CTest | 12/12 PASS |
| 三模块联合构建 CTest | 19/19 PASS，含原检测器 CPU/GPU 测试，0 FAIL、0 SKIP |
| Python 测试，含新架构边界 | 24/24 PASS |
| 新几何特征真实推理 | 首帧、历史、空输入及三个执行入口均 PASS；输出 `[2,128]`、`[2,3]` 等 Shape 正确，无 NaN/Inf；GPU 0 CTest 和 GPU 1 直接执行均 PASS |
| 原检测器 C++ 推理回归 | BEVFusionDet 两帧均 Infer 成功，CenterPoint 对已有点云 Infer 成功（空检测）；日志在 `test_outputs/grae-stage3-detector-regression-9eykm_ll/` |
| 诊断 SKIP/FAIL 分支 | 新几何 CTest 未配置资产时 SKIP；直接运行无模型/隐藏 GPU 返回 77；显式缺失配置返回 FAIL/1，均符合预期 |
| 公共 API、Engine/Runtime、资产 | 公共头文件、原检测器、Mock、Engine/Runtime、官方源码无修改；GRAE 私有符号未导出，无新增模型资产 |

CPU 预期值检查覆盖平移、Yaw/非平面姿态、非交换四元数乘法顺序、正逆向往返、倾斜 upright 拒绝、WLH/wxyz 顺序、七类映射/不支持类过滤/未声明 ID、完整 Spatial/Temporal 特征排列、3D 与 XY 四次方根距离、1 ns 时间差、历史 Feature 顺序、空轴、容量及失败保留原对象。未进行模型精度或性能专项验收。

## 阶段 4：Association 与 Track Manager

阶段 4 建立了私有流程（公共接口现已在阶段 5 接入）。`Pipeline::Create(config, instance)` 创建一次 Runtime，`Pipeline::Update(detections, context, result)` 串行处理连续帧；返回的是私有 `TrackingFrame`，几何与 header 均在 EgoPose 指定的固定参考系，尚不转换为公共 `TrackingResult`。`Pipeline::Reset` 保留模型资源并开始新生命周期。这些私有接口仅在 `src/algorithms/grae_3dmot/` 中，不作为 SDK 公共 API 安装。

### 数据流与事务

1. `TrackManager::Prepare` 调用原 Geometry 验证全部输入，包括将被类别/首帧分数过滤的目标。成功帧的时间必须严格递增，参考系在 Reset 前不能改变，空帧也提交时间。
2. 在历史状态的副本上预测：从上次成功处理帧的几何时刻计算实际 dt，仅更新参考系 XY，Z/完整四元数/局部尺寸保留；历史快照携带实际观测时间和保存的 128 维 Motion Feature。
3. 调用原 `PrepareInputs`。无历史时仅选择 score>0.12 的支持类别，保留原检测索引；有历史时不过滤低分检测。N=0 的输入走原 Runtime 空路径，不提交 Engine；M=0 仅执行 Spatial。
4. `Pipeline` 调用原 `Runtime::Cascade`；Temporal 原始 Logits 交给独立 Association。
5. `TrackManager::Apply` 在临时结果上执行匹配、Feature/速度更新、新 ID 分配、老化和输出策略。**包括新增轨迹在内的下一历史容量必须≤256**；N≤128，均不截断。
6. 所有可能分配内存及失败的检查完成后，以不抛异常的移动一次提交 state、时间、ID 计数和输出。失败保持这些对象不变，可修正输入后重试同一未来时刻。Plan 绑定实例及 revision，提交或 Reset 后旧 Plan 拒绝再次使用；调用方不得修改 Plan。

Runtime 是执行健康状态的唯一权威来源，Pipeline 不重复分类 TensorRT/CUDA 错误。Reset 直接查询私有 Runtime 状态后清理 CPU 状态，不构造零 Tensor、不执行 Engine、不重新加载模型。输入错误及排空成功的主机 OutOfMemory 保留状态并可重试；GPU 分配/执行错误或主动排空失败使 Runtime 失效，后续 Update/Reset 返回 InvalidState 并要求重建。排空失败优先返回相应 CUDA 错误（包括 DeviceLost），以固定容量诊断保存原异常信息；析构仍尽力清理，不调用 cudaDeviceReset。`grae_runtime_errors` 只测试给定错误码的传播，不制造真实 GPU 故障。

### Assignment 与两阶段关联

- 稳定 Sigmoid 使用 `exp(-abs(logit))`，避免大正/负 Logits 溢出。
- `affinity=0.5*sigmoid(logit)+0.5*exp(-hypot(dx,dy))`，这里为普通 XY 欧氏距离，**不是模型输入的四次方根距离**；`cost=1-affinity`。
- 模型类别不同的边设为禁止，不使用距离或类别近似绕过。高分 score>0.24 先与全部历史匹配，limit=0.9；低分 score≤0.24 仅与剩余历史匹配，limit=0.8；检测和轨迹索引映射回原 Tensor 顺序。
- 仓库没有可复用的 LAPJV。新增的原生 C++ 匈牙利求解器采用 `N+M` 方阵：真实边为 cost，真实行→虚拟列及虚拟行→真实列各为 limit/2，虚拟→虚拟为 0。最小化 `sum(matched costs)+unmatched endpoints*limit/2`，与 `lap.lapjv(extend_cost=True,cost_limit=...)` 的核心数学目标一致。禁止边及超过 limit 的边在求解前排除；不是强制匹配后过滤，也不最大化匹配数量或使用贪心。
- 求解器面向 GRAE 的非负代价和 [0,1] limit，支持矩形及零行/列矩阵。按行列升序扫描，严格小于时更新最短路径，不添加扰动。相同代价时结果确定，但不承诺与 LAPJV 的同成本选择相同；等于 limit 的边可能与虚拟未匹配方案并列。
- 没有引入第三方求解器源码、库或 Python Runtime。

### 相对官方离线 predictor 的在线适配

核心分组、阈值、融合公式和 Feature 更新依据固定提交 `trainer/predictor.py::_test_mini_seq`；保留原算法，不引入其他 MOT 后端。

- ID 从 1 单调分配，删除后不复用，全部轨迹删除也不重置计数；不复制官方每批创建的额外加一及空历史重新从零编号。UINT64_MAX 可分配一次，随后以内部 0 sentinel 明确拒绝继续分配，防止回绕。Reset 开始新生命周期，ID 重新从 1；允许更换时间域和参考系。
- 新建或成功匹配轨迹保存 age=1、observed=true。未匹配轨迹 observed=false：检查更新前 age<12 才保留并加一，即连续第 1..11 次漏检后保存 age=2..12，第 12 次漏检删除。匹配成功重置 age=1；age=12 的历史在本帧仍可匹配挽回。
- 普通非空检测帧，对更新前 age<2 的未匹配轨迹输出预测几何和 `score*0.1` 的副本；内部原始分数、Feature 不变。空检测或过滤后全不支持的帧推进预测/老化，但不输出预测结果。统一两条分支对保存位置、预测时刻、age 的更新，修正官方空帧分支位置与状态推进差异。
- 检测提供速度时采用 Geometry 变换后的参考系物理速度；否则匹配后以两次**真实观测**的 XY 位置差除以真实观测时间差估算，不使用预测中心。新轨迹无速度时保持未知，预测冻结当前位置，不把未知标为零速度。
- 不使用官方首帧 `velocity*0.5` 或历史 offset 的固定步长；每帧从最后一次预测时刻累计本次实际 dt，避免重复积分。只预测 XY，不做垂向、角速度、Kalman、平滑等模型；速度的平面假设仍由 `Velocity.source_plane_assumption` 记录。
- 首帧/无历史新建轨迹使用 `instance_feature`；存在历史时的新轨迹使用当前 `motion_feature`。已匹配轨迹严格保存 `old*(1-confidence)+current_motion*confidence`，confidence 为融合关联值，不是 cost 或检测 score。未匹配轨迹保留历史 Feature。
- 内部检测与状态顺序保持来源关系（本帧检测顺序，随后未匹配历史），不照搬官方高低分拼接造成的检测重排；下一帧快照和 Tensor 列同步使用该保存顺序。新鲜预测输出按分数稳定降序；不引入官方可视化 500 条截断。

### SmartCudaa 编译与验证

沿用前文资产准备和 SM89 FP16 Engine，不重新导出或构建模型。新的 tracking 诊断不需要 reference 文件；旧 Runtime suite 仍使用已有 reference。

```bash
# CPU-only，无 CUDA/TensorRT/YAML 依赖
cmake -S . -B build/grae-tracking-cpu \
  -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF \
  -DPERCEPTION_ENABLE_CONFIG_TESTS=OFF -DPERCEPTION_BUILD_EXAMPLES=OFF \
  -DPERCEPTION_STRICT_WARNINGS=ON
cmake --build build/grae-tracking-cpu --target grae_tracking_test -j8
ctest --test-dir build/grae-tracking-cpu -R '^grae_tracking$' --output-on-failure

# GRAE-only，新建构建目录也可使用
cmake -S . -B build/grae -DCMAKE_BUILD_TYPE=Release \
  -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF \
  -DPERCEPTION_ENABLE_BEVFUSION_DET=OFF -DPERCEPTION_ENABLE_GRAE_3DMOT=ON \
  -DPERCEPTION_STRICT_WARNINGS=ON \
  -DTENSORRT_ROOT="$HOME/TensorRT-10.3.0.26/targets/x86_64-linux-gnu" \
  -DPERCEPTION_GRAE_DEPLOYMENT_CONFIG="$PWD/models/grae_3dmot/deployment.example.yaml" \
  -DPERCEPTION_GRAE_MODEL_CONFIG="$PWD/models/grae_3dmot/model.example.yaml" \
  -DPERCEPTION_GRAE_REFERENCE_DIR="$HOME/workspace/openmmlab/grae-deploy/artifacts/reference"
cmake --build build/grae -j8
ctest --test-dir build/grae --output-on-failure
build/grae/grae_3dmot_module_probe \
  --model models/grae_3dmot/model.example.yaml --device 0 --mode tracking

# 前文已有配置的回归构建
cmake --build build/grae-mock -j8
ctest --test-dir build/grae-mock --output-on-failure
cmake --build build/grae-all -j8
ctest --test-dir build/grae-all --output-on-failure
python3 -m unittest discover -s tests -p 'test_*.py'
```

`tracking` 模式构造的是诊断用合法 SDK 连续帧，不注入或替换网络输出。正式 Pipeline 每帧都使用已有 C++ Runtime：首帧为空阈值检查、Spatial 创建，再经过不同 N/M 的真实 Temporal 关联、位姿变化、低分匹配、另一类别出现、漏检预测、空帧、恢复、12 次漏检过期、全空后的 ID 延续，以及 Reset 后重新执行 Spatial/Temporal。烟测检查保存的 Feature 精确传入下一帧 `tracked_feature`、Feature 确实更新、状态有限、ID/类别/速度/时序和错误回滚。

### 阶段 4 实测结果（2026-12-04）

开发基线为 `d30b81a`；RTX 4090/SM89、CUDA 12.8.61、TensorRT 10.3.0.26，严格 C++ 警告开启：

| 检查 | 结果 |
|---|---|
| CPU/no-backend CTest | 11/11 PASS，新增 `grae_tracking` |
| 独立 CPU 跟踪测试，ASan+UBSan | PASS，无 sanitizer 报错 |
| GRAE-only CTest | 14/14 PASS，保留此前全部测试，0 FAIL、0 SKIP |
| Mock CTest | 13/13 PASS |
| 三模块联合构建 CTest | 21/21 PASS，含原检测器 CPU/GPU 测试，0 FAIL、0 SKIP |
| Python 测试，含跟踪模块边界 | 25/25 PASS |
| 真实 TensorRT 连续帧烟测 | GPU 0 CTest、GPU 1 直接 tracking 模式均 PASS |
| 原检测器完整 C++ 烟测 | BEVFusionDet 两帧 Infer 成功，CenterPoint 对已有点云 Infer 成功（空检测）；日志位于 `test_outputs/grae-stage4-detector-regression-5bvepz74/` |
| 无模型/无 GPU/缺失配置诊断 | 未配置模型的 tracking CTest 为 SKIP；无模型或隐藏 GPU 返回 77，显式缺失配置返回 FAIL/1，均符合预期 |
| API、资产及模块隔离 | 公共头文件、原检测器、Mock、原 Geometry/Features/Engine/Runtime、官方源码均无修改；未新增模型资产 |

CPU 覆盖非贪心全局最优、矩形矩阵、可选未匹配目标函数、禁止边、cost_limit、确定性同价处理、Sigmoid/融合/类别约束、高低分原始索引、低于 0.12 的历史匹配、Feature 加权、速度与实际 dt 预测、真实观测位置、预测输出分数隔离、ID 延续/耗尽、age 精确边界、所有类别不支持、Reset/旧 Plan 拒绝、N 和下一历史 M 容量及失败回滚。没有进行 CUDA 设备故障注入、MOT 指标、数值精度或性能验收。

## 阶段 5：正式公共 Tracker

`LoadGRAETrackerConfig → CreateGRAETracker → ITracker::Update → TrackingResult` 是正式入口，完整示例见 [examples/grae_3dmot](../examples/grae_3dmot/README.md)。创建失败保留原实例，模型加载失败不会替换为 Mock。`object_classes()` 返回创建时复制的完整业务表；`supported_class_ids()` 缓存按配置声明顺序排列的受支持业务 ID，不包含不支持的类别，不要求 ID 连续。两个查询返回的引用在实例生命周期内稳定。

公共封装只持有配置、Pipeline 和类别元数据。每次 Update 的数据流为：原 Pipeline Prepare → 真实 Runtime → TrackManager 构造候选状态/内部 TrackingFrame → 公共候选输出转换 → 提交。为保留旧诊断入口，私有 `Pipeline::Update` / `TrackManager::Apply` 增加一个默认空的提交前回调；所有容量检查、候选状态及 Header 分配完成后调用回调。回调使用原 `GeometryToEgo`，完整转换所有对象和当前 `context.header`；任何 Status 错误或分配异常都在提交前返回。随后仅使用编译期检查为 noexcept 的移动，提交状态及公共输出。不复制整个 Pipeline，不 Reset 回滚，不修改 Runtime。

公共结果保留内部顺序、Track ID、业务 class_id 和预测分数，Box/速度返回当前 Ego 坐标系，未知速度仍为 nullopt。内部参考系 Header 不直接作为公共 Header。完整四元数在内部保持；无法表示为 upright yaw 的倾斜框仍返回 `UnsupportedFormat`。该失败保留时间、轨迹、ID 计数和调用者旧结果，允许修正姿态后重试同一时刻。

`Reset` 复用 Pipeline：检查 Runtime 健康后清空轨迹、时序、参考系和历史 Feature，ID 从 1 开始；健康 Engine 不重载，不可恢复 Runtime 错误不返回虚假的成功。多个 Tracker 实例完全独立，同实例所有调用按串行约定执行。

### 编译和公共 API 验证

前文 GRAE-only 命令已包含 `PERCEPTION_GRAE_DEPLOYMENT_CONFIG`；该路径指部署 YAML，而原 module probe 的 `PERCEPTION_GRAE_MODEL_CONFIG` 指模型 YAML。重新配置已存在构建时也需设置新选项：

```bash
cmake -S . -B build/grae \
  -DPERCEPTION_GRAE_DEPLOYMENT_CONFIG="$PWD/models/grae_3dmot/deployment.example.yaml"
cmake --build build/grae -j8
ctest --test-dir build/grae --output-on-failure
build/grae/grae_tracker_api_test models/grae_3dmot/deployment.example.yaml
build/grae/grae_3dmot_demo models/grae_3dmot/deployment.example.yaml
```

示例仅包含公共 SDK 头文件并链接 `Perception::perception`，不链接私有对象。公共 API 测试也只通过这些接口执行跟踪；CUDA Runtime 仅用于无设备时返回 SKIP 的预检，不执行推理。未指定部署配置时新 CTest 明确 SKIP；显式提供无效配置、损坏 Engine 或执行失败返回 FAIL，绝不伪造 Affinity。

### 阶段 5 实测结果（2026-12-04）

开发基线为远程 `f235303`；Ubuntu x86_64、RTX 4090/SM89、CUDA 12.8.61、TensorRT 10.3.0.26，严格 C++ 警告开启，沿用已有 Engine：

| 检查 | 结果 |
|---|---|
| CPU/no-backend CTest | 11/11 PASS，含提交前回调返回错误/抛出 bad_alloc 后的状态与输出保持、同 Plan 重试 |
| GRAE-only CTest | 15/15 PASS，0 FAIL、0 SKIP，保留全部旧测试，新增 `grae_tracker_api` |
| Mock CTest | 13/13 PASS |
| 三模块联合 CTest | 22/22 PASS，0 FAIL、0 SKIP，含原检测器 GPU 测试 |
| Python 测试 | 26/26 PASS，包含 8 项架构边界及公共消费者隔离 |
| 独立 CPU Geometry/Features/Tracking，ASan+UBSan | 2/2 PASS，无 sanitizer 报错 |
| 真实公共 API 连续帧测试 | GPU 0 CTest、GPU 1 直接执行均 PASS；含真实工厂、坏配置/损坏 Engine 保留原实例、稀疏类别、Ego 输出/速度/ID、空帧/时序/容量错误、倾斜输出转换回滚及同时间戳重试、独立实例、Reset |
| 公共示例、安装后独立消费者 | 均 PASS，三帧保持 ID=1，Reset 成功；ldd 确认加载单独安装前缀的 libperception 与 TensorRT 10.3 |
| 安装组件隔离 | no-backend、显式接受的 Mock 包均拒绝 `COMPONENTS GRAE3DMOT`，符合预期 |
| SKIP/FAIL 分支 | 未配置部署 YAML 的公共 CTest 为 SKIP；无配置/隐藏 GPU 返回 77；显式缺失配置返回 FAIL/1，符合预期 |
| 原检测器完整 C++ 烟测 | 联合构建 BEVFusionDet 两帧 Infer 成功，CenterPoint 对已有点云 Infer 成功（空检测） |
| API、依赖与资产隔离 | 公共头文件、原检测器、Mock、原 Geometry/Features/Engine/Runtime、DEB 策略均无修改；无私有 GRAE 导出符号，无新增模型资产 |

安装后消费者首次链接因当前环境只配置了 TensorRT 8.6 路径、找不到 libnvinfer.so.10 而失败；按前述 LD_LIBRARY_PATH 命令指定 10.3 后，重新链接和真实执行均通过，无需修改打包策略。测试日志在忽略目录 `build/stage5-*.log`，检测器日志在 `test_outputs/grae-stage5-detector-regression-btoi4gzg/`。以上只验收接口与流程，不代表 MOT 精度或生产验收。

## 阶段 6：真实检测器链路

已在 examples 层通过原有公共 API 接入 CenterPointVoxel 与 BEVFusionDet，真实 PCD / LiDAR+Camera → Infer → GRAE Update → JSONL；不修改检测器或跟踪算法。两条链路均完成非空首帧和有历史的真实 TensorRT 推理。部署资产、类别命名声明、原始时间戳/场景来源、显式静止自车假设和逐帧结果见 [完整链路文档](DETECTION_TRACKING.md)。

## 本阶段之外

尚未验收真实移动自车及完整实车场景。未进行 MOT 指标、PyTorch/TensorRT 数值精度专项验证、性能优化、长时稳定性或 Orin 验证；没有进行 CUDA 致命设备故障注入。
