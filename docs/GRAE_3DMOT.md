# GRAE-3DMOT TensorRT Runtime

当前已实现私有 CPU Geometry/Features 和 C++ TensorRT Runtime，不实现完整 Tracker。启用 `PERCEPTION_ENABLE_GRAE_3DMOT=ON` 后，`LoadGRAETrackerConfig` 真实加载部署和模型配置；`CreateGRAETracker` 仍返回 `NotSupported`。关闭 GRAE 时保留原不可用行为，Mock 使用原有独立实现。所有公开头文件与 API 保持不变。

模型来源为 [GRAE-3DMOT 固定提交](https://github.com/altkddhfcjs/GRAE-3DMOT/tree/63def8bde5e199a4e77fdf4fab76a4b3511fe132)。仅消费已经构建的 TensorRT 10.3 FP16 mixed Engine，外部 IO 为 FP32；不导出 ONNX，不重建 Engine。

## 模块职责

- `config.hpp/.cpp`：检查模型 schema、固定类别顺序、128 维特征、N/M Profile、Engine 文件以及部署配置；相对路径从所属 YAML 文件目录解析，失败保留原对象。公共 `object_classes` 为独立类别表，Geometry 按名称映射业务 ID，不直接作为 one-hot 索引。
- `geometry.hpp/.cpp`：SDK Ego 检测到固定参考系、完整四元数、WLH 尺寸、可选速度、类别映射与来源索引；提供逆变换及严格 upright 导出辅助函数。
- `features.hpp/.cpp`：纯 CPU 特征构建和 `PrepareInputs`，消费外部历史快照，不维护轨迹状态，不调用 Engine。
- `engine.hpp/.cpp`：GRAE 专属 TensorRT 10 name-based adapter；检查真实 Engine 的精确端口数量、名称、方向、FP32 dtype、device/linear 格式、动态维度声明和唯一 Profile 的 MIN/OPT/MAX。检查 Context 推导出的输出 Shape，然后执行 `enqueueV3`。
- `runtime.hpp/.cpp`：每实例持有设备、单 CUDA Stream、两个 Engine/Context 和可复用设备 Buffer，提供私有 Spatial、Temporal、Cascade 入口。级联使用拥有存储的 Host 中间结果，按同一 Stream 同步传递；成功输出拥有自身存储，失败保留旧结果。校验失败可重试，CUDA/推理失败后需重建实例。仅支持同实例串行调用。
- `tools/grae_3dmot_module_probe.cpp`：链接同一 Runtime Object Library，真实执行 C++ 推理；不调用 trtexec 或 Python。私有符号不导出，未新增 SDK API。
- `cmake/GpuRuntimeDependencies.cmake`：CUDA Runtime、TensorRT nvinfer 和 yaml-cpp；检测器的 CUDA kernel、libspconv、Protobuf、插件依赖仍在 `GpuDependencies.cmake` 中。

Spatial 端口为 `coordinate_info [N,18]`、`spatial_info [N,N,19]`、`spatial_dist [N,N]` → `instance_feature [N,128]`。

Temporal 为 `instance_feature [N,128]`、`temporal_info [N,M,12]`、**`temporal_dist [M,N]`**、`tracked_feature [M,128]` → `motion_feature [N,128]`、**`affinity_logits [N,M]`**。Logits 不做 Sigmoid 或匹配。

模型配置声明范围 N=1/64/128、M=1/48/256，创建时与真实 Engine Profile 比较。运行时拒绝越界、错误 Shape/元素数和非有限输入，不截断。内部 Tensor 的 Shape 必须完整，包括零维轴；`N=0` 时返回 `[0,128]` 特征与 `[0,M]` affinity；`M=0,N>0` 时仅运行 Spatial，motion 等于 instance，affinity 为 `[N,0]`。直接调用 Temporal 且 M=0 时拷贝输入 instance。空输入不会提交给 TensorRT。

## 资产与构建（SmartCudaa 同样适用）

从仓库根目录执行。Engine、checkpoint、ONNX 和 reference 不进入 Git。下面的 `assets` 目录已被忽略，软链接仅建立一次，不覆盖已有文件。

```bash
export GRAE_ASSETS="$HOME/workspace/openmmlab/grae-deploy/artifacts"
export TRT_ROOT="$HOME/TensorRT-10.3.0.26/targets/x86_64-linux-gnu"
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

## 本阶段之外

不实现运动预测、速度估算、Sigmoid/关联分数融合、LAPJV、Track Manager、ID 或历史 Feature 更新/管理，不实现 `ITracker::Update` 或检测器到 Tracker 的链路。未进行 PyTorch/TensorRT 数值精度专项验证、性能优化、长时稳定性或 Orin 验证。
