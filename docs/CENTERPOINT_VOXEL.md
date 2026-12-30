# CenterPointVoxel：使用与模型契约

真实后端接受单帧 Ego 点云，返回 DetectionResult；不输出轨迹或 Occupancy。构建和发布验证见 [构建](BUILD_AND_RUN.md) 与 [验证状态](VALIDATION.md)。

## 执行链路

字段验证/重排 → CUDA 体素化 → libspconv FP16 稀疏编码 → TensorRT Head → GPU 候选解码/排序 → CPU 分组 NMS/类别映射 → Ego 输出。

模型到 Ego 的静态变换仅支持平移与 Yaw。输入做逆变换，输出中心、朝向和有效物理速度变回 Ego；不近似处理 Roll/Pitch。Host/HostPinned 按布局直接传输或整理，CudaDevice 按布局直接访问或 GPU 重排，不经 CPU 往返。跨设备输入拒绝。

实例独立持有 Stream、Context 和工作区，容量按配置分配复用；正常或可恢复返回前同步。公共错误与所有权遵循 [API 规范](API_SPEC.md)。

## Manifest schema 1

部署 YAML：model_config_path、device_id、ego_frame_id、可选最终 score_threshold。模型 manifest 固定 schema_version: 1、kind: centerpoint_voxel，包含 model/runtime/postprocess。未知或重复键、错误数组长度、类别与容量冲突拒绝。

[deployment.example.yaml](../models/centerpoint_voxel/deployment.example.yaml) 默认指向 [model.v8.example.yaml](../models/centerpoint_voxel/model.v8.example.yaml)（v8.0 语义端口）。[model.example.yaml](../models/centerpoint_voxel/model.example.yaml) 为另一编号端口/网格布局的配置示例，不能与 v8.0 资产混用。模板不含权重；实际使用推荐由下述 v8.0 转换器生成所需 YAML。

### model

| 字段 | 约定 |
|---|---|
| sparse_onnx / head_engine | 相对 manifest 目录或绝对路径 |
| head_input / head_input_shape | 精确输入 Tensor 名；动态输入提供正整数形状 |
| features | 有序 {name, default?}；前三项 x/y/z，不允许补默认 XYZ |
| range / post_range | 模型系 [xmin,ymin,zmin,xmax,ymax,zmax]（m）；体素化上界开区间，post_range 闭区间 |
| voxel_size / sparse_shape | XYZ 分辨率、ZYX 网格；稀疏索引 [batch=0,z,y,x] |
| model_to_ego | [tx,ty,tz,yaw]，m/rad |
| stride / log_dimensions | Head 步长、是否 exp 解码尺寸 |
| has_velocity / velocity_semantics | 速度通道存在性；unavailable 或 physical_model_xy |
| model_labels / public_classes / label_mapping | 模型全局类、公共 ID/名称、逐类映射或 null |
| tasks | 每 Task 全局标签和 reg/height/dim/rot/vel/hm Tensor 名 |

Head 输入为设备 FP16 线性 NCHW/NCDHW（batch=1），输出为设备 FP32 线性 NCHW。通道依次为 2/1/3/2/2/类别数，rot 为 sin/cos；无速度时 vel 名为空且不声明其 Tensor。输出空间尺寸按 range/voxel/stride 检查。稀疏 [N,C,D,H,W] 到 Head [N,C*D,H,W] 仅折叠相邻 C/D，不重排；检查 dtype、形状和字节数。

v8.0 实测 Head 为 FP16 [1,256,40,60] 输入及 36 个 FP32 输出，Tensor 名 reg_N/height_N/dim_N/rot_N/vel_N/hm_N。其他导出不猜名字或布局。

### runtime

| 字段 | 含义 |
|---|---|
| max_points / max_voxels | 输入及体素容量，超限拒绝 |
| max_points_per_voxel | 每体素最多保留的到达点数 |
| topk / decode_threshold | 候选数量和解码分数门槛 |
| topk_policy | heatmap_then_filter 或 filter_then_topk |

非有限或任一特征绝对值超过 65504 的点过滤。体素特征为保留点的均值 FP16；无有效体素返回成功空检测。atomic arrival 采样及浮点累加不保证完全确定性。

heatmap_then_filter 先热图 Top-K 再过滤几何；filter_then_topk 先过滤再选 Top-K，v8.0 示例使用后者。正确策略需训练参考验证。同分按 Task/Class/Spatial 来源序号稳定排序，CPU 与 GPU 共用单候选解码数学。

### postprocess

nms 支持 iou_bev、iou_min_bev、circle；前两者阈值为比率，circle 为平方距离 m²（等于阈值也抑制）。groups 以模型全局 ID 划分，每类恰属一个组，pre_max/post_max 为正。class_thresholds 按 model_labels 排列。self_box 与 self_threshold 配对，框在模型系，circle 不支持 self_box。

顺序：解码/Top-K → 逐类分数 → 分组分数排序/pre_max → 可选自车过滤及 NMS/post_max → 全部候选排序 → final_threshold → 公共类别映射 → Ego 转换。

NMS 始终优先高分；同分按来源序号。映射 null 的类不输出，但可按配置参与映射前 NMS。候选排序与抑制保留完整框、分数、类别、来源索引和可选速度。无效速度不伪造 0。v8.0 has_velocity=true、velocity_semantics=unavailable；未确认物理语义前不对外发布速度。

严格一致性需使用实际模型参考、目标平台和数据集单独验证；可运行或单次检测数量不能代替数值验收。状态见 [VALIDATION](VALIDATION.md)。

## 诊断工具

以下 BUILD_DIR 指实际真实构建目录，运行前配置对应依赖；不要让已安装旧 SDK 优先加载。

| 工具 | 用途 |
|---|---|
| centerpoint_gpu_test | 合成体素、容量、重排、CPU/GPU 解码测试；无 GPU 返回 77 |
| centerpoint_reference | 同一次真实 Head 的 CPU/GPU 候选解码对照 |
| centerpoint_voxel_demo | BIN 输入、Host/Device、计时与重复结果诊断 |
| centerpoint_pcd_batch | 原生 PCD 单帧/批量烟测 |
| tools/compare_detections.py | 离线逐帧匹配与几何/分数差异 |

~~~bash
"$BUILD_DIR/centerpoint_reference" model.yaml model_ordered_ego.bin dumps

"$BUILD_DIR/centerpoint_voxel_demo" deployment.yaml points.bin \
    x,y,z,intensity,has_intensity --verify-inputs --warmup 3 --iterations 20

"$BUILD_DIR/centerpoint_voxel_demo" deployment.yaml points.bin \
    x,y,z,intensity,has_intensity --warmup 20 --diagnose-inputs 20 \
    > repeats.jsonl 2> repeats.log

bash tools/centerpoint_voxel/run_hardware_checks.sh "$BUILD_DIR" deployment.yaml points.bin \
    x,y,z,intensity,has_intensity hardware-report
~~~

reference 输入为 manifest features 同序的 Float32 Ego BIN，逻辑设备 0；保存 Head f32、layout.txt、cpu.tsv/gpu.tsv，同 Head 1e-4 绝对+相对容差，空体素返回 77。不是独立训练参考验证。

demo 支持 `--device-input`，`--verify-inputs` 比较 Host/Device，1e-3 绝对+相对容差，Yaw 周期绝对差 1e-3 rad；不匹配返回失败。`--diagnose-inputs N` 交替记录每轮 Host/Device JSON，保留全部成功结果并统计相邻同类型、同轮跨类型差异，出现不匹配返回 1；不用于性能计时。GPU skip 或严格比较失败不算通过。

PCD 读取位于示例层，支持标量 XYZ Float32 及可选 intensity/has_intensity Float32/UInt8；工具分配上限 200 万点，模型容量另查。真实输入和离线回归参见下方使用示例、[Benchmark](BENCHMARK.md) 与 [构建指南](BUILD_AND_RUN.md)。

## 使用

按 [构建指南](BUILD_AND_RUN.md) 安装 SDK。v8.0 源包包含 centerpoint.scn.onnx、rpn_centerhead.onnx 和原 model.yaml；在目标机生成独立部署包：

~~~bash
python3 -B tools/centerpoint_voxel/convert_centerpoint_model.py \
  /path/to/v8_export /path/to/new_model_package \
  --assume-ego --trtexec /usr/src/tensorrt/bin/trtexec
~~~

仅确认模型系等于 Ego 时使用 --assume-ego，否则显式 --model-to-ego X Y Z YAW。转换工具保留 ONNX、重建 Head Engine、生成 model.yaml/deployment.yaml；不支持任意导出布局，也不修改源资产。部署配置 model_config_path 指向 manifest。模板在 models/centerpoint_voxel/，不包含权重。

~~~bash
BUILD_DIR=/absolute/path/to/build-directory
MODEL_DIR=/path/to/centerpoint_model
"$BUILD_DIR/centerpoint_pcd_batch" "$MODEL_DIR/deployment.yaml" /path/to/ego.pcd --assume-ego --warmup 3
~~~

`--assume-ego` 是对已经在 Ego 坐标系中的输入作显式声明，不执行坐标变换。PCD 支持 ASCII/小端非压缩 Binary Float32 XYZ 和可选 intensity/has_intensity；BIN 示例使用连续 Float32 XYZIH（每点 20 字节）。

~~~cpp
#include <perception/centerpoint_voxel.hpp>
perception::CenterPointVoxelConfig config;
auto status = perception::LoadCenterPointVoxelConfig("deployment.yaml", config);
std::unique_ptr<perception::ILidarDetector> detector;
if (status.ok()) status = perception::CreateCenterPointVoxel(config, detector);
perception::DetectionResult output;
if (status.ok()) status = detector->Infer(cloud, output); // cloud: 已准备的 PointCloudView
~~~

独立工程使用 `find_package(Perception 0.4.0 EXACT CONFIG REQUIRED COMPONENTS CenterPointVoxel)`，链接 `Perception::perception`，完整示例在 `examples/minimal_centerpoint/`。输入借用、结果拥有，失败不覆盖旧结果，检测类别通过 `object_classes()` 查询。原始 Recording 可直接通过 `benchmark_centerpoint_voxel.py DEPLOYMENT --nus-root RECORDING` 执行，无需传感器文件准备；默认按时间完整测量一次。保存结果可用 `visualize_centerpoint_voxel.py RUN --mp4 --rate 1` 绘制，见 [Benchmark](BENCHMARK.md)。长序列与参考对照可用 `tools/centerpoint_voxel/benchmark_centerpoint_voxel.py`、`tools/compare_detections.py`。
