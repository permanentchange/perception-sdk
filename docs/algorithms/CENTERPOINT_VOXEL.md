# CenterPoint-Voxel：迁移、模型契约与验收

状态：0.2.0 **源码候选**。CPU测试已通过，用户x86 RTX 4090（CUDA 12.8 / TRT 10.3）完整GPU构建及合成算子测试已通过；v8.0真实模型烟测、实采帧Host/Device和同次Head对照及100帧原生PCD复验已通过；Orin NX Super（CUDA 12.6 / TRT 10.3）ARM64完整构建、动态依赖及合成GPU单测5/5、本机Engine和v8.0真实模型3帧原生PCD烟测通过，三样本稳态A/B Host P50较旧feat/jetpack6增加2.27~2.70%，尚未建立独立分段计时证据；test1/test3真实同次Head对照通过；120条重复输出的严格对照超限仅Yaw（最大约0.096度，根因待定位）；test1同次真实候选重放解释旧7/新8框；独立精度、长时稳定性和双平台验收尚未完成。源代码接通不等于真实链路验收完成。

## 1. 来源与实际改编范围

来源固定为 `permanentchange/lidar-inference-tool` 提交 `9e7d2f759f05c182f9bb85749957b8b957a72cad`。
- `third_party/voxelize/voxelization_kernel.cu`：改编hash、scatter、reduce-mean及BZYX索引。
- `src/pillar_runtime.cpp` / `pillar_postprocess.cu`：解码、Top-K、分组筛选语义。
- `src/trt_engine.cpp`：稀疏稠密输出到Head的形状检查与NCDHW→NCHW折叠。

不复制旧C API、Pillar分支、旧输出缓冲区协议或旧打包工程，不链接libinference.so。NMS改为CPU double精度多边形裁剪/候选筛选，便于小规模候选属性保持与验证；这不是已证明与旧GPU NMS逐位等价的实现，也未证明性能无回退。保留对应版权与MIT声明，见third_party目录。

## 2. 调用与运行链路

`CreateCenterPointVoxel` 创建独立 `ILidarDetector`。仅接受一份已补偿Ego点云，输出DetectionResult；不需要相机或位姿输入，不维护跨帧目标状态。

字段验证/重排 → CUDA体素化 → libspconv FP16稀疏编码 → TensorRT Head → GPU候选解码/排序 → CPU分组NMS/映射 → Ego输出。

模型使用平移+Yaw的静态model_to_ego；输入做逆变换，输出中心、朝向和有效物理速度变回Ego。当前后端不近似处理Roll/Pitch安装差异，不可通过改frame_id冒充坐标转换。

每个实例拥有Stream、Context及GPU工作区。Host/Pinned输入按布局直接传输或在复用Host缓冲区整理；同设备CudaDevice按布局直接使用或GPU重排，不通过CPU往返实现GPU输入。跨设备输入拒绝，借用输入必须由调用方预先同步。

工作区按配置分配复用。候选与最终输出按帧持有，数量较小；未建设内存池。GPU返回前同步本实例Stream；不可恢复设备故障除外，详见API_SPEC。

## 3. manifest schema 1

加载函数读取部署YAML，字段为model_config_path、device_id、ego_frame_id、可选最终score_threshold。manifest固定 `schema_version:1`、`kind:centerpoint_voxel`，包含model/runtime/postprocess。未知/重复键、错误数组长度、类别或容量冲突明确报错。

旧导出候选样例在 `models/centerpoint_voxel/model.example.yaml`；实际 v8.0 烟测参数固化为 `models/centerpoint_voxel/model.v8.example.yaml`，其中使用显式 reg_N/height_N/dim_N/rot_N/vel_N/hm_N。两个配置不能混用。**必须核对训练与导出信息、Ego 与速度语义，不能直接视作模型真值**。v8.0 导出目录可直接使用 `tools/convert_centerpoint_model.py` 一次转换为独立模型包，不依赖原应用；模型包准备及真实安装消费见 [BUILD_AND_RUN](../BUILD_AND_RUN.md)。

### model

| 字段 | 含义 |
|---|---|
| sparse_onnx / head_engine | 相对manifest目录的文件或绝对路径 |
| head_input / head_input_shape | 精确输入Tensor名；动态输入才需提供正整数形状 |
| features | 有序 `{name, default?}`，前三个固定x/y/z；缺失XYZ不可补默认 |
| range / post_range | 模型系空间范围；体素化上界开区间，解码post_range边界闭区间，明确保留旧语义 |
| voxel_size / sparse_shape | XYZ分辨率、ZYX稀疏网格，索引为[batch=0,z,y,x] |
| model_to_ego | [tx,ty,tz,yaw]，单位m/rad；不可隐式猜训练坐标 |
| stride / log_dimensions | Head空间步长，尺寸是否exp解码 |
| has_velocity / velocity_semantics | 是否有速度通道；unavailable或physical_model_xy |
| model_labels / public_classes / label_mapping | 模型全局类别、公共ID/名称、逐模型类别映射或null |
| tasks | 每Task的global labels与六个Tensor名，顺序reg/height/dim/rot/vel/hm |

Head契约：一个设备FP16线性输入，batch=1，NCHW或NCDHW；输出设备FP32线性NCHW。通道依次2/1/3/2/2/类别数（无速度则vel为空名且不声明对应Tensor）。rot为sin/cos；仅支持此明确布局，不隐式猜导出版本。输出空间尺寸按range/voxel/stride检查。

稀疏输出若为[N,C,D,H,W]而Head要求[N,C*D,H,W]，只折叠相邻C/D，不重新排列数据；检查dtype、字节数与形状。所有Tensor名显式提供，不悄悄选择第一个不匹配输出。样例outN顺序取自源代码的MMDetection3D导出映射，不保证你的其他导出图同名。

### runtime

max_points、max_voxels、max_points_per_voxel、topk、decode_threshold、topk_policy。

- 超过输入点数/体素容量明确拒绝，不再静默截断体素。
- 每体素最多保留max_points_per_voxel个到达点；继承atomic arrival选择，饱和时未保证确定性/与训练采样同序。
- 非有限或任一特征绝对值超过65504的点被过滤，以避免FP16非有限特征；真实强度/特征编码必须核验。
- 体素特征为保留点的均值FP16，所有点被过滤/无体素时返回成功空检测。
- `heatmap_then_filter`：热图Top-K后几何过滤；`filter_then_topk`：先有效几何过滤再Top-K。
- 两种策略显式配置。旧CPU调试路径与GPU正常路径不一致，不能默默替用户判断训练语义。样例选择后者以对照旧正常GPU路径，仍需Golden Data确认。
- 同分按Task/Class/Spatial来源序号稳定排序；CPU与GPU共享单候选数学代码。

### postprocess

nms选择iou_bev、iou_min_bev或circle。前二者阈值为比率，circle阈值为**平方距离m²**且等于阈值也抑制。groups以模型global ID划分，每类恰好属于一个组；pre_max/post_max均正。class_thresholds按model_labels顺序，final_threshold为最终阈值。

执行顺序：解码/Top-K → 逐类分数 → 分组排序/pre_max → 可选self_box过滤及NMS/post_max → 全部候选排序 → 最终阈值 → 公共类别映射 → Ego转换。self_box与self_threshold配对，框在模型系，circle不支持self_box。映射前后顺序不可交换而不记录差异。

候选携带框、分数、源索引、类别、速度和速度有效性；排序/NMS保持完整属性。无效速度不伪造0，未知速度语义不对外发布。样例has_velocity=true但velocity_semantics=unavailable，因训练物理语义未提供。此状态不满足需要速度的真实GRAE接入条件。

## 4. 与旧实现的有意差异

| 差异 | 原因/验证 |
|---|---|
| 一个明确GPU解码路径，CPU参考仅测试 | 调试采集不切换算法 |
| Top-K顺序显式；同分稳定 | 原CPU/GPU分歧由模型契约决定 |
| 保留速度及有效性 | 旧7维输出丢弃速度 |
| 点数/体素容量拒绝，不静默截断 | 避免输出不可解释 |
| 非有限和FP16越界点过滤，拒绝零方向向量 | 明确无效值处理，需参考确认 |
| CPU多边形NMS | 保持候选属性、可单测；组内始终分数降序（旧ApplyPreMaxsize在未超过pre_max时保留task顺序）；精度/阶段性能仍待对照 |
| 严格manifest、显式字段/坐标/Tensor名 | 不沿用模糊默认值或重复配置体系 |
| 真正的CudaDevice入口 | 不把GPU地址交给CPU memcpy |
| 不使用abort宏、显式设备/错误 | SDK不主动结束宿主；第三方二进制内部行为仍未知 |

Orin test1出现旧7框/新8框：旧低分bi .741674、新两个ped .970632/.919353，三框IoMin分别约.885/1/0。旧GPU候选按task拼接，未超过pre_max时ApplyPreMaxsize不排序，NMS按输入顺序抑制；新版始终分数优先。已用日志中不同前向的三个最终框构造Core回归fixture，复现排序导致取舍差异并验证新策略对输入排列不敏感。后续用户上传同次真实Head的24个CPU/GPU候选，分类阈值后11个。独立离线多边形IoMin重放仅切换排序，两份候选均复现旧7/新8框，分别匹配实际输出；关键候选ordinal 948/5747/5748，IoMin 0.885164/1/0。此证据解释该样本排序语义差异，但未运行旧CUDA NMS的同Head对照，也没有标注真值，不能认定新版精度更好。暂不恢复旧task优先行为，不修改阈值。

已与参考源码对齐的结构不等于已验证权重行为。需要记录每个差异的实际影响，不追求复现旧错误。

## 5. 工具与测试

CPU层：字段/容量/坐标、候选解码、两种Top-K、NMS、自车过滤、映射、速度、形状折叠、Mock状态和安装消费。

GPU层（用户x86 RTX 4090与Orin NX Super均已通过）：
```sh
./build-gpu/centerpoint_gpu_test
```
合成体素均值/索引、容量拒绝、GPU字段重排、CPU/GPU解码比较。不含实际模型。没有可用GPU返回77，不得记为GPU通过。

同次真实网络Head对照（用户 x86 实采样本及 Orin test1/test3 均已通过）：
```sh
./build-gpu/centerpoint_reference model.yaml model_ordered_ego.bin dumps
```
输入通道必须与manifest features完全同序Float32；工具不猜布局，设备0。保存每Task各输出f32和layout.txt、cpu.tsv/gpu.tsv，然后比较同一份Head的两种实现。若无有效体素返回77。**同次Head对照不是独立训练参考验证**；shared math也可能共同存在错误。

公共API与Host/Device：
```sh
./build-gpu/centerpoint_voxel_demo deployment.yaml points.bin \
  x,y,z,intensity,has_intensity --verify-inputs --warmup 3 --iterations 20
bash tools/run_hardware_checks.sh build-gpu deployment.yaml points.bin \
  x,y,z,intensity,has_intensity hardware-report
```
demo输出JSON和初始化/延迟分布，销毁实例后读取结果以检查所有权。Host/Device比较默认1e-3绝对+相对误差只用于技术烟测，不是项目最终精度标准；饱和采样、边界阈值和数值差异可能导致失败，需要调查，不能直接放宽掩盖问题。硬件脚本遇到skip/错误会停止，不将skip当验收成功。Yaw按2pi周期计算绝对差，仍为1e-3 rad。--verify-inputs 失败时输出实际参与比较的Host/Device JSON至stderr并非零退出。

独立诊断模式（非性能测量）：
```sh
./build-gpu/centerpoint_voxel_demo deployment.yaml points.bin \
  x,y,z,intensity,has_intensity --warmup 20 --diagnose-inputs 10 > repeats.jsonl 2> repeats.log
```
同一实例分别预热两种输入，然后交替调用顺序记录每组Host/Device最终检测；stdout逐行带trial/input/result的JSON，stderr报告相邻同类型及同轮跨类型严格比较失败次数。任一不匹配返回1，仍保留全部成功推理输出；SDK推理报错则立即停止。诊断使用原有匹配规则和容差，不保证确定性，也不是性能计时。若同类型重复也失败，不足以断言输入路径故障；仍需定位体素/SCN/Head/NMS差异。

原始PCD读取不在核心SDK。保留原BIN demo，另提供 `centerpoint_pcd_batch`（正式后端/无后端构建均可编译，无后端不能推理）：

```sh
./build-gpu/centerpoint_pcd_batch deployment.yaml cloud.pcd --assume-ego --warmup 3
./build-gpu/centerpoint_pcd_batch deployment.yaml pcd_directory --assume-ego --timestamp-from-stem --warmup 3 > results.jsonl 2> metrics.log
```

工具仅支持 scalar XYZ Float32、可选 intensity/has_intensity Float32或UInt8、ASCII及little-endian非压缩Binary，按字段名转换为XYZIH Float32；XYZ补0/0、XYZI补flag=1，不归一化强度。拒绝其他字段、compressed、重复/错误字段或数据长度。工具有200万点分配上限，模型容量另行检查。目录非递归只读小写.pcd；默认文件名字典序，显式timestamp-from-stem时将纯数字文件名解释为ns并按数值排序，拒绝重复/溢出；不默认推断时钟。--assume-ego是调用方声明，工具不做外参/去畸变。仅初始化一次，每帧一次测量，首帧预热；JSONL包含文件名、时间戳、点数、结果、读盘/Infer耗时，stderr汇总P50/P95/P99。遇失败写error记录（若已开始某帧）并非零退出，不继续不可靠实例。原BIN工具保持兼容。新增PCD单元测试覆盖输入格式与错误拒绝；用户x86实际100帧运行100/100成功，53帧非空，累计146个检测；Orin三帧原生PCD均成功非空、累计25个检测；test1 真实同次候选的 NMS 排序差异已解释；更大共同数据集仍待对照，详见VALIDATION。

离线对照工具 `tools/compare_detections.py` 使用 Python 3 标准库，兼容旧infer_debug_tool的sequence_detections.jsonl与新centerpoint_pcd_batch结果；按相同文件名及可选整数ns时间戳校验帧集合，拒绝重复/失败/非法框；按同一公共类别、旋转BEV IoU和3D中心距离门槛最大基数一对一匹配。输出每帧匹配/未匹配索引、几何/分数最大误差，不比较速度，不自动认定精度通过；不引入Python运行时依赖到SDK。用法见BUILD_AND_RUN。

## 6. 资产基线与未验证项

源仓库中的git blob（不是文件SHA256）：
- centerpoint.scn.onnx：78653bf3f913572be89cdd01d483adf75f03a679
- rpn_centerhead.onnx：0835af30ee53d01c6028421daf5bb65aedd4e3c9
- model.yaml：8de8fc060fefc424e207bca32a13fd1edc0407e4

没有把这些源仓库的模型/二进制上传到SDK；上述旧blob不是实测v8资产的SHA256，实测v8结果及已取得的校验值见VALIDATION。实际验收应保存独立SHA256、训练/导出版本、GPU/驱动/CUDA/TRT/JetPack、libspconv分发、功耗/温度、输入及参考输出。

尚需：真实模型字段与坐标、has_intensity含义、速度物理语义、尺寸编码、正确Top-K、类别映射与GRAE语义、饱和采样影响、CPU NMS精度/性能、cuda故障/并发及长时间资源行为、双平台共同数据集和实际安装消费。正式生产冻结/发布/DEB必须等这些验收，不由CPU测试代替。

## 7. 架构试点结论（阶段性）

ILidarDetector只依赖既有点云与Detection类型，无需泛化FrameBundle。无旧ABI桥接，无通用Backend/Graph/插件。实际复用的是候选属性、模型契约和实例资源语义；GPU执行独立成CenterPoint私有实现。后续BEVFusion接入时才决定进一步提取哪些组件。

现阶段接口已在CPU Mock/消费者、x86真实v8.0单帧Host/Device及100帧原生PCD、Orin真实v8.0三帧原生PCD烟测中使用；不能确认整个GPU架构或双平台精度已验收。若真实模型证据表明接口不足，再最小修改，不提前加入三维目标四元数或通用配置系统。
