# 验证状态（源码版本 0.3.0，尚非正式发布验收）

这里是当前验证范围的主要索引。使用和契约分别见 [构建](BUILD_AND_RUN.md)、[API](API_SPEC.md)、[数据](DATA_SPEC.md) 和各算法文档；不在每份使用文档重复维护测试计数。

## 2026-12-11：BEVFusionDet V2-only 工作区验证

本节对应已实施的 V2 改动；SDK 产品版本仍为 0.3.0。新 SDK 只接受源格式 2 和部署格式 2（含实际 Float32 frustum_axes）；下文的 V1 模型/Orin/安装历史不作为新版本的验收证据。公开 API/ABI 不变，旧资产未改写。环境为 x86_64、GCC 11、RTX 4090 SM89、CUDA 12.8、TensorRT 10.3.0.26、仓库 x86 libspconv。

| 项目 | 本次结果与范围 |
| --- | --- |
| BEV-only CTest | PASS，24/24；包括非默认 CPU/CUDA 参数、实际 ONNX 拓扑/容量门禁、PNG、状态事务；6 项标记 GPU |
| SDK Python discovery | PASS，34/34；V1 拒绝、缺轴/非法规格、连接/布局/路径、两条构建器元数据、转换和准备工具。构建器单元测试模拟 Engine，不代替真实 GPU 构建 |
| CPU/no-backend 隔离 | PASS，18/18；配置禁用 CUDAToolkit/Protobuf/Python 查找，CPU Spec/ops 目标仍可独立编译；YAML/PNG 仅用于独立配置/读取器测试 |
| BEV 生产构建/安装 | PASS，BUILD_TESTING=OFF、PERCEPTION_BUILD_EXAMPLES=OFF，并禁用 Python/JPEG/PNG 查找；无 probe/test/Python 目标，正式 SDK 无 libpng/libjpeg 依赖 |
| 新安装的公共消费者 | PASS，独立 CMake 解析已安装 BEVFusionDet 组件；minimal 单次及 streaming 重复同一原始帧共 4 次 Infer，succeeded=4/dropped=0/recreated=0；ldd 确认加载新安装前缀。需要所选 TensorRT/CUDA 库搜索路径；不是 DEB/长时/多场景验收 |
| 导出侧 | PASS，34 项单元测试；真实训练模型与非默认回归夹具均导出新 V2；原模型独立 ONNX Runtime 验证状态包含原始推理重复性限制 |
| 原训练模型 FP32 | 三个 Engine 的 built/loaded/executed PASS；两 case 固定输入模块、预处理、离散 Geometry/Pool、Query 选择器及 Decode 检查 PASS。**严格整链 FAIL**：两帧各替换 1 个 Query 候选；仅替换 libspconv LiDAR BEV 的对照复现同一候选替换 |
| 原训练模型普通混合 FP16 | built/loaded/executed PASS；多个稠密模块未过既有严格门槛，严格整链 FAIL。未放宽误差或候选集合要求 |
| 非默认完整模型 FP32 | PASS；N=2、C=3、Q=7、XYZ=640×320×40、图像 128×192、不同 mean/std/crop/max_points/max_voxels；正常/禁用 case 固定模块及严格原始输入整链通过。为确定性裁剪权重形成的非训练测试模型，不作检测精度声明 |
| Orin、DEB、长时性能/mAP | NOT RUN；x86 构建和两帧无 GT 测试不能代替这些结果 |

本机证据：`/tmp/sdk_v2_ctest_all.log`、`/tmp/sdk_v2_cpu_final_ctest.log`、`/tmp/sdk_v2_python_all.log`、`/tmp/sdk_v2_production_final.log`、`/tmp/sdk_v2_installed_{minimal,stream}_run.log`；真实数值报告位于 `/tmp/bevfusion_sdk_v2_runtime_fp32_20261211/validation-report.json`、`/tmp/bevfusion_sdk_v2_runtime_fp16_20261211/validation-report.json` 和 `/tmp/bevfusion_sdk_v2_runtime_alternate_20261211/validation-report.json`。资产和日志均不提交。完整修改索引与后续计划见同级训练仓库的 `projects/BEVFusion/tools/bevfusion_export/README-for-perception-sdk.md`。

原模型的严格失败仍待专项定位稀疏 FP16 误差传播与精度策略；不得把高分目标较小误差、模块通过或非默认夹具通过扩大成原模型整链数值等价。

## 2026-12-04 工程回归（BEV 为历史 V1 基线）

验证日期：2026-12-04。可执行源码提交 **`ac3bd32903def777b5774a8e47060987e6fe2ce7`**，继承第一批 `04d7f89` 的全部契约修复；后续文档/导航提交不改变该源码。实际二进制还应通过 `perception-sdk-version --version` 核对提交和 dirty 状态，不把旧目录的产物当作新包。

环境：Ubuntu 22.04 x86_64、GCC 11.4、RTX 4090 / SM89、CUDA 12.8.61、TensorRT 10.3.0.26。C++ Release 构建启用严格警告。下列 PASS 是本次执行，不沿用历史记录。

| 项目 | 本次结果与范围 |
|---|---|
| CPU/no-backend | PASS，17/17 CTest；BEV contract/ops/reference 共用一个 CPU ops 目标，无 GPU 执行依赖 |
| Mock | PASS，19/19 CTest；无真实后端链接或自动回退 |
| CenterPoint-only | PASS，18/18 CTest，包含原 GPU 算子 |
| BEVFusionDet-only | PASS，21/21 CTest，保留输入/输出/Shape 契约和 CPU/GPU 比较 |
| GRAE-only | PASS，22/22 CTest；Runtime/Geometry/连续跟踪/公共 API、负业务 ID、Profile 容量与事务回滚均保留 |
| 三模块联合 | PASS，29/29 CTest，含两条真实检测跟踪链路；0 FAIL、0 SKIP |
| Python discovery | PASS，29/29；架构检查 8→9，改用传递依赖与实际 CMake 目标；删除的一项读取器字段字符串检查由 C++ 行为测试替代，因此总数不变 |
| 其他离线工具测试 | PASS，17/17：TensorRT 工具 5、结果比较 4、CenterPoint 转换 4、DEB 依赖 4；使用模拟构建器，不重新构建真实 Engine |
| 纯 CPU 隔离构建 | PASS，禁用 CUDAToolkit/Protobuf/Python 查找仍编译并运行 CPU 测试；禁用 Eigen 的反向配置明确报告三项 BEV CPU 测试未构建 |
| 安装消费者 | PASS，CPU/Mock/GRAE-only/联合四种普通安装包；12 组组件检查中 4 组可用、8 组缺失按预期拒绝 |
| 安装后真实公共示例 | PASS，minimal CenterPoint、GRAE demo、BEV minimal/streaming；BEV 独立复制示例源码构建，ldd 核对加载自被测安装前缀，streaming 两轮共 6 帧、序号 0..5、无丢帧/重建 |
| 旧 BEV Demo 兼容 | PASS，单帧重复 Infer、Batch、Benchmark 的 1 次 warmup/2 次迭代（含 Profiling）；只验证调用与格式，不作性能结论 |
| 读取器/JSON 行为 | PASS，独立/旧格式时间戳、RGB/XYZIH、禁用相机、相对路径、借用生命周期、JSON 转义、字段顺序及 Batch 的非有限值→null 策略；实际 Demo 保留 phase/warmup/repeat/summary 和 input_read 错误记录，拒绝超同步范围的采集时间 |
| 公共接口 CPU 编译 | PASS，仅使用安装后的公共头文件编译 GRAE、两条组合示例、BEV minimal/streaming 和读取器；不代表真实推理 |
| 本地 Clang / GitHub 新 CI | NOT RUN：本机没有 clang++；workflow 保留 GCC/Clang 严格警告矩阵，增加 Eigen、CPU 测试注册检查和公共示例编译，未推送触发远程 CI |

CTest 数量变化来自两个新增示例行为测试，以及把已有 BEV ops/reference 加入非 BEV 的 CPU 测试构建；未删除第一批契约测试或降低数值比较标准。未发现遗留 FAIL。显式负向场景按预期报错属于 PASS；缺少模型/GPU 时的既有 SKIP 规则不改。

### 生产与开发构建隔离

独立目录实际配置、编译并安装 `BUILD_TESTING=OFF, PERCEPTION_BUILD_EXAMPLES=OFF`：

| 构建 | 实际必要目标 |
|---|---|
| no-backend | perception、perception_profiling、perception_sdk_version（3 个） |
| GRAE-only | 上述 3 个 + grae_3dmot_cpu、grae_3dmot_backend（5 个） |
| 联合 | 上述 5 个 + centerpoint_core/backend、bevfusion_det_ops/backend/image_preprocess/voxelization、perception_cuda_ops、perception_spconv_parser（13 个） |

全部 PASS，无 probe/reference、测试或示例目标。关闭 Python/JPEG 查找仍能构建；GRAE-only 同时关闭 Protobuf 查找，实际链接/ELF 依赖没有 libspconv、Protobuf、nvinfer_plugin 或检测器 core。六种开发配置通过 CMake File API 检查目标及 SDK 源列表，确认测试所编译的禁用算法不链接入 SDK；GRAE examples-only、tests-only 的配置目标也按预期保留 probe。后两项为目标配置检查，不声称额外执行其整套推理。

### 模型、数据和真实链路

全部复用既有资产：CenterPoint `centerpoint.scn.onnx + prepared/head.engine`，BEVFusionDet `bf1111/epoch50/trt10.3-sm89-fp32` 四图资产，GRAE `grae-deploy/artifacts/trt10.3-sm89-fp16` 两个 Engine 和 reference/n1_m1、n64_m48。未下载数据、导出 ONNX、重建 Engine 或改写资产。

连续数据及原始纳秒时间来自 [DETECTION_TRACKING](DETECTION_TRACKING.md) 记载的 scene_0 和 reclustered_scene_0107 元数据。沿用本地部署类别声明和阈值 0.3，不做类别训练语义或参数搜索。

| 链路 | 三帧检测数 | 三帧轨迹数 | Track ID 顺序 |
|---|---|---|---|
| CenterPoint → GRAE | 3 / 2 / 0 | 3 / 3 / 0 | [1,2,3] → [2,1,3] → [] |
| BEVFusionDet → GRAE | 10 / 9 / 10 | 4 / 4 / 4 | [1,2,3,4] → [4,1,2,3] → [4,2,3,1] |

两条链路均包含非空 Spatial 首帧与 Temporal 历史帧，数值有限、JSONL 保存成功，使用同一正式 Tracker 实例。**全部显式启用静止自车假设**，CenterPoint 另显式确认 PCD 为 Ego 坐标；没有实测自车运动位姿。CenterPoint 稀疏帧间隔约 11.1 s，BEV 两个间隔约 1.5 s、0.5 s。ID 延续仅验证流程，不代表 MOT 精度通过。

本机证据在忽略目录：`build/maintenance-*/Testing/Temporary/LastTest.log`、`test_outputs/maintenance2/`（生产目标清单、安装消费者、旧 Demo 各模式和独立消费者 verification.json），链路每次生成 `build/maintenance-all/tracking-smoke-*/tracks.jsonl`。这些是本机可复核证据，不是随源码发布的资产；复验命令见构建、算法及组合链路文档。

## 当前未验收范围

- NOT RUN：本次 Orin 构建/部署、移动自车倾斜预测框策略、MOT 指标、TensorRT 专项数值误差、长期稳定性和性能评估。
- NOT RUN：真实 CUDA 致命故障或排空失败注入；grae_runtime_errors 仅验证给定错误码的传播。较小 Profile 的下一历史容量与回滚由 CPU 测试覆盖，没有新建较小 Profile Engine。
- NOT RUN：本批次正式 DEB/apt 安装及公开发布。普通安装通过不替代这些条件。

## 历史 Orin 验证（源码 8f0c931，非本次复测）

| 项目 | 证据与范围 |
|---|---|
| Orin Release 编译/普通安装 | aarch64、SM87、CUDA 12.6.68、TensorRT 10.3.0.30；双真实后端，构建信息显示 Git tree clean |
| C++/CUDA CTest | **14/14 Passed，0 Skipped**；包括 CenterPoint GPU、BEVFusionDet 图像、Voxelization、Sparse Depth、双 Stream/Event、API/Profiling |
| Python 离线单元测试 | **15/15 Passed**；包括分层、Benchmark、Engine 工具模拟、Xtreme1 准备/运行逻辑。工具模拟不等于真实 Engine 构建验证 |
| GitHub CPU CI | `8f0c931` 的 `CPU contracts` 已成功完成 |
| BEVFusionDet 真实推理 | 五路图像 + LiDAR，两帧 Xtreme1、阈值 0.3；FP32/FP16 均为 6 / 1 个检测，0 失败，人工 BEV 图像检查正常 |
| Orin Benchmark | 同两帧循环，预热 10 次、测量 100 次、Profiling OFF；FP32 Mean **127.87 ms / 7.82 FPS**，P95 129.43 ms；FP16 Mean **53.70 ms / 18.62 FPS**，P95 55.73 ms |
| ARM64 双后端 DEB | CPack 创建成功，包含 SDK、头文件、CMake 导出、版本工具及私有 libspconv；ELF `RUNPATH=$ORIGIN/perception-sdk:$ORIGIN`，`ldd -r` 无未解析符号 |
| 解包后独立消费 | `libspconv.so` 确认加载自 DEB 解包目录；独立 CMake 工程可要求两个真实组件，编译、链接并成功调用 `GetVersion()` |

以上 Benchmark 统计完整 `Infer` 的串行平均时间，不含模型初始化、文件读取、可视化或整个感知系统开销。两帧样本没有真值标注；人工可视化及检测数量一致**不等于 mAP 或严格逐框数值验收**。DEB 的解包检查也不等于实际 `apt` 安装验证。


## 正式发布前

1. **重建 v0.3.0 产物**：使用干净源码和独立目录，在所宣称的平台执行 Release 编译、全部 CTest、Python 单测、真实模型烟测及性能回归，并核对 `GetVersion()`、CLI、CMake 配置和 DEB 均为 `0.3.0`；不能复用早期构建目录作为验收。
2. **部署验收**：实际安装最终 DEB，在目标安装路径检查 ELF / 动态依赖和独立消费者；BEVFusionDet-only、CenterPoint-only 等可选打包组合须按宣称支持范围验证。本次 x86_64 普通安装和消费者验证不能替代最终 DEB 的安装验收。
3. **模型和运行质量**：带标注集/训练参考的数值与精度、真实外参/同步、较长序列、多实例、内存/热状态及故障恢复需要另行验证。CenterPoint 在部分既往严格重复对照中出现过 Yaw 容差问题，不能把既往烟测当作最终精度验收。
4. **许可及发布资产**：确认项目 LICENSE、改编源码、内置 libspconv 二进制及 Xtreme1 测试数据的公开再分发权限；确认维护者信息、发行包哈希和版本来源。授权不明确前，不应直接公开发布二进制或测试数据。
5. PR 经审查并合并到 `main` 后，再由发行提交创建 `v0.3.0` Tag 与 Release；本次版本准备不提前打 Tag。

具体命令参见 [构建](BUILD_AND_RUN.md)、[打包](PACKAGING.md)、[Benchmark](BENCHMARK.md)。
