# 验证状态

源码版本 0.4.0。此处记录实测证据，不等同于正式发布验收。PASS、FAIL、SKIP、NOT RUN 分别记录；历史提交通过不代表当前源码或模型通过。

## BEVFusionDet V2 GPU 稀疏容量计划：2026-12-16

维护者提供 `b1249d1` 的 Orin 同一 Recording FP16 实测：Sequence Mean 57.3348 ms / P95 60.2373 ms / P99 61.7031 ms / 17.44 FPS；Profile Mean 57.4345 ms，CPU 精确容量检查 6.3926 ms、坐标下载等待 0.1604 ms。阶段已部分重叠，不能直接将这些时间从整体延迟相减。

本轮依据已验证的 ONNX 拓扑编译上界计划，直接 VFE lineage 的动态容量采用 GPU 精确检查并复用既有 VFE 元数据同步；复杂拓扑或超出 GPU 工作预算保留原 CPU 检查。对于维护者核对的 BF1111 V2 ONNX（21 个稀疏卷积，所有 bound=200000，输入 max_voxels=160000），计划只需检查首个普通卷积，安全体素数阈值 25000，位图 100800 字节；没有模型名或固定节点 ID 特判。

- 主机差分测试：PASS。真实 SDK 头文件及 Eigen，GCC C++17 严格警告编译；500 组随机计划、300 组原有多层精确传播、边界及回退验证，ASan/UBSan PASS（执行环境不支持 LeakSanitizer，关闭 leak 检测）。
- 新增 GPU 体素化测试验证精确边界、不同 stride/dilation、多 root 分支和 SubM 数量限制、失败后复用；CUDA 编译、GPU CTest、Orin 检测数值/性能及 x86_64 GPU 验收：NOT RUN。实际目标机验收以相同模型、输入及配置的 Benchmark 与数值比较为准。

## BEVFusionDet V2 CPU/GPU 前置并行调度：2026-12-16

维护者提供上一轮 `d7a463b` 的 Orin 同 205 帧 Recording、20 次预热、FP16 mixed、score threshold 0.3 实测（ms）：

| 指标 | `916fdcf` | `d7a463b` |
|---|---:|---:|
| Single Mean / P95 / P99 | 94.3276 / 103.3041 / 104.9752 | 61.5188 / 64.1975 / 66.0922 |
| Sequence Mean / P95 / P99 | 93.5661 / 100.0993 / 102.7931 | 60.9206 / 63.4990 / 64.7353 |
| Sequence FPS | 10.69 | 16.41 |
| Profile Mean | 90.5585 | 61.8732 |
| 主机 VFE + 坐标下载 + 容量检查 | 34.0940 | 8.5498 |

`d7a463b` 的 CPU 容量检查 6.8222 ms（P95 9.2938），GPU Camera Encoder 35.8250、LiDAR Sparse Encoder 33.8366、Camera Join 10.6934。CPU contracts CI 已 PASS；Orin Benchmark 三组执行成功。优化前后 205 帧 545/545 目标中匹配 544，严格数值门槛超限 51 帧；旧版本自身 OFF/ON 也有 48 帧超限、4 帧未匹配。维护者查看 BEV 可视化认为检测结果正确，但不能视为严格数值等价或 GT 精度验收。Orin 完整 CTest 日志及 RTX 4090 优化后结果待补。

本轮仅调整 Runtime 提交顺序：既有 VFE/坐标 fence、Scratch Prepare 后将 ImagePreprocess 和 SparseDepth 提前提交到 Camera Stream；CPU 精确容量检查与其重叠；检查通过后提交网络。预网络主机拒绝先 drain，两条 Stream 成功清理后可复用实例；执行异常及 drain 失败仍标记无效/设备丢失。新增 GPU 调度回归覆盖模拟容量拒绝、同资源重试、提交失败分类；独立开发环境使用同一调度头文件及最小 CUDA 替身验证 GCC/Clang 严格编译、ASan/UBSan、失败清理及设备恢复策略 PASS（仅主机替身测试，不代表 CUDA 执行）。本轮真实 CUDA 构建、GPU CTest、检测数值、双平台性能：NOT RUN。

## BEVFusionDet V2 精确稀疏容量检查优化：2026-12-16

维护者提供优化前真实 Recording `80e4d4d8` 的 FP16 mixed、五路原始鱼眼、205 帧性能数据：20 次预热、Sequence 205 次，score threshold 0.3；输入点数 132900..133372，检测数 1..4。以下为 ms，FPS 为串行吞吐量。

| 平台 | Sequence Mean / P95 / P99 (OFF) | FPS (OFF) | Profile Mean (ON) | 旧 CPU Voxelization/VFE 综合区间 |
|---|---:|---:|---:|---:|
| RTX 4090 | 32.2599 / 36.7964 / 38.7828 | 31.00 | 31.5667 | 24.4045 |
| Orin SM87 | 93.5661 / 100.0993 / 102.7931 | 10.69 | 90.5585 | 34.0940 |

Orin 已报告 V2 export SHA256 `f9e8a8b814d52e6f3e105408fa2f3a74cef8a7fd15567dc1f1b2fb228f663865`，SDK 源码同步到 `916fdcf`。双平台完整构建身份、模型源哈希一致性及功耗/频率仍待核对。历史 V1 两帧 FP16 结果不可当作同输入 A/B。检测数量一致不代表数值精度验收。

本轮精确容量检查：保留所有节点容量约束、坐标集合及顺序；缓存一维合法候选映射、只遍历合法笛卡尔积、避免成功路径构造错误字符串。新增 300 组随机多层拓扑的独立穷举差分测试（含非法坐标、容量边界、超限后恢复、非互素 stride/dilation、分支及大轴回退）。独立 CPU 编译验证使用同一算法和测试源、最小 SDK 类型/异常接口替身：GCC、Clang、ASan/UBSan 均 PASS；这不是完整仓库 CTest。合成三层 stride-2 拓扑、6000/20000/40000 输入体素、预热后 20 次中位数，旧版 12.1699/35.5874/59.3818 ms，新版 1.5263/5.0113/8.1307 ms（仅开发机 CPU 容量检查，不是 Orin 或完整 Infer）。优化后完整 CI、双平台 CUDA 构建、真实检测数值与性能：NOT RUN。

## 相机输入去畸变：0.4.0

- [CPU contracts #73](https://github.com/permanentchange/perception-sdk/actions/runs/49515535215)：GCC 与 Clang 均 PASS（含 CPU `camera_undistortion`、Mock/no-backend、Python contracts、消费者示例编译及 no-backend 生产构建）；该 runner 未执行可选 OpenCV 对照。
- 维护者提供 x86_64/RTX 4090（SM89）全后端 Release 实机日志：CUDA 12.8.61、TensorRT 头文件 10.3.0.26，libspconv SHA256 `5e4e58136e7962f23c4e68a869ba0f3ada20502996eefd2a616293d34bc2ae9d`。初始 `62a294e` 回归中 OpenCV 对照 PASS（该测试样本最大 RGB 误差 0），GPU pageable Host 预处理 Tensor 比较通过，但测试读取 Profiling 前关闭了 Profiling，导致断言 FAIL。
- [e8ef8ef](https://github.com/permanentchange/perception-sdk/commit/e8ef8efcbcb9a8f9a15ba80a99f03abcaa1bc38a) 修复测试读取顺序并检查 `image_remap` GPU stage，生产算法不变。维护者报告修复后 CTest：32 PASS、0 FAIL、2 SKIP（`centerpoint_grae_chain`、`bevfusion_det_grae_chain`），含 Host/HostPinned ROI Remap、CPU/GPU Tensor 比较与 Profiling；总耗时 14.63 s。随后重新 Configure/Build，版本工具确认 SDK 0.4.0、Git commit `e8ef8ef`、Git tree dirty。该结果为维护者功能回归证据，不是 clean-tree 发布验收。
- 真实五路原始鱼眼输入的 V2 检测、去畸变性能与训练图像一致性、205 帧连续检测及 GRAE 联合推理、Orin GPU 构建/性能：NOT RUN。

## 构建与交付契约：2026-12-14

- CPU 安装流程夹具：PASS。两个平台入口的七种非空组合共 14 个预检/配置/安装用例；同时验证默认开关、GRAE-only 打包 staging、非法选项、缺失稀疏依赖和 TensorRT 版本约束。
- CPU ELF/CPack 夹具：PASS。七种后端组合均生成并解包 DEB，核对依赖、RUNPATH、libspconv 字节一致性及安装组件选择；无 SONAME、错误 SONAME、绝对 DT_NEEDED 和 GRAE-only 意外检测器依赖的回归检查通过。
- 以上使用真实主机 CMake/CPack 与合成库/路径，不是实际 CUDA 后端构建或推理。目标 x86_64/Orin 的新交付流程、各组合真实 DEB/apt 安装及模型推理：NOT RUN。

此前 [6210d674](https://github.com/permanentchange/perception-sdk/commit/6210d6745f7b4ca148ed480beb9c02a6447748c7) 的 [CPU contracts #65](https://github.com/permanentchange/perception-sdk/actions/runs/49226198973) 为 PASS。[b167a81d 的 CPU contracts #66](https://github.com/permanentchange/perception-sdk/actions/runs/49227986565) 为 FAIL：安装夹具预检缺少系统路径下的 CMake/CPack，未通过完整 CI。后续 CI 显式安装 Ubuntu cmake；[d3936aac 的 CPU contracts #67](https://github.com/permanentchange/perception-sdk/actions/runs/49229392989) 已恢复 PASS（含 GRAE 类别适配 CPU 回归）。

## GRAE-only 回归：2026-12-14

维护者提供的实机日志对应 [dd91103](https://github.com/permanentchange/perception-sdk/commit/dd91103036d11de425195889ca2f37a33d6bdad2)。x86_64、GCC 11.4.0、Release、CUDA 12.8.61、TensorRT 头文件 10.3.0.26；仅启用真实 GRAE 后端，复用既有 SM89 FP16 Spatial/Temporal Engine 和参考数据。版本工具报告 Git tree dirty；测试前 Git 状态仅列出未跟踪的示例脚本，非干净源码发布验收。

| 项目 | 结果及边界 |
|---|---|
| CTest | PASS 23/23，0 FAIL、0 SKIP；4/4 GPU（grae_tracker_api、grae_runtime、grae_geometry_runtime、grae_tracking_runtime） |
| 公共 GRAE Demo | PASS；三帧构造目标与自车平移/Yaw 旋转，Track ID 始终为 1，Reset 成功 |
| 真实移动自车、MOT、Orin、性能与正式 DEB | NOT RUN |

本次未重新导出模型或重建 Engine。通过的是独立回归与构造输入的功能验证，不代表模型精度或生产部署验收。

## GRAE 全后端双平台基线：2026-12-14

维护者实测日志对应 [0767ffbd](https://github.com/permanentchange/perception-sdk/commit/0767ffbd46b349da64ba3ecf598bf1c0f635fdcc)，[CPU contracts #68](https://github.com/permanentchange/perception-sdk/actions/runs/49230964636) PASS。两个平台均启用三个真实后端、Release、严格警告、Tests/Examples；使用各自目标 GPU 的 FP16 mixed Engine（外部 FP32，N=1/64/128、M=1/48/256）。x86 版本工具报告 dirty，Orin 构建前工作树 clean；不等同于发布验收。

| 项目 | x86_64 / RTX 4090 SM89 | Orin SM87 |
|---|---|---|
| 环境 | CUDA 12.8.61 / TRT 10.3.0.26 / GCC 11.4 | CUDA 12.6.68 / TRT 10.3.0.30 / GCC 11.4 |
| 全后端编译 / Python discovery | PASS / 43/43 | PASS / 43/43 |
| CTest | 30 PASS / 0 FAIL / 2 SKIP | 30 PASS / 0 FAIL / 2 SKIP |
| GPU | 11 PASS / 2 SKIP | 11 PASS / 2 SKIP |
| GRAE 真实 API、Engine reference、geometry、tracking | 4/4 PASS | 4/4 PASS（补齐 Temporal Engine 后） |
| 联合 smoke | SKIP：两个真实序列配置未提供 | SKIP：同左 |

构造连续序列 Benchmark：预热 10、测量 100、实际 N=M、Profiling OFF；以下均为 Update（不含检测器）毫秒。

| N=M | x86 Mean | x86 P95 | Orin Mean | Orin P95 |
|---:|---:|---:|---:|---:|
| 1 | 0.4853 | 0.5027 | 1.1613 | 1.1996 |
| 8 | 0.6232 | 0.6437 | 1.5011 | 1.5324 |
| 16 | 0.8414 | 0.8675 | 2.0608 | 2.0880 |
| 32 | 1.6340 | 1.6605 | 3.7485 | 3.9177 |
| 64 | 5.0501 | 5.0903 | 10.4776 | 10.5465 |
| 96 | 11.8221 | 11.9289 | 24.6656 | 24.8288 |
| 128 | 22.5394 | 23.0193 | 42.5077 | 42.7814 |

Profiling ON 的阶段均值（ms）；网络 GPU Event 已包含在对应 CPU Runtime 中，不能相加为总耗时。

| 平台 / N=M | Update | Features | Association | Spatial Runtime | Temporal Runtime | GPU Spatial | GPU Temporal |
|---|---:|---:|---:|---:|---:|---:|---:|
| x86 / 64 | 5.1577 | 2.2597 | 1.9045 | 0.2295 | 0.4017 | 0.1386 | 0.3126 |
| Orin / 64 | 10.5265 | 3.3669 | 1.7644 | 1.8839 | 3.0334 | 1.4945 | 2.8812 |
| Orin / 96 | 24.6315 | 7.3174 | 4.5216 | 5.0822 | 6.9428 | 4.6531 | 6.7407 |
| Orin / 128 | 42.4225 | 12.8563 | 9.2143 | 8.6374 | 10.6217 | 8.1631 | 10.3609 |

Orin 空检测基线：seed 128、N=0、实际 M=0..128、0 warmup / 15 measured、Profiling ON。Update Mean/P50/P95 为 5.6033/6.9221/7.1436 ms，Association Mean 5.1479 ms，无网络调用。空轴 Assignment 的冗余虚拟节点求解已定位；优化后双平台 GPU 回归与性能：NOT RUN（上述数据是优化前基线）。

真实移动自车序列、MOT 精度、当前正式 DEB/apt 安装及长时热状态/内存/尾延迟：NOT RUN。单轮 OFF/ON 的差值不能直接认定为 Profiling 固定开销。

## GRAE CPU 热路径优化后 Orin 基线：2026-12-14

[f7f89fe](https://github.com/permanentchange/perception-sdk/commit/f7f89fefe0e902bfd9c197ba3a4afb25043da09a) 的 [CPU contracts #69](https://github.com/permanentchange/perception-sdk/actions/runs/49245697679) PASS（GCC/Clang）。维护者提供同版本 Orin 构造序列 Benchmark 输出；尚未提供该版本实机 CTest、版本工具和 x86 性能日志。以下按日志记录的版本归档，不代替完整实机验收。

| N=M | OFF Mean (ms) | OFF P95 (ms) | ON Features (ms) | ON Association (ms) | ON Spatial Runtime (ms) | ON Temporal Runtime (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.1507 | 1.1840 | 0.0026 | 0.0141 | 0.4181 | 0.7146 |
| 8 | 1.4250 | 1.4530 | 0.0128 | 0.0700 | 0.4514 | 0.8500 |
| 16 | 1.8293 | 1.8615 | 0.0375 | 0.1554 | 0.5226 | 1.0130 |
| 32 | 2.9385 | 2.9894 | 0.1344 | 0.4554 | 0.7236 | 1.4066 |
| 64 | 7.6387 | 7.7304 | 0.5122 | 1.7279 | 1.8140 | 3.0370 |
| 96 | 18.2907 | 18.4173 | 1.1475 | 4.3793 | 5.0776 | 6.9514 |
| 128 | 31.2541 | 31.4158 | 2.0381 | 8.8561 | 8.6344 | 10.6182 |

预热 10、测量 100；N=M=128 的 OFF Max 31.5570 ms、ON Update 31.2134 ms，GPU Spatial/Temporal 为 8.1652/10.3544 ms。空检测（seed 128、N=0、M=0..128、15 帧、ON）Update Mean/P95/Max 为 0.1132/0.2227/0.2709 ms，Association Mean 0.0195 ms，Features Mean 0.0338 ms，无 GPU 网络阶段。仅为独立 Update，不能推断完整检测跟踪实时性或真实 MOT 精度。

非空关联/分配优化后的实机功能、性能和跨平台验收：NOT RUN。已有 Engine、输入/输出契约和非空匹配策略保持不变；CPU 对照测试以优化前固定求解器及关联实现为参考，比较实际匹配索引、置信度、未匹配顺序和错误行为。

## exp20261111 / epoch_50 源包交接：2026-12-14

本次从同级训练仓库的 `work_dirs/deploy/exp20261111_epoch50/export` 接入；独立数值报告为其同级 `numerical.json`。checkpoint SHA256 为 `f747d2018f0fa97208bdebdebd8c3b49195b0c2c5bea5496d527b7d89fbaf4d2`，`export.yaml` SHA256 为 `f9e8a8b814d52e6f3e105408fa2f3a74cef8a7fd15567dc1f1b2fb228f663865`。操作入口见 [BEVFusionDet](BEVFUSION_DET.md)。

| 项目 | 结果及边界 |
|---|---|
| 训练侧独立数值报告 | PASS（`passed_with_original_model_variability`）：CPU ONNX Runtime 检查正常 case `20260419_pici1_0` 和禁用相机 case `20260612_pici2_0`，所列检查均通过；报告来自训练侧，本次文档更新未重新执行数值验证 |
| 原模型重复性 | 报告记录同输入 Sparse Depth/相机分支输出变化；禁用 case 的原始重复推理出现 Query 候选替换。这是原模型重复推理差异记录，不是 TensorRT/libspconv 结果 |
| SDK 源包契约检查 | PASS：以当前 `tools/bevfusion_det/bevfusion_det_contract.py` 的 `source_check` 读取该源包，模型规格、四图及连接符合 SDK 输入要求；未执行 Engine 或稀疏后端 |
| 本次 TensorRT Engine 构建与推理 | NOT RUN |
| 本次 libspconv 模块数值、C++ 原始输入严格整链 | NOT RUN；训练侧稀疏 ONNX 结构检查不能替代 libspconv 数值执行 |
| 本次样例推理、Orin、安装、长时性能与 mAP | NOT RUN |

下节历史记录不能替代本次源包的 SDK 验收。更新文档没有重建 Engine 或执行 GPU 验证；不得将本次导出侧 PASS 写成 SDK 严格整链 PASS。

## BEVFusionDet 历史验证：2026-12-11

对应实现 [0c5e080b](https://github.com/permanentchange/perception-sdk/commit/0c5e080b51aa6ffcd4bdf5489d3b241d2c618cd3) 的工作区验证记录。环境：x86_64、GCC 11、RTX 4090 SM89、CUDA 12.8、TensorRT 10.3.0.26、仓库 libspconv。使用含实际 frustum_axes 的完整模型契约；公开 API/ABI 未改变，旧资产未改写。

| 项目 | 结果及边界 |
|---|---|
| BEV-only CTest | PASS 24/24，含 6 项 GPU、非默认规格、稀疏 ONNX 拓扑/容量、PNG 和状态事务 |
| SDK Python discovery | PASS 34/34；模拟构建器不代表真实 Engine |
| CPU/no-backend | PASS 18/18；禁用 CUDA/Protobuf/Python 查找仍可独立编译 CPU Spec/ops |
| BEV 生产构建及普通安装 | PASS；关闭测试/示例，SDK 不依赖 JPEG/PNG/Python |
| 已安装独立消费者 | PASS；minimal 单次、streaming 重复同帧合计 4 次 Infer 无失败，ldd 核对安装前缀；非 DEB 验收 |
| 训练导出侧（外部记录） | PASS 34 项单元测试；原模型及非默认夹具导出完整源包；独立 ONNX Runtime 验证有原始推理重复性限制 |
| 原训练模型 FP32 | 三个 Engine built/loaded/executed PASS；两 case 固定输入模块、预处理、几何/Pooling、Query 选择及 Decode PASS；**严格原始输入整链 FAIL**：两帧各替换 1 个 Query 候选，仅替换 libspconv LiDAR BEV 即复现 |
| 原训练模型普通混合 FP16 | built/loaded/executed PASS；多个稠密模块未过严格门槛，整链 FAIL |
| 非默认模型 FP32 | PASS；N=2、C=3、Q=7、XYZ=640×320×40、图像 128×192、不同 mean/std/crop/max_points/max_voxels；正常/禁用 case 模块及严格整链通过；为裁剪权重形成的确定性测试夹具，不代表训练精度 |
| Orin / DEB / BEVFusionDet 检测跟踪组合 / 长时性能 / mAP | NOT RUN（现有记录未提供本轮验收证据） |

该历史严格失败需继续定位稀疏 FP16 误差传播与精度策略。不得放宽原有比较门槛、用高分目标较小误差或夹具结果宣称原模型整链等价。构建日志及 validation-report.json 保存在测试环境，未随源码发布；训练侧报告由训练仓库维护。完整原始工作区记录可查上述提交的 VALIDATION.md。

## 更早的回归基线（不代表当前模型验收）

| 源码 / 环境 | 有效证据 |
|---|---|
| [ac3bd329](https://github.com/permanentchange/perception-sdk/commit/ac3bd32903def777b5774a8e47060987e6fe2ce7)，2026-12-04，x86_64 SM89 CUDA 12.8.61 / TRT 10.3.0.26 | CPU/no-backend 17/17、Mock 19/19、CenterPoint-only 18/18、BEV V1-only 21/21、GRAE-only 22/22、联合 29/29、Python 29/29、其他离线工具 17/17，均 PASS。生产目标隔离、普通安装组件契约和独立消费者 PASS。 |
| 同一 x86 基线的检测跟踪链路 | CenterPoint→GRAE 三帧检测 3/2/0、轨迹 3/3/0；BEV V1→GRAE 检测 10/9/10、轨迹 4/4/4。显式静止自车假设；仅验证流程和 ID 延续，不是移动场景 MOT 验收。 |
| [8f0c931](https://github.com/permanentchange/perception-sdk/commit/8f0c931)，Orin SM87 CUDA 12.6.68 / TRT 10.3.0.30 | 双检测器构建及普通安装、CTest 14/14、Python 15/15、BEV V1 两帧 FP32/FP16 真实烟测、ARM64 双后端 DEB 解包与独立消费 PASS；实际 apt 安装未验收。 |
| 同一 Orin V1 Benchmark | 两帧轮转、预热 10、测量 100、Profiling OFF：FP32 Mean 127.87 ms / 7.82 FPS，P95 129.43 ms；FP16 Mean 53.70 ms / 18.62 FPS，P95 55.73 ms。**不可作为当前模型性能结果。** |

完整历史证据保留在 Git 对应版本；不将旧资产路径、临时日志目录或开发阶段命令作为当前使用规范。

## 发布验收项

- 对干净源码、目标平台及所宣称后端组合重建 Release，执行 CTest、Python 测试、实际 Engine 推理、独立消费者与真实 DEB/apt 安装；记录版本、源码/资产哈希与运行环境。
- 当前原模型 FP32/FP16 严格数值、Orin、组合推理、标注精度和性能单独验收。CenterPoint 历史严格重复推理曾出现 Yaw 容差失败；GRAE 的真实移动自车、倾斜框、MOT、Profile 边界及真实设备故障仍需验证。
- 验证多实例、长序列、尾延迟、内存/热状态及故障恢复；GPU SKIP、模拟错误码或无 GT 烟测不是通过。
- 确认项目 LICENSE、改编代码、libspconv 二进制及 Xtreme1 样本再分发权。由维护者在发布验收后创建正式 Tag/Release，不自动发布。

执行方式见 [构建](BUILD_AND_RUN.md)、[打包](PACKAGING.md)、[Benchmark](BENCHMARK.md) 与各算法指南。
