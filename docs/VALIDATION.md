# 0.2.0 验证记录

本地环境：Debian 13 x86_64，GCC 14.2、Clang 17、CMake 3.31.6。没有nvcc/NVIDIA GPU/TensorRT开发环境，也没有yaml-cpp开发包。提交后另在GitHub Ubuntu22.04 CPU runner完成下述CI；这不等于Ubuntu22.04 GPU或Jetson验收。

## 已实际执行：本地

| 项目 | 结果 |
|---|---|
| GCC Release + 严格警告 Mock构建 | 通过 |
| Mock CTest：centerpoint_core/mock_contract/lidar_mock_contract/mock_demo | 4/4通过 |
| Clang Debug + ASan/UBSan + 严格警告，同4项 | 4/4通过，未报告Sanitizer错误 |
| 正式no-backend构建/CLI编译 | 通过；不代表真实CenterPoint已编译 |
| no-backend CTest：centerpoint_core/unavailable_contract | 2/2通过 |
| Mock安装后的独立CMake消费者 | 构建/链接/运行通过 |
| no-backend安装后的独立消费者 | 通过，确认NotSupported而非Mockfallback |
| 公共头文件独立包含 | 构建通过 |
| 硬件reference工具host翻译单元语法检查 | 通过，不链接GPU后端 |
| hardware shell脚本语法检查 | 通过，不代表已执行硬件测试 |

现有Mock回归源码保留；新增Core测试包括字段混合类型/非对齐访问/默认字段/容量、模型平面转换、Top-K顺序差异、同分稳定排序、速度随NMS保留、物理速度旋转、无效速度、IoU/IoMin、Circle单位、分组后映射、self_box及形状折叠。CPU多边形NMS并未与旧GPU实现实测比较。

## 已实际执行：Ubuntu22.04 CPU CI

源码提交：`8f08731bd2b0c7d1b861f91c816cf64443d16f3f`。
PR运行：[CPU contracts / 46600783365](https://github.com/permanentchange/perception-sdk/actions/runs/46600783365)。
GitHub PR合并检查对象为该提交与main基线b4751aa的临时合并，两个编译器任务均已完成且结论success。

| 项目 | GCC任务 | Clang任务 |
|---|---|---|
| 严格警告构建，公共头文件独立包含 | 通过 | 通过 |
| Mock + CPU Core + YAML CTest | 5/5通过 | 5/5通过 |
| no-backend + YAML CTest | 3/3通过 | 3/3通过 |
| Mock安装后独立消费者 | 通过 | 通过 |
| no-backend安装后独立消费者 | 通过 | 通过 |

CI安装了yaml-cpp开发包，实际编译config.cpp并执行centerpoint_config，覆盖严格字段、重复键、路径解析、样例manifest及失败不覆盖原配置。该测试此前因本地依赖缺失未执行，现已由上述CI补足。CI没有编译CUDA源码、运行TensorRT/libspconv或验证模型。后续提交是否通过应查看对应Actions，不把一次CPU通过扩展为整个GPU链路通过。

## 用户实机验证：SmartCudaa / x86_64（2026-12-01）

以下根据用户提供的终端构建、ldd、CTest日志记录，非助手直接访问机器执行。源码基线 `e4c3afb6c447e4f5bc3d397d9c9148c381f730b9`，已包含第三方头文件 SYSTEM 修正。环境：Ubuntu 22.04.5、RTX 4090（测试命令选择物理 GPU 4 的 UUID，进程内逻辑设备0）、GCC 11.4、CMake 3.22.1、CUDA 12.8.61 / SM89、TensorRT 10.3.0.26、libspconv x86_64_cuda12.8、Protobuf 3.12.4、yaml-cpp 0.7。此前 CUDA 11.7 / TRT 8.6.1 的严格编译因 vendor header 警告失败；该组合尚未重新验收。

| 项目 | 实际结果 |
|---|---|
| Release 严格警告，完整真实后端配置、编译、链接 | 成功；libperception.so、centerpoint_reference、centerpoint_voxel_demo、centerpoint_gpu_test 均生成 |
| ldd | libcudart.so.12、libnvinfer.so.10、libnvinfer_plugin.so.10、libspconv.so 均解析到指定版本；无 not found |
| centerpoint_core | Passed，0.00 s |
| unavailable_contract | Passed，0.27 s |
| centerpoint_config | Passed，0.01 s |
| centerpoint_gpu | Passed，0.34 s（不是 Skipped） |
| CTest | 4/4通过，总计0.61 s |

以上为第一次GPU构建及合成算子验证记录；后续真实模型运行见下节。测试耗时不是推理延迟。CUDA 12.8/TRT 10.3 为实测候选组合，不宣称全部厂商兼容性或最终生产基线。

## 用户实机：v8.0 真实模型（2026-12-01）

用户终端证据，非助手直接执行。源码 `7c45ee9f5aa417faf73e8ef379232fb90c5cb244`，严格构建成功。v8.0 实际模型在本机重新生成 TRT10.3 Engine，FP16输入[1,256,40,60]、36个FP32输出，语义名reg_N/height_N/dim_N/rot_N/vel_N/hm_N。manifest保留v8.0原阈值、range/post_range、5维字段、稀疏网格及分组；速度暂不发布、model_to_ego单位变换为候选假设。资产仅留在用户本地，SHA256已生成但未提供具体值。

| 输入/检查 | 用户日志结果 |
|---|---|
| 96,183点 XYZI样本（补flag=1） | 18,594点位于模型范围；成功空结果 |
| 同次真实Head CPU/GPU解码 | 12个候选、完全通过现有parity检查；无非有限Heatmap；0个候选通过分类及最终分数阈值 |
| 空结果分析 | 行人最高分0.813609和0.759761，Z=-1.2275和-1.0176，低于原post_range下限-1；与旧CenterPoint解码规则一致，不修改阈值 |
| 137,472点实采样本（1788072717489226559.pcd） | 94,185点位于模型范围；XYZIH由ASCII PCD转换；公共API输出3个class_id=4/sight检测，分数0.992274463、0.984752357、0.91535598 |
| 实采样本初始化 | 326.989 ms |
| 同一实采帧 Host Infer，预热3次、测量20次 | P50 2.96116 ms，P95 2.97122 ms，P99 2.98536 ms |

真实SCN+Head前向与公共API非空结果已打通；同次Head对照共享候选数学，不是独立精度验证。单帧重复延迟不含读盘/初始化，不是100帧数据集或Orin性能。未执行Host/Device真实模型对照、旧部署回归、长期稳定性或训练参考；不能宣称模型精度验收完成。

## 用户实机：全新构建与100帧PCD复验（2026-12-01）

用户提供复验脚本后半段终端日志（从Engine构建至Verification Completed）；前半段configure/build/CTest/ldd及具体SHA256未随本次日志提供。按此前set -euo pipefail脚本流程，后续阶段完成意味着前置命令通过，仍以保存的原始日志为准，不单独宣称已看到新CTest 5/5或ldd明细。复验针对包含PCD工具的候选 `7ac962852a487e06e6bb28d8cc6480fb39d7307b`，实际git-commit.txt待归档。独立build目录，本地重建TRT10.3 Engine，RTX4090 SM89（物理GPU4映射逻辑0），原v8参数不变。

| 项目 | 用户日志证据 |
|---|---|
| TensorRT 10.3 Engine重建/反序列化 | 成功，1输入36输出，13.1245 MiB，构建12.2512 s |
| 原生PCD单帧，137472点 | 3个class_id=4/sight检测，初始化294.923 ms，read 66.652175 ms，Infer 3.060774 ms |
| 同次真实Head CPU/GPU decode | parity passed（实采帧） |
| Host/Device 同实例结果比较 | 通过现有1e-3绝对+相对容差 |
| Host同帧100次，预热3次 | P50 3.03711 / P95 3.05569 / P99 3.06073 ms |
| Device同帧100次，预热3次 | P50 2.68766 / P95 2.70004 / P99 2.70371 ms（预先上传，不含上传耗时） |
| 原生PCD批量（100个不同帧，单实例） | 100成功，0失败，53非空，47空，累计146个检测；类别ID分布0:10,1:57,2:0,3:57,4:22 |
| 批量Infer延迟 | P50 3.04414 / P95 3.20769 / P99 3.48927 ms，不含PCD解析及输出 |
| SHA256记录 | 脚本完成生成；具体值尚未提供 |

单帧复验仍输出3个sight，分数及框与上次烟测接近，未要求重新构建Engine逐位相同。100帧执行成功率不是检测准确率；47帧空结果待旧部署/标注对照。当前证据仅覆盖该x86模型与输入，未验证真实多实例并发、长期资源稳定性、独立精度、Orin或生产发布。坐标/速度/训练语义仍有待核验。

## 用户实机：Jetson Orin NX Super ARM64 构建及 GPU 单测（2026-12-01）

用户提供环境预检、git分支、编译末段、ldd -r 与CTest终端日志，非助手直接操作设备。源码 `abc32d18c331dbd7a1cfd9f023e7101a4a6b3a41`，libspconv来源仓库 `9e7d2f759f05c182f9bb85749957b8b957a72cad`。Ubuntu 22.04.5 aarch64、L4T R36.4.3、Orin NX Super 16GB级（系统报告15 GiB）、MAXN_SUPER、CUDA 12.6.68 / SM87、TensorRT 10.3.0.30、GCC 11.4、CMake 3.22.1、yaml-cpp 0.7。系统Protobuf 3.12.4与/usr/local旧3.8.0共存；采用独立构建目录、显式系统protoc/头文件/库路径及隔离LD_LIBRARY_PATH，不卸载旧依赖。

| 项目 | 用户日志结果 |
|---|---|
| ARM64 Release真实后端编译/链接（严格警告） | 成功，centerpoint_pcd_batch等目标生成 |
| ldd -r libperception.so | libcudart.so.12来自CUDA12.6，libnvinfer.so.10、libnvinfer_plugin.so.10、ARM64 aarch64_cuda12.8 libspconv、libprotobuf.so.23、libyaml-cpp.so.0.7；未见not found/undefined symbol或旧libprotobuf.so.19 |
| pcd_reader | Passed 0.00 s |
| centerpoint_core | Passed 0.00 s |
| unavailable_contract | Passed 0.21 s |
| centerpoint_config | Passed 0.01 s |
| centerpoint_gpu | Passed 0.12 s，未跳过 |
| CTest汇总 | 5/5通过，总计0.35 s |

用户提供的Orin v8.0原配置与x86烟测参数一致，SCN ONNX SHA256为85f5c45437e9947dc0ef7b9de60be31d6694bc6774c1fa658617c53ebe592683，Head ONNX SHA256为b3f63f35c323d34bb52382f540e96635d694bfcb5a8d02008ab815d220d3fe4b；与x86资产是否字节相同尚待比较。Orin现有模型Engine未在本次测试中加载；需要独立重建本机Engine并实测SCN与Head前向。合成GPU单测不包含实际稀疏编码器推理，ARM64 CUDA12.8 libspconv与CUDA12.6组合目前仅验证编译/链接和动态依赖，不代表真实模型或厂商兼容性已认证。测试总耗时不是Infer延迟。

## 用户实机：Orin NX Super v8.0 真实模型及原生PCD（2026-12-01）

用户提供同一ARM64构建的终端日志，未重新编译（源码abc32d1，环境见上一节）。使用本机trtexec TRT10.3从Head ONNX重建Engine（FP16输入/FP32输出，--fp16 --skipInference，PASSED，文件约14M；构建时长未提供）。原模型包未覆盖；根据原v8配置及SDK模板生成manifest，沿用已验证的参数/语义Tensor名、filter_then_topk、单位model_to_ego及velocity_semantics unavailable。实际推理成功进一步证明该设备上aarch64_cuda12.8 libspconv与CUDA12.6的这组运行链路可执行，不是全部厂商兼容性认证。

| PCD | 点数 | 读入及解析 ms | Infer ms | 检测数 |
|---|---:|---:|---:|---:|
| test1.pcd（Binary XYZ） | 129172 | 8.822557 | 30.949274 | 8 |
| test2.pcd（Binary XYZ） | 129037 | 13.225276 | 65.675228 | 11 |
| test3.pcd（ASCII XYZ Float32 + UInt8 intensity/has_intensity） | 137568 | 126.178558 | 74.492378 | 6 |

单实例初始化396.454 ms，3/3成功且均非空，累计25个检测，公共类别分布bi=12,ped=9,tri=0,car=3,sight=1。三帧Infer P50 65.6752 ms，P95/P99均74.4924 ms；仅首帧预热3次，每个不同场景只测一次，不能作为稳定性能百分位或与x86不同样本直接比较。时间戳未从文件名推断，全部为0。输出速度均null，符合当前manifest。

真实模型和PCD两种输入文件格式已通过烟测；同次Head CPU/GPU、真实Host/Device对照、同样本重复测量、设备频率/温度、100帧共同数据集、独立精度与长时运行仍待验收。不能从当前日志确定耗时瓶颈，不能将25个检测当作真值。

## 用户实机：Orin新旧实现A/B稳定性能（2026-12-01）

用户日志，旧性能基线为 `lidar-inference-tool` 的 `feat/jetpack6@eaafddcae0ef8d6f0b2eb89bccf4b35be6866fa2`（与迁移来源9e7d2f7分叉，不能替代来源基线），新SDK构建为abc32d1。MAXN_SUPER，旧版perf_debug_tool的ForwardNms计时（含NMS、SCN与Head，不含文件读取；开启分段计时），新版公开Infer墙钟计时；各样本预热20次、测量100次。旧版读取PCD转五维Float32，新版使用按已知PCD header转换的同源五维BIN（XYZ补0/0）；尚未核对实际入口内存逐字节一致性。两个独立进程使用相同SCN/Engine文件，libspconv软链接均解析至aarch64_cuda12.8，SHA256一致。旧Protobuf 3.8与新3.12.4、计时边界和固定运行顺序仍有差异。设备状态日志已由脚本尝试采集，具体温度/频率未提供。

资产SHA256：
- SCN：85f5c45437e9947dc0ef7b9de60be31d6694bc6774c1fa658617c53ebe592683
- 本机Head Engine：d2fb6c3364225b54f6c07e93540391e47112818021d927f9ab387fa319e0fe8f
- ARM64 libspconv：8fc56961f4bf2785193a358a3b068b9cd5844390a2bad460e8311cc7f5d5a51a

| 样本 | 点数/范围内点数 | 旧voxel_count（单次） | 旧P50 ms | 新Host P50/P95/P99 ms | 新Device P50/P95/P99 ms | Host P50差异 |
|---|---|---:|---:|---|---|---:|
| test1 | 129172/74071 | 37422 | 29.0506 | 29.8157/30.0743/30.2746 | 29.4433/29.7062/29.7508 | +2.63% |
| test2 | 129037/83327 | 41133 | 30.7428 | 31.4406/31.7401/31.8187 | 31.0052/31.3158/31.5323 | +2.27% |
| test3 | 137568/87754 | 34950 | 27.4797 | 28.2221/28.5143/28.5883 | 27.8043/28.0855/28.3061 | +2.70% |

三个P50算术均值：旧29.0910 ms、新Host29.8261 ms（+0.7351 ms/+2.53%）、新Device29.4176 ms（+0.3266 ms/+1.12%）。不是合并300次测量的P50。Device输入预先上传，不与旧Host视为相同输入边界。旧SCN+Head的P50分别26.1686、27.7354、24.5441 ms，为主要开销；新SDK尚无分段计时，不能认定差异来自CPU NMS或任一阶段。三样本Host回归均低于建议5%调查门槛，初步未见显著稳态回归；这不是已批准的产品性能验收标准。此前首帧预热后跨场景单次65~74 ms高延迟未在本轮同帧充分预热测量复现，冷启动、跨帧尾延迟和持续运行需独立调查。

新版Host/Device最终输出各帧均为8/11/6个检测；仅数量相同且可观察到框近似，不等于执行Host/Device正式容差比较，旧perf工具的decoded_candidates不是最终输出。下一步用旧infer_debug_tool与新公共API直接输入同一五维BIN导出最终检测及公开API计时；进行逐类一对一框/分数对照，并执行Orin同次Head及--verify-inputs验证。独立训练参考及两平台共同100帧、安装、多实例/长时及功耗温度仍未验收。

## 用户实机：Orin真实解码通过，Host/Device最终框对照失败（2026-12-01）

沿用abc32d1编译产物、同一Engine/SCN/libspconv和A/B生成的五维BIN。test3同次真实Head CPU/GPU decode parity passed。旧feat/jetpack6@eaafddc公开API对test1.bin预热20次、测100次，P50 28.892 ms，P90 29.207 ms，最终7个检测。新版上次同源输入最终8个检测，本次新SDK --verify-inputs 在预热前执行一次Host和一次Device，报 unmatched box/class/score/velocity（非count mismatch）；脚本非零停止，未生成成功的新最终JSON或公开API性能结果，test2/test3对照未执行。旧7与先前新8的差异不是本次同次最终输出对照，需重新导出匹配。不能判定具体原因；原子体素采样、浮点求和/稀疏顺序、数据路径及匹配逻辑均需排查。严禁直接放宽容差或将同次Head通过作为最终结果通过。新增示例层诊断模式保留同实例Host/Host、Device/Device及Host/Device重复输出；未改变算法或容差，实机诊断待执行。

## 用户实机：Orin重复推理与跨类别NMS差异（2026-12-01）

用户已更新至ca89bce并成功重编译诊断Demo，核心算法未变。三样本分别预热Host/Device各20次、测20轮交替顺序，共120条JSONL输出。以下为原有严格容差/贪心一对一匹配的失败计数，不是漏检率；实际JSONL尚未提供。

| 样本 | Host/Host（相邻） | Device/Device（相邻） | Host/Device（同轮） |
|---|---:|---:|---:|
| test1 | 0/19 | 0/19 | 1/20 |
| test2 | 0/19 | 0/19 | 0/20 |
| test3 | 4/19 | 1/19 | 2/20 |

test1失败时两边均8框；test3失败时两边均6框。相同输入类型也存在不匹配，不能将全部失败归因于Host/Device路径；仍须分析具体字段、体素饱和/索引顺序、FP16均值及SCN计算顺序，不能证明任一为唯一根因。未放宽容差。正式输入一致性仍未通过。

test1旧版公开API（feat/jetpack6@eaafddc）7框 vs 新版前次输出8框，六个框类别/位置基本对应，差异集中于旧bi（score .741674，xy 11.5254,-1.90898）与新两个ped（.970632195，xy 10.9224615,-1.6980468；.919353426，xy 11.4886723,-1.89570308）。这些来自不同前向的最终输出。已核对旧来源9e7d2f7及Orin旧基准eaafddc的ApplyPreMaxsize均在候选数<=pre_max时跳过分数排序；旧GPU CopyToHost按task拼接，分组/类别阈值筛选保持输入顺序，旧GPU NMS按输入索引优先保留。新CPU NMS组内始终按分数降序、同分按ordinal，故跨task抑制取舍存在明确语义差异。

将上述三个公开框构成独立小fixture，使用现有SDK Overlap实测IoMin(bi,pedA)=0.884844、IoMin(bi,pedB)=1、IoMin(pedA,pedB)=0（原阈值0.3）。同一组候选若低分bi先保留会抑制两个ped；分数优先保留两个ped并抑制bi，足以解释观察到的7/8差异机制。新Core回归测试固定该fixture并检验三个输入顺序都保留两个高分ped；本地GCC严格Release和Clang ASan/UBSan通过。这是使用不同前向的框做的机制复现，不代表已从同一次真实Head证明全部新旧差异、更不代表哪种检测符合真值。仍需实际候选/训练参考对照。保持分数优先策略，未增加旧排序兼容模式或修改算法/阈值。

## 用户实机附件离线分析：完整重复输出及同次真实候选（2026-12-01）

输入为用户上传 orin-centerpoint-diagnostics.tar.gz（input-diagnostics.8BVjoV / api-check.7VvXRD）。助手实际用Python读取并分析120条重复输出、test1同次CPU/GPU候选TSV和36份Head Float32张量（均有限）、旧公开API result.json。没有在Orin执行额外前向。该附件不含每轮体素/SCN/Head捕获，无法定位上游数值波动起因。

- 120条均可解析，test1/test2/test3各40条且始终分别8/11/6框，共1000框；同类中心距离最小一对一匹配无类别/数量变化，速度null。按Float32近似复现原C++容差及贪心匹配，174组（114组相邻同类型，60组同轮跨类型）8组失败，与实机日志一致；用同类别中心距离最小分配复核同样失败。
- 174组最大绝对差：XYZ分别0.000391/0.000391/0.000488 m，LWH分别0.000960/0.000839/0.000839 m，Score 0.000904，Yaw 0.001675129 rad（约0.0960度）。全部8组、9个匹配目标超限字段仅Yaw（原1e-3 rad）。涉及test1 bi中心约(3.371,-1.823)，test3 ped中心约(-6.289,-3.687)、(-3.637,-3.543)。
- 扩展为每个样本40条任意两两组合（780组/样本），test1/2/3分别16/22/113组失败，仍仅Yaw。全部组合最大位置单轴0.00061035 m、尺寸单轴0.00191855 m、score 0.00120223、Yaw 0.001675129 rad。原非角度绝对+相对容差全部满足。相邻失败比例/全组合比例不是独立试验概率、漏检率或准确率；不能将test2相邻通过当作完全可重复。

真实test1同次Head CPU/GPU decode均24候选、ordinal/label一致；XYZ差为0，尺寸最大1.1921e-7 m，score最大5.9605e-8，Yaw最大4.7684e-7 rad。按原v8类别阈值过滤为11候选。在离线Python中用独立Shapely多边形求IoMin，按已核对旧task拼接/新版全局分数排序分别重放NMS（自车0.01、组0.3、pre500/post50、final0.3），两份TSV各自均得到旧顺序7框、新顺序8框。同次真实GPU候选ordinal 948（global0 bi .741674066）、5747（global1 ped .970632195）、5748（global1 ped .919353426）；IoMin分别948/5747=0.8851639824、948/5748=1、5747/5748=0。旧顺序保留948抑制两ped；新版反之。重放旧7框与旧实机最终JSON、重放新8框与附件首轮Host均可在原严格字段容差内逐一匹配。此为真实同次候选的排序机制隔离实验，不是运行旧CUDA NMS二进制，不是逐算子同一Head的旧网络对照，也不是独立标注精度证明。

当前结论：test1 7/8框的具体差异已由同次候选排序重放解释，保留现有全局分数优先，不为复现旧结果而恢复task优先。所有观察到的重复超限仅为微小Yaw波动；不改原容差，不据此宣称严格一致性通过。暂不重写体素化/SCN，不以这3帧最大误差倒推生产容差。下一步按需求确定独立数值与应用精度标准，扩大共同实采帧验证，并在确有确定性要求或显著波动时捕获同实例重复体素（按坐标对齐）、SCN稠密特征、Head rot及最终框，定位首个差异阶段。独立精度、跨帧尾延迟、并发、长时/安装验收仍未完成。

## 0.2.0 合入前工具与安装契约收尾

提交 `657d3be6ad4f0489e8524bc52c07334562dd455b` 仅变更CMake消费声明、测试、v8样例、Python离线工具与CI；未改真实算法、公开C++ ABI、阈值、诊断容差。八个新增/修改文件的远程Git blob与本地测试版本逐一核对一致。

| 检查 | 实际结果 |
|---|---|
| 本地GCC Release严格警告Mock / no-backend | CTest 5/5、3/3通过（本地无yaml-cpp开发包，未执行YAML） |
| 本地Clang Debug ASan/UBSan严格Mock | 5/5通过 |
| Mock / no-backend独立安装消费 | 均成功；明确要求CenterPointVoxel组件时，两种包均因预期缺少真实后端而拒绝 |
| v8.0 YAML样例与扩展测试 | 记录实测参数，新增C++测试host语法检查通过；YAML实际加载由Ubuntu22.04 CI执行 |
| Python离线比较工具单元测试 | 4/4通过，覆盖旋转BEV IoU、最大基数一对一关联、Yaw周期、两种JSONL/帧键/错误输入 |
| 用户此前上传的test1实际最终框离线复测 | 旧7/新8，6个匹配，旧独有1/新独有2；匹配框最小BEV IoU 0.999394，最大3D中心偏差0.00024443 m，最大分数差0.00013018 |
| 离线工具CLI非零退出 | --require-all-matched 对该真实差异返回1并保留报告；重复帧返回2 |

离线复测将附件旧result.json与首轮Host结果整理为对应两种序列JSONL的单帧记录，没有重新推理，也不上传原始权重/点云/诊断包。比较门槛默认BEV IoU>=0.5、3D中心距离<=0.5 m，仅用于几何关联；不等于独立精度阈值、不比较速度，既有严格输入诊断原样保留。真实GPU安装后独立消费者仍待用户实机执行（见BUILD_AND_RUN），本地没有CUDA/TensorRT/GPU，不把CPU结果扩展为真实安装验收。

## 独立模型包转换工具（合入前补充）

`tools/convert_centerpoint_model.py` 从实际 v8.0 导出目录读取原参数，生成新 schema 1 manifest/deployment、复制两个 ONNX、调用目标设备 trtexec 重建 Head Engine、写入相对路径 SHA256SUMS。仅支持当前明确的导出契约，不引用原应用或原模型目录；不使用原 plan，不覆盖原目录，不发布失败的包。显式 Ego/变换选择，速度仍 unavailable。

本地 Python 单测 4/4 通过：实测配置 fixture 转换与 v8.0 样例逐字段一致，源参数变化传递，拒绝不支持配置/重复字段/缺失资产/目录覆盖，模拟 trtexec 正常生成/非零失败/未生成 Engine，核对输出 SHA256、独立文件和源目录不变。模拟子进程不代表实际 GPU Engine 构建；新工具真实执行待目标机验证。远程工具及测试 blob 与本地测试源码一致。真实核心算法和公共 API 未改。

构建指南使用独立 libspconv 分发目录；历史来源与验证记录仅用于许可和追溯，不是运行依赖。

## 尚未执行的验收

| 项目 | 原因/要求 |
|---|---|
| CUDA 11.7 / TRT 8.6 严格构建复测 | 修复SYSTEM头文件后未在该组合重新编译 |
| 真实混合类型/非对齐Device输入与多实例 | 实采帧同次Head和Host/Device五维Float32烟测已通过；更多真实数据布局与并发待测 |
| 训练参考Golden Data/旧部署回归 | 未提供已核验参考输出 |
| x86 GPU完整真实模型验收、Jetson Orin | x86构建、GPU合成单测、真实模型非空输出与100帧批量已通过，独立精度/长期稳定性仍未完成；Orin编译/链接及GPU合成单测5/5、真实v8.0模型与3帧原生PCD烟测已通过；同资产三样本稳定A/B Host P50差异+2.27~2.70%；test1/test3同次Head对照通过；重复输入严格比较失败均为Yaw（最大0.001675129 rad，根因未定位）；test1真实同次候选重放旧7/新8框并匹配实测结果，独立精度未完成；跨帧/共同数据集性能、独立精度/持续运行仍待验收 |
| GPU故障、真实多实例并发、长时资源/性能 | 未实测 |
| GPU生产包、DEB正式发布 | 尚未验收，不发布 |

## 复现本地可执行检查

```sh
cmake -S . -B build-mock -DPERCEPTION_BUILD_MOCK=ON \
  -DPERCEPTION_STRICT_WARNINGS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-mock -j
(cd build-mock && ctest --output-on-failure)

cmake -S . -B build-empty -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF \
  -DPERCEPTION_STRICT_WARNINGS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-empty -j
(cd build-empty && ctest --output-on-failure)
```

硬件命令见CENTERPOINT_VOXEL.md。平台验收须记录成功/失败/跳过、模型及依赖版本；不能用接口编译、CPU Mock、stub检查或同源数学对照代替独立模型正确性。
