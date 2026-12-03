# 0.2.0 验证记录

本页记录已执行的验证及其边界。实机结果来自设备终端日志；CPU CI 见对应 Actions。不同源码版本、测试边界和数据集的结果不直接等价。

## 1. 当前基础验收

平台环境见 [构建指南](BUILD_AND_RUN.md#1-依赖)。两台设备均使用 GCC 11.4、CMake 3.22.1、Protobuf 3.12.4 和 yaml-cpp 0.7；Orin 为 Ubuntu 22.04.5、L4T R36.4.3、MAXN_SUPER。

| 项目 | x86 RTX 4090 | Orin NX Super |
|---|---|---|
| 仓库内 libspconv 源码安装（6b78e3a） | 通过，CTest 5/5 | 通过，CTest 5/5 |
| DEB 本机 Release 构建（4177cfe） | 通过 | 通过 |
| DEB 安装 | 通过 | 通过 |
| SDK / DEB 版本 | 0.2.0 / 0.2.0-1 | 同左 |
| 包架构 | amd64 | arm64 |
| 包文件大小（字节） | 11,418,890 | 6,291,824 |
| CUDA / SM | 12.8.61 / 89 | 12.6.68 / 87 |
| TensorRT 头文件版本 | 10.3.0.26 | 10.3.0.30 |
| 构建 Git tree | dirty | clean |
| DEB 动态依赖（ldd -r） | 通过 | 通过 |
| CLI 版本查询 | 通过 | 通过 |
| C++ 版本接口（已安装库） | 通过，退出 0 | 通过，退出 0 |
| 构建目录 CTest | 7/7，0.94 s | 7/7，0.29 s |
| DEB 安装后真实模型 / 独立消费者 | 未验收 | 未验收 |

源码安装基线：`6b78e3a4908955f85d15ba01ce5de57420c1282e`。DEB 基线：`4177cfe164184f541b26aee7b5272dfb3ac5b4a2`。两平台 DEB 依赖的 libspconv 均解析至 `/usr/lib/<arch>-linux-gnu/perception-sdk/libspconv.so`，无 not found、undefined symbol 或旧仓库路径。7 项测试含 version_info、version_cli、pcd_reader、centerpoint_core、unavailable_contract、centerpoint_config、centerpoint_gpu（GPU 实际执行、未跳过）。

构建信息中的 libspconv SHA256：

| 平台 | SHA256 |
|---|---|
| x86_64 | 5e4e58136e7962f23c4e68a869ba0f3ada20502996eefd2a616293d34bc2ae9d |
| aarch64 | 8fc56961f4bf2785193a358a3b068b9cd5844390a2bad460e8311cc7f5d5a51a |

x86 包记录 dirty；随后检查工作树仅有四个未跟踪编译日志，无已跟踪文件差异。日志已移至忽略目录，当前工作树干净；尚无 clean 重新打包记录。Orin 包无需为此重建。正式发布前核对包 SHA256 与来源。

环境隔离：x86 首次源码安装误用了环境变量指定的旧 CUDA 11.4 libspconv，清除覆盖后重新安装、ldd 与 5/5 测试通过。Orin 首次 DEB 构建测试误加载旧本地 SDK，优先选择本次构建目录后 7/7 通过。使用说明见 [构建](BUILD_AND_RUN.md) 与 [打包](PACKAGING.md)，不要混用安装环境。

## 2. CPU CI 与离线测试

[CPU contracts / 46791862880](https://github.com/permanentchange/perception-sdk/actions/runs/46791862880)（4177cfe）已完成，结论 success。Ubuntu 22.04 GCC/Clang CI 覆盖 Mock/no-backend、严格警告、公共头文件、YAML、安装消费者、真实组件拒绝、版本查询、模型转换及结果比较测试、合成 ELF 的 DEB 重定位回归。不包含 GPU 真实模型或真实平台 DEB 构建。

历史 CPU 验证：
- [46600783365](https://github.com/permanentchange/perception-sdk/actions/runs/46600783365)（8f08731）：GCC/Clang Mock+YAML 5/5、no-backend+YAML 3/3，安装消费者通过。
- 本地 GCC Release、Clang Debug ASan/UBSan 严格构建和 Mock 契约通过，无报告的 sanitizer 错误；CPU 环境无 CUDA/TensorRT。
- 离线比较与模型转换各 4/4 单测通过。模型转换使用模拟 trtexec，不代表真实转换器在目标机已通过；旧真实 Engine 重建由独立命令完成。

## 3. 历史真实模型烟测（2026-12-01）

真实推理证据早于 DEB 打包，不能替代安装后真实模型验收。

### x86 RTX 4090

初次完整 GPU 构建基线 e4c3afb，CTest 4/4（含合成 GPU 测试）。真实 v8.0 单帧基线 7c45ee9；TRT10.3 Head 为 FP16 [1,256,40,60] 输入、36 个 FP32 输出。后续 100 帧复验针对候选 7ac9628，实际完整 Git commit 与资产 SHA256 尚未归档。

| 检查 | 结果 |
|---|---|
| 96,183 点 XYZI（补 flag=1） | 成功空检测；同 Head 12 个候选 CPU/GPU 对照通过，0 个候选通过类别/最终阈值 |
| 137,472 点实采 PCD（1788072717489226559.pcd） | 3 个 sight 检测 |
| Head Engine 重建 | 13.1245 MiB，12.2512 s；加载成功 |
| 原生 PCD 单帧复验 | 初始化 294.923 ms，Infer 3.060774 ms |
| 同 Head CPU/GPU 与 Host/Device 对照 | 实采帧通过 |
| 原生 PCD 批量 | 100/100 成功，53 非空、47 空，146 个检测 |

100 帧类别 ID 数量：0:10、1:57、2:0、3:57、4:22。设备为 RTX 4090，物理 GPU 4 映射逻辑设备 0。

| Infer 场景（ms） | P50 | P95 | P99 |
|---|---:|---:|---:|
| 同帧 Host，预热3/测100 | 3.03711 | 3.05569 | 3.06073 |
| 同帧 Device，预热3/测100 | 2.68766 | 2.70004 | 2.70371 |
| 不同场景100帧 | 3.04414 | 3.20769 | 3.48927 |

Device 不含预先上传；Infer 不含 PCD 解析或初始化。100 帧运行成功率不是检测精度。CUDA 11.7 / TRT 8.6 的早期构建失败于第三方头文件严格警告，修正 SYSTEM 后未复测该组合。

### Orin NX Super

基线 `abc32d18c331dbd7a1cfd9f023e7101a4a6b3a41`，真实后端构建、ldd -r、CTest 5/5 通过。系统 Protobuf 3.12.4 与旧 /usr/local 3.8 共存，使用独立构建路径隔离。匹配本机 TRT10.3 Engine 重建并加载成功。

| PCD | 点数 | 读取/解析 ms | Infer ms | 检测数 |
|---|---:|---:|---:|---:|
| test1（Binary XYZ） | 129172 | 8.822557 | 30.949274 | 8 |
| test2（Binary XYZ） | 129037 | 13.225276 | 65.675228 | 11 |
| test3（ASCII XYZIH） | 137568 | 126.178558 | 74.492378 | 6 |

3/3 成功且非空，初始化 396.454 ms，累计 25 个检测（bi=12、ped=9、tri=0、car=3、sight=1），速度均缺失。仅首帧预热 3 次；三帧各测一次，不代表稳定百分位。

实测 Orin 资产 SHA256：

| 资产 | SHA256 |
|---|---|
| SCN ONNX | 85f5c45437e9947dc0ef7b9de60be31d6694bc6774c1fa658617c53ebe592683 |
| Head ONNX | b3f63f35c323d34bb52382f540e96635d694bfcb5a8d02008ab815d220d3fe4b |
| Head Engine | d2fb6c3364225b54f6c07e93540391e47112818021d927f9ab387fa319e0fe8f |
| libspconv | 8fc56961f4bf2785193a358a3b068b9cd5844390a2bad460e8311cc7f5d5a51a |

v8.0 参数保留原阈值、范围、字段、网格、类别与分组；model_to_ego 单位变换为当时的模型坐标假设，velocity_semantics 为 unavailable。与 x86 资产字节一致性尚未核对。

## 4. Orin 历史稳态 A/B

旧基线 `lidar-inference-tool/feat/jetpack6@eaafddcae0ef8d6f0b2eb89bccf4b35be6866fa2`，新基线 abc32d1。同 SCN/Engine/libspconv；每样本预热20、测100，MAXN_SUPER。

| 样本 | 范围内点数 / 旧体素数 | 旧 P50 ms | 新 Host P50/P95/P99 ms | 新 Device P50/P95/P99 ms | Host P50差异 |
|---|---|---:|---|---|---:|
| test1 | 74071 / 37422 | 29.0506 | 29.8157/30.0743/30.2746 | 29.4433/29.7062/29.7508 | +2.63% |
| test2 | 83327 / 41133 | 30.7428 | 31.4406/31.7401/31.8187 | 31.0052/31.3158/31.5323 | +2.27% |
| test3 | 87754 / 34950 | 27.4797 | 28.2221/28.5143/28.5883 | 27.8043/28.0855/28.3061 | +2.70% |

三样本 P50 算术均值：旧 29.0910 ms，新 Host 29.8261 ms（+2.53%），新 Device 29.4176 ms（+1.12%）。旧 ForwardNms 与新公开 Infer 计时边界、Protobuf 和运行顺序不同；入口内存未逐字节对照，未取得完整温度/频率记录。Device 不含预上传；无新版分段计时，不能归因某个算子。跨场景 65–74 ms 尾延迟未在同帧充分预热时复现。

## 5. 数值一致性与 NMS

### 同 Head 与重复推理

x86 实采帧、Orin test1/test3 的同 Head CPU/GPU 解码通过。Orin test1 为 24 个候选、ordinal/class 一致，XYZ 差为 0、尺寸最大差 1.1921e-7 m、score 5.9605e-8、Yaw 4.7684e-7 rad。此测试共用解码数学，不是独立训练参考。

Orin 重复诊断（ca89bce，核心算法未改）：每样本 Host/Device 各预热20次、交替20轮，120条最终输出；每次检测数始终为8/11/6。

| 样本 | Host/Host 失败/比较 | Device/Device | Host/Device |
|---|---:|---:|---:|
| test1 | 0/19 | 0/19 | 1/20 |
| test2 | 0/19 | 0/19 | 0/20 |
| test3 | 4/19 | 1/19 | 2/20 |

附件 orin-centerpoint-diagnostics.tar.gz 离线复核：174 组中 8 组、9 个匹配目标超限，均为 Yaw；最大 0.001675129 rad（约0.096°），高于严格 0.001 rad 容差。位置最大单轴差 0.000488 m、尺寸 0.000960 m、score 0.000904，满足原非角度容差。每样本40条任意两两比较（各780组）失败16/22/113组，仍仅 Yaw 超限。失败计数不是准确率或独立事件概率。相同输入类型亦存在差异，尚未定位上游根因；严格一致性未通过。

### NMS 语义差异

同次真实 test1 Head 按逐类门槛留下11候选。独立 IoMin 多边形重放仅改变组内排序，得到旧顺序7框、新分数优先8框，并与相应实机输出匹配。关键候选：

| ordinal | 公共类 | score |
|---|---|---:|
| 948 | bi | 0.741674066 |
| 5747 | ped | 0.970632195 |
| 5748 | ped | 0.919353426 |

IoMin 分别为 948/5747=0.885164、948/5748=1、5747/5748=0，分组门槛0.3。旧实现未超 pre_max 时保留 Task 输入顺序，低分 bi 抑制两 ped；新版按分数优先保留两 ped。当前 Core 回归覆盖该排序。离线最终框比较为6匹配、旧独有1、新独有2（匹配框最小BEV IoU 0.999394，最大中心差0.00024443 m）。解释了该样本的取舍，不等于旧 CUDA NMS 同 Head 执行或标注精度证明。

## 6. BEVFusionDet Orin 实测（2026-12-03，开发分支）

以下记录来自开发分支 `feat/bevfusion-det` 的 Orin NX Super 实机日志，而非历史 0.2.0 DEB 验收。两帧 Xtreme1 点云各约 13.1–13.3 万点，五路图像，阈值 0.3；无标注真值。用户确认 FP32/FP16 的 `*.bev.png` 可视化没有明显异常。两帧检测数量均为 6 / 1，功能调用无失败。

| 版本 / 提交 | FP32 Mean（ms） | FP16 Mean（ms） | FP16 FPS |
|---|---:|---:|---:|
| Orin 初版（02f5f17） | 256.21 | 197.11 | 5.07 |
| 阶段一（a7246f0） | 220.85 | 179.11 | 5.58 |
| 阶段二（7f986b7） | 173.27 | 109.37 | 9.14 |
| 阶段三、四（71eabb1） | 129.36 | 53.92 | 18.55 |
| 阶段 5A（7369182） | 128.04 | 53.73 | 18.61 |

各组为相同两帧循环、预热 10 次、100 次正式测量、Profiling OFF 的完整 Infer 平均耗时（不包含文件读取/模型初始化）；跨轮设备状态差异尚未隔离。阶段三和四分开提交，但实测仅能报告合计收益。5A 与阶段三四的性能近乎持平，不能认定双 Stream 带来可观加速。

已单独提供的阶段一 CTest 为 **10/10 通过**。后续阶段 GPU 专项 CTest 的完整输出尚未统一归档，不能从两帧成功推理推断它们全部通过。尚需目标平台最新源码的独立构建、单后端与双后端 DEB、公共消费者、完整数值/标注精度、长时运行、故障恢复等验证。原严格端到端参考验收仍不能据此改判通过。

## 7. 待验收

| 项目 | 完成要求 |
|---|---|
| DEB 真实模型及独立安装消费 | 双平台实际转换独立模型包，运行安装库的公共 API；记录版本、模型/包校验值与输出 |
| 精度与模型语义 | 共同数据集、训练参考/标注、字段/坐标/类别/速度/Top-K；确认空检测和 NMS 差异 |
| 数值稳定性 | 定位重复 Yaw 超限及饱和采样影响；不降低容差掩盖失败 |
| 性能与可靠性 | 跨帧尾延迟、温度/功耗、长期资源、真实多实例、混合 Device 布局及 GPU 故障 |
| 其他依赖组合 | 按需复测 CUDA 11.7 / TRT 8.6 |
| 正式发布 | clean 构建、第三方授权、包校验值和验收记录；当前尚无 Release |

复现命令见 [构建与安装](BUILD_AND_RUN.md)、[DEB 打包](PACKAGING.md)、[算法诊断](algorithms/CENTERPOINT_VOXEL.md#4-诊断工具)。任何未执行或跳过的测试均不视为通过。
