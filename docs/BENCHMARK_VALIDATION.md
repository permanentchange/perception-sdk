# Profiling / Benchmark 本机验证（2026-12-02）

这是 2026-12-02 x86 平台的历史验证快照，后续阶段 1–4、5A 已将多个 CPU 算子迁移到 CUDA 并完成 Orin 两帧运行；最新结构见 [BEVFusionDet](BEVFUSION_DET.md)，后续 Orin 记录见 [验证记录](VALIDATION.md)。以下历史计时不表示当前代码仍在 CPU 执行这些阶段。

分支 `feat/bevfusion-det`，Release 严格警告构建；NVIDIA GeForce RTX 4090（SM89）、CUDA Runtime 12.8、TensorRT 10.3.0.26。详细命令与 GPU/驱动环境保存在各次 `report.json`。使用方法见 [Benchmark](BENCHMARK.md)。

## 构建与功能

| 检查 | 结果 |
|---|---|
| 双算法真实后端 Release 编译 / CTest | 9/9 通过，含 GPU 测试 |
| Mock 严格编译 / CTest | 10/10 通过 |
| 无后端严格编译 / CTest | 8/8 通过 |
| Python benchmark 与既有模型配置/输入准备/结果比较测试 | 18/18 通过 |
| CenterPoint PCD 单帧 / 四帧序列 | Host 成功；单帧 Device 成功 |
| CenterPoint 非标准字段顺序 BIN | `z,y,x,intensity,has_intensity`，Device Pack + Profiling 成功 |
| 空 BIN、零预热、Profiling | 成功，0 点 / 0 检测，未执行 GPU 阶段不填零 |
| BEVFusionDet 两帧 prepared Xtreme1 | 单帧 / 连续序列均成功，默认最终阈值 0.3 |
| 自定义帧 / 阈值 / 零预热 | 第二帧阈值 0.9 成功，0 检测 |
| 报告 | 终端表、JSON、逐次 CSV 与原始检测 JSONL 均生成；独立目录保留历史 |

C++ 计时测试覆盖默认关闭、CPU/GPU 同名阶段累计、快照所有权、失败状态重置、线程隔离、Event 跨调用复用和空体素路径。Python 测试覆盖统计公式、CSV 转义/缺失阶段、独立目录、CLI 选择与配置不变性。

CenterPoint 本机已有 Engine 无法由当前 TRT10.3 反序列化，故使用已有 ONNX 构建了本次本地验证的兼容 Head Engine，位于 `test_outputs/centerpoint_voxel/prepared/head.engine`，原资产未修改。没有重新导出模型或改动原算法。BEVFusionDet 直接复用既有模型与 prepared 数据。

## 性能与开销

首先对五种情形各做 off/on/on/off 四轮，**每轮预热 10 次、正式测量 100 次**，共 2,000 次正式 Infer：CenterPoint Host 单帧、Device 单帧、Host 四帧序列，以及 BEVFusion 单帧、两帧序列。初始化观察值：CenterPoint **305.5–383.2 ms**，BEVFusion **517.6–581.4 ms**。

独立进程轮次存在运行波动，BEVFusion 的均值开关差异在 -3.16% 至 +4.80% 之间，不能当成确定的计时开销。因此补做同一实例内的配对测量：两种开关各预热 10 次，每组固定同一帧，交替 off/on 与 on/off 顺序，各正式测量 100 次。下表为配对数据；输入读取、预上传、快照复制与报告写入都在计时之外。

| 情形 | Off Mean ms | On Mean ms | Off P95 ms | On P95 ms | Off / On FPS | 均值差异 |
|---|---:|---:|---:|---:|---:|---:|
| CenterPoint Host 单帧 | 3.006 | 3.031 | 3.125 | 3.152 | 332.68 / 329.93 | +0.83% |
| CenterPoint Device 单帧 | 2.649 | 2.667 | 2.659 | 2.679 | 377.55 / 374.98 | +0.68% |
| CenterPoint Host 四帧序列 | 2.928 | 2.947 | 3.033 | 3.054 | 341.56 / 339.28 | +0.67% |
| BEVFusion 两帧序列，threshold=0.3 | 87.486 | 87.611 | 94.242 | 90.210 | 11.43 / 11.41 | +0.14% |

这是本机当前运行条件下的观察结果。独立进程测试完整统计见各次 JSON/CSV，配对测试完整 Count/Mean/Std/Min/Max/P50/P95/P99 见本机 [paired/summary.json](../test_outputs/benchmark_validation/paired/summary.json)。配对测试使用复用 demo 输入加载器的本地验证程序，源码和逐次数据也保存在该目录，不增加正式 SDK 工具入口。

BEVFusion 的主要耗时在 CPU 图像预处理（约 28–30 ms）、Sparse Capacity Check（约 23 ms）、Voxelization/VFE（约 15 ms）和 Pooling Plan（约 11–12 ms）。GPU Camera Encoder 与 CPU Geometry/Pooling Plan 存在重叠，不能累计为完整 Infer。未修改这些计算流程。

## 检测一致性

四轮独立进程测试分别比较 off/off、on/on、两组 off/on；另比较配对测量的 off/on。所有对照均按同类框一一关联（BEV IoU ≥0.5、中心距离 ≤0.5 m），**没有丢框、增框或检测数量变化**。

- CenterPoint 原有原子体素化仍有微小非确定性。配对开关对照的最大中心差异约 **0.000473 m**，最大尺寸分量差异约 **0.00105 m**，最大分数差异约 **0.00103**；与重复 off/off、on/on 的量级接近，数值检查满足 `1e-3 + 1e-3 * max(abs(a),abs(b))`（yaw 差异 <1e-3 rad）。
- BEVFusion 配对对照最大中心差异约 **0.0000632 m**、最大分数差异约 **0.0000133**，同样处于重复推理的差异范围内。

独立轮次的对照及对应报告路径见本机 [validation 汇总](../test_outputs/benchmark_validation/validation-pkwkmyw4/summary.json)。测试输出被 git 忽略，不随仓库分发。

## 安装脚本验证

- x86_64 默认双后端：真实编译和隔离安装成功，CTest 9/9；已安装的独立 CenterPoint 与 BEVFusionDet 消费者均用真实测试数据推理成功，各输出 6 个检测。
- x86_64 `--package`：双后端 DEB 成功生成；解包检查包含 BEVFusionDet 组件、Profiling 头文件，libspconv 以库名链接，RUNPATH 保持相对安装路径。
- 复用上述构建目录并设置 `PERCEPTION_ENABLE_BEVFUSION_DET=OFF`：重新安装成功，版本信息仅含 CenterPointVoxel，CTest 9/9，确认后端开关不会继承旧 Cache。
- 预检覆盖从仓库外调用、仅 CenterPoint、无效开关、错误 GPU 架构及 TRT 版本；ARM 模拟检查确认 SM87、ARM64 libspconv、CenterPoint ON / BEVFusionDet OFF。模拟检查不代表 ARM 原生编译或实机推理通过。

本机安装日志和检查结果在 `test_outputs/install_validation/`。安装选项见 [构建与安装](BUILD_AND_RUN.md)，普通安装与 DEB 均保留原入口。

## 未覆盖

本次 2026-12-02 记录对应当时旧版平台限制，未在 Orin 或其他 GPU/TRT 组合实测。其后已放开 GPU SM、CUDA 精确版本及 TensorRT Patch/Build 限制，并在 Orin 完成 BEVFusionDet 两帧真实推理与性能测量。长序列一次性预加载需要相应主机/显存容量，可分批测试。结果为性能和开关一致性检查，不是标注集检测精度评估。
