# 验证状态

SDK 0.4.0。只把实际执行的项目记为 PASS/FAIL；SKIP 与 NOT RUN 均不代表通过。下述证据绑定对应源码、模型、平台及输入，不能替代当前版本发布验收。

## 自动回归与实机覆盖

| 项目 | 已有证据 | 验收边界 |
|---|---|---|
| CPU 编译、公共/模块契约、Python 工具、Mock/no-backend、安装组件 | [CPU contracts #81](https://github.com/permanentchange/perception-sdk/actions/runs/49749596343) PASS，源码 `29187bf` | CI 不执行真实 GPU 推理 |
| CenterPointVoxel / GRAE / BEVFusionDet 全后端 Release | [0767ffbd](https://github.com/permanentchange/perception-sdk/commit/0767ffbd46b349da64ba3ecf598bf1c0f635fdcc)，RTX 4090 和 Orin 均 30 CTest PASS、2 SKIP | 跳过两个联合链路；不是最新源码完整回归 |
| BEVFusionDet 融合图像预处理 | NOT RUN：新版直接采样需重新验收 CPU/GPU、OpenCV 估计内参与真实检测 | 不继承旧路径精度或性能结论 |
| BEVFusionDet 点云坐标配置 | NOT RUN：公共 C++/YAML 字段改名、离线迁移与 Recording 独立点云坐标支持已更新，构建及回归待执行 | 静态检查不代替配置、几何、工具链及真实推理测试；验证入口见 [BEVFusionDet](BEVFUSION_DET.md#3-runtime-配置和输入) |
| BEVFusionDet 原图像预处理（历史基线） | `e8ef8ef` x86_64：OpenCV 对照、Host/HostPinned GPU ROI Remap 和预处理 Tensor 比较通过；维护者报告修复后 32 PASS、2 SKIP | 工作树 dirty；仅覆盖相应测试输入 |
| 稀疏容量计划 | 主机穷举差分、边界/回退、ASan/UBSan PASS | 主机测试不代替真实 CUDA 动态容量拒绝/恢复测试 |
| 普通安装与组件隔离 | CPU 安装/ELF/CPack 夹具 PASS；x86_64 BEVFusionDet V2 历史普通安装独立消费者通过（[0c5e080b](https://github.com/permanentchange/perception-sdk/commit/0c5e080b51aa6ffcd4bdf5489d3b241d2c618cd3)） | 当前真实 DEB/apt 安装及全部后端组合未验收 |
| GRAE 共享 SDK Demo、三套 benchmark/可视化 | NOT RUN：应用执行模式、元数据适配、报告及视频输出已更新 | 尚未编译、运行测试、执行真实推理或视频编码；不继承历史私有 benchmark 的验证结论 |
| 检测 + GRAE | CenterPoint 静止自车三帧链路历史烟测通过 | 当前 V2 联合链路、真实移动自车/MOT：NOT RUN |

参考平台：RTX 4090 SM89 CUDA 12.8.61 / TensorRT 10.3.0.26；Orin SM87 CUDA 12.6.68 / TensorRT 10.3.0.30。完整原始日志及对应测试结果保留于测试机和 Git 版本记录。

## BEVFusionDet V2：真实模型与性能

模型：BF1111 exp20261111 epoch50 V2 源包，export.yaml SHA256 `f9e8a8b814d52e6f3e105408fa2f3a74cef8a7fd15567dc1f1b2fb228f663865`。训练侧参考检查和 SDK 源包契约检查通过；训练原模型本身存在重复输入的 Sparse Depth/Query 差异。历史 C++ 原始输入严格整链 FP32 和 FP16 未达到参考门槛，当前包的严格整链尚未重新确认；不能以功能烟测替代数值通过。

维护者提供 Orin 最新 GPU 稀疏容量路径的真实 Recording `80e4d4d8` 日志：FP16 mixed、五路原始鱼眼、score threshold 0.3。表中为串行 Infer wall（毫秒），Single 200 次同帧、Sequence 205 次、Profile 205 次；点数约 13.3 万。

| 模式 | Mean | Std | P95 | P99 | FPS |
|---|---:|---:|---:|---:|---:|
| Single | 54.0601 | 0.9814 | 55.5072 | 55.8399 | 18.50 |
| Sequence | 53.7365 | 0.9360 | 55.3573 | 56.1279 | 18.61 |
| Sequence + Profile | 54.2485 | 1.1042 | 55.8721 | 56.0746 | 18.43 |

Profile 中 `gpu.sparse_capacity_check` Mean 0.0693 ms，无独立 CPU 精确容量/坐标下载阶段；GPU Camera Encoder 36.0730 ms，LiDAR SparseEncoder 33.8077 ms（区间可能重叠）。Sequence 检测数 1–4，维护者已检查此前优化版本的可视化结果；最新 GPU 容量路径运行成功，不等于严格数值验证或 GT 精度通过。报告目录标签仍为 `benchmark-b1249d1`，实际构建 SHA 未随此次日志确认，不将其标为该提交或当前 main 的完整回归。

RTX 4090 的早期同 Recording V2 FP16 Sequence 记录：Mean 32.2599 ms、P95 36.7964 ms、P99 38.7828 ms、31.00 FPS。现有记录对应较早的容量实现，不是当前优化后 x86_64 性能值。

## GRAE-3DMOT：真实 Engine 与独立 Update

双平台实机通过 GRAE 公共 API、Spatial/Temporal reference、Geometry 和 Tracking 测试（0767ffbd）；外部 I/O FP32、混合 FP16 Engine，Profile N=1/64/128、M=1/48/256。构造序列不包含检测器、真实自车运动和 MOT 精度。

Orin 优化后维护者提供的 `f7f89fe` Benchmark：10 次预热、100 次 Update、Profiling OFF、实际 N=M。独立 Update 延迟如下。

| N=M | Mean (ms) | P95 (ms) |
|---:|---:|---:|
| 1 | 1.1507 | 1.1840 |
| 8 | 1.4250 | 1.4530 |
| 16 | 1.8293 | 1.8615 |
| 32 | 2.9385 | 2.9894 |
| 64 | 7.6387 | 7.7304 |
| 96 | 18.2907 | 18.4173 |
| 128 | 31.2541 | 31.4158 |

同版本有历史的空检测 15 帧（N=0、M=0..128，Profiling ON）Mean 0.1132 ms、P95 0.2227 ms，不执行网络。当前优化后 x86_64 Benchmark、最新完整实机 CTest 与真实移动自车跟踪均尚未确认。

## 发布前验收

- 干净源码、两个目标平台、计划交付的后端组合重建 Release；完整测试，真实 Engine、检测/跟踪组合和独立安装消费者。
- 目标模型 FP32/FP16 严格参考对照、重复推理和标注精度；CenterPoint 速度语义、BEVFusionDet 原始鱼眼训练一致性、GRAE 真实移动自车和 MOT 分别验收。
- 多实例、容量边界、错误恢复、长序列、内存、温度/功耗与 P95/P99；记录实际构建 SHA、模型资产哈希、配置、平台和输入。
- 真实 DEB/apt 安装、动态依赖及外部消费者；项目许可证、内置 libspconv 与测试数据再分发权限。

执行入口：[构建](BUILD_AND_RUN.md)、[BEVFusionDet](BEVFUSION_DET.md)、[CenterPoint](CENTERPOINT_VOXEL.md)、[GRAE](GRAE_3DMOT.md)、[Benchmark](BENCHMARK.md)、[打包](PACKAGING.md)。
