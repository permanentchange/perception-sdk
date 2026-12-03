# 验证状态（v0.3.0 发布候选）

以下记录已实际完成的验证与尚未通过的发布条件。**版本号更新不等于新包已通过测试**：下表的 Orin 技术验证均来自变更版本号之前的源码提交 `8f0c931`。正式 `0.3.0` 二进制需在最终提交上重新构建并复验。

## 已验证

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
2. **部署验收**：实际安装最终 DEB，在目标安装路径检查 ELF / 动态依赖和独立消费者；BEVFusionDet-only、CenterPoint-only 等可选打包组合须按宣称支持范围验证。x86_64 的本次发布候选仍需复验。
3. **模型和运行质量**：带标注集/训练参考的数值与精度、真实外参/同步、较长序列、多实例、内存/热状态及故障恢复需要另行验证。CenterPoint 在部分既往严格重复对照中出现过 Yaw 容差问题，不能把既往烟测当作最终精度验收。
4. **许可及发布资产**：确认项目 LICENSE、改编源码、内置 libspconv 二进制及 Xtreme1 测试数据的公开再分发权限；确认维护者信息、发行包哈希和版本来源。授权不明确前，不应直接公开发布二进制或测试数据。
5. PR 经审查并合并到 `main` 后，再由发行提交创建 `v0.3.0` Tag 与 Release；本次版本准备不提前打 Tag。

具体命令参见 [构建](BUILD_AND_RUN.md)、[打包](PACKAGING.md)、[Benchmark](BENCHMARK.md)。
