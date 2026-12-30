# 验证状态

SDK 0.4.0。PASS/FAIL 仅描述实际执行的项目，SKIP 与 NOT RUN 均不代表通过。验证必须绑定源码、模型、平台及输入；历史证据不能替代当前工作树验收。

## 当前待验收范围

| 项目 | 当前状态与边界 |
|---|---|
| 原始 Recording 检测与联合跟踪入口 | NOT RUN：已修改输入索引、PCD 直读、真实 Header、帧选择及结果输出；未构建或执行测试 |
| 检测/跟踪可视化与 MP4 | NOT RUN：保存结果读取及视频流程已更新，未绘图或编码 |
| 公共 C++ API/ABI | 本次输入工具调整未修改公共声明；示例、加载行为及构建组合仍需回归 |
| BEVFusionDet 图像预处理及点云坐标 | 当前直接采样、鱼眼矫正、独立输入坐标及真实检测需要重新验收 |
| 数值精度 | BEVFusionDet 严格原始输入整链尚未确认通过，不宣称冻结参考一致性或 mAP 通过 |
| 跟踪精度 | 真实移动自车、漏检、长断档、MOT 指标及未来多步预测均未获得本次验收；GRAE 不提供多步预测模型 |
| 安装与交付 | 当前真实 DEB/apt、独立消费者、全部后端组合及长时间运行需验收 |

本轮仅做源码、文档和差异静态检查，不能替代编译、CPU 测试、真实 GPU 推理或视频兼容性验证。旧结果目录和旧构建产物不构成新实现的通过证据。

## 历史证据索引

| 范围 | 可追溯证据 |
|---|---|
| CPU 契约、Mock/no-backend、安装组件 | [CPU contracts](https://github.com/permanentchange/perception-sdk/actions/runs/49749596343)，对应源码 29187bf |
| 三个真实后端的双平台基线 | [0767ffbd](https://github.com/permanentchange/perception-sdk/commit/0767ffbd46b349da64ba3ecf598bf1c0f635fdcc)，RTX 4090 / Orin；不包含当前完整联合链路验收 |
| BEVFusionDet 独立安装消费者基线 | [0c5e080b](https://github.com/permanentchange/perception-sdk/commit/0c5e080b51aa6ffcd4bdf5489d3b241d2c618cd3) |

模型、性能原始记录和更早验证过程保留于 Git 历史及对应日志，不在当前操作指南重复。参考环境为 RTX 4090 SM89 CUDA 12.8 / TensorRT 10.3，以及 Orin SM87 CUDA 12.6 / TensorRT 10.3；其他平台组合须单独验证。

## 发布验收

- 从干净源码构建目标后端组合；运行公共契约、输入适配、模块和错误恢复测试，GPU 跳过项不能视为通过。
- 用目标模型验证数值一致性、真实输入检测与连续跟踪；分别评估 mAP/MOT、容量、尾延迟和长时稳定性。
- 验证实际安装库及依赖来源、独立消费者推理和目标平台视频编码；记录源码、资产 SHA256 及完整配置。
- 确认项目整体许可证、第三方二进制及传感器样本的再分发权限。

入口见 [构建](BUILD_AND_RUN.md)、[检测 Benchmark](BENCHMARK.md)、[BEVFusionDet](BEVFUSION_DET.md)、[CenterPoint](CENTERPOINT_VOXEL.md)、[GRAE](GRAE_3DMOT.md)、[检测跟踪](DETECTION_TRACKING.md) 和 [打包](PACKAGING.md)。
