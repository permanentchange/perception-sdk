# 验证状态

SDK 0.4.0。PASS/FAIL 仅描述实际执行的项目，SKIP 与 NOT RUN 均不代表通过。验证必须绑定源码、模型、平台及输入；历史证据不能替代当前工作树验收。

## 当前待验收范围

| 项目 | 当前状态与边界 |
|---|---|
| 完整配置样例 | NOT RUN（推理）：五个独立算法及八个组合提供完整样例，独立跟踪器含两套输入类别表；仅检查 YAML、配置契约、路径脱敏和文档链接，未据此验收模型精度或性能 |
| 算法单文件配置 | NOT RUN：公共强类型模型、独立/组合加载器、部署/迁移、Demo/工具与消费者已调整；仅静态检查，未编译、测试或推理 |
| Python 工具 CLI 规整 | NOT RUN：统一短入口、配置/输入/输出参数和显式输出路径；更新调用与测试源码，仅做静态检查，未运行测试、构建、推理或视频编码 |
| GRAE ONNX→TensorRT 构建工具 | NOT RUN：已增加两个 ONNX 的契约检查、trtexec 构建、动态 Profile、FP32/LINEAR IO 及构建记录；本次仅静态检查，未构建 Engine、运行测试或推理 |
| GRAEKF 与组合链路 | NOT RUN：KF 源码改编、预测/关联/校正闭环、事务与历史、五套入口及构建组件；尚未编译、测试或验证平滑效果、性能和真实 Engine |
| 原始 Recording 检测与联合跟踪入口 | NOT RUN：已修改输入索引、PCD 直读、真实 Header、帧选择及结果输出；未构建或执行测试 |
| 检测/跟踪可视化与 MP4 | NOT RUN：保存结果读取及视频流程已更新，未绘图或编码 |
| 公共 C++ API/ABI | NOT RUN：新增独立 ICVPredictor、两个检测跟踪预测整体接口和拥有式历史/未来结构；公共配置与结果布局改变，消费者需重新编译；尚未编译或验证 ABI |
| GRAE 单文件配置与算法参数 | NOT RUN：已迁移配置、工具和文档，去除额外速度平滑，增加完整历史缓存、关联/生命周期配置及定向用例；未构建、运行测试或验收真实序列效果 |
| 固定检测 + GRAE 组合 | NOT RUN：工厂、联合提交、Reset、类别绑定、组合 Profile、Demo 和报告已更新；定向契约测试源码已补充，未执行测试或真实模型 |
| BEVFusionDet 图像预处理及点云坐标 | 当前直接采样、鱼眼矫正、独立输入坐标及真实检测需要重新验收 |
| 数值精度 | BEVFusionDet 严格原始输入整链尚未确认通过，不宣称冻结参考一致性或 mAP 通过 |
| 跟踪精度 | 真实移动自车、漏检、长断档、MOT 指标及未来多步预测均未获得本次验收；GRAE 本身不提供多步预测模型；新 CV 外推不等同于学习式轨迹预测 |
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

CV 预测与完整历史：NOT RUN。已增加采样/未知速度/边界/失败保留、历史快照、组合预分配/Reset/Profile 的定向用例，以及 CPU-only 构建和安装消费者检查入口；本次未执行编译、测试、GPU 推理或视频编码。
