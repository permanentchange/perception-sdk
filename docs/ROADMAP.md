# 路线图

## 当前版本 0.2.0

| 模块 | 状态 |
|---|---|
| 公共 C++ 数据与接口、Mock | 已实现 |
| CenterPoint-Voxel | 真实后端；双平台烟测与基础安装验收通过 |
| BEVFusionDet（Detection-only） | 真实后端；x86 与 Orin 已有真实推理及 Orin 两帧性能测量，生产精度/长期稳定性待验收 |
| 双平台源码安装、DEB 与版本查询 | 基础验收通过 |
| BEVFusion（Detection+OCC）、GRAE-3DMOT | 接口与 Mock，正式实现待完成 |
| 正式 Release | 未发布 |

实测证据和限制统一见 [VALIDATION](VALIDATION.md)。

## CenterPoint 生产验收

- 使用独立转换模型包，在双平台 DEB 安装环境运行真实模型和公共 API 消费者。
- 确认训练/导出字段、坐标、类别、速度、Top-K；使用共同数据集和参考输出/标注验证精度。
- 定位严格重复推理的 Yaw 超限，不将已知失败计作通过。
- 验证跨帧尾延迟、功耗/温度、长期资源稳定性、并发和 GPU 故障恢复。
- 如需支持 CUDA 11.7 / TensorRT 8.6，重新验证该组合。
- 使用干净工作树打包；核实第三方授权、包校验值及实机记录后发布。

## BEVFusionDet 后续

保留当前五路图像 + LiDAR 的 Detection-only 公共接口与模型契约。阶段 1–4 已完成计算路径优化，5A 已实现实例私有双 Stream 调度；Orin FP16 两帧循环约 53.7 ms/帧（100 次测量，非整系统吞吐）。下一步需确认更大数据集的数值/标注精度、跨实例与长期运行、安装后独立消费，并评估 5A 与单 Stream 的收益及 5B/5C 是否值得实施。不能仅凭 BEV 可视化判定生产精度。

## BEVFusion（联合感知）

准备实际联合 Detection+OCC 模型和训练/导出契约：相机槽位、图像预处理、标定、共享编码与双 Head、张量布局、速度、OCC 网格及类别、是否含时序状态。再实现真实双平台运行及输出验证。仅有普通检测 BEVFusion 权重不能证明支持 OCC。

## GRAE-3DMOT

确认模型权重、检测类别映射、物理速度、连续位姿、运行频率、特征及轨迹生命周期。参考源码为 [GRAE-3DMOT@63def8b](https://github.com/permanentchange/GRAE-3DMOT/tree/63def8bde5e199a4e77fdf4fab76a4b3511fe132)。

适配需核对几何18维、空间19维、时序12维特征、七类 one-hot、四元数分量/符号、输入坐标及速度。参考初始化周期0.5s、按帧 age、空帧和重新建轨行为须与实际权重/频率验证，不直接作为框架规则。

Prediction、Segmentation、Free Space 和 Online Mapping 在实际需求与模型具备后扩展。
