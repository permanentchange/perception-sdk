# 验证状态

源码版本 0.3.0。此处记录实测证据，不等同于正式发布验收。PASS、FAIL、SKIP、NOT RUN 分别记录；历史提交通过不代表当前源码或模型通过。

## BEVFusionDet V2：2026-12-11

对应实现 [0c5e080b](https://github.com/permanentchange/perception-sdk/commit/0c5e080b51aa6ffcd4bdf5489d3b241d2c618cd3) 的工作区验证记录。环境：x86_64、GCC 11、RTX 4090 SM89、CUDA 12.8、TensorRT 10.3.0.26、仓库 libspconv。只接受含实际 frustum_axes 的 V2；公开 API/ABI 未改变，旧资产未改写。

| 项目 | 结果及边界 |
|---|---|
| BEV-only CTest | PASS 24/24，含 6 项 GPU、非默认规格、稀疏 ONNX 拓扑/容量、PNG 和状态事务 |
| SDK Python discovery | PASS 34/34；模拟构建器不代表真实 Engine |
| CPU/no-backend | PASS 18/18；禁用 CUDA/Protobuf/Python 查找仍可独立编译 CPU Spec/ops |
| BEV 生产构建及普通安装 | PASS；关闭测试/示例，SDK 不依赖 JPEG/PNG/Python |
| 已安装独立消费者 | PASS；minimal 单次、streaming 重复同帧合计 4 次 Infer 无失败，ldd 核对安装前缀；非 DEB 验收 |
| 训练导出侧（外部记录） | PASS 34 项单元测试；原模型及非默认夹具导出 V2；独立 ONNX Runtime 验证有原始推理重复性限制 |
| 原训练模型 FP32 | 三个 Engine built/loaded/executed PASS；两 case 固定输入模块、预处理、几何/Pooling、Query 选择及 Decode PASS；**严格原始输入整链 FAIL**：两帧各替换 1 个 Query 候选，仅替换 libspconv LiDAR BEV 即复现 |
| 原训练模型普通混合 FP16 | built/loaded/executed PASS；多个稠密模块未过严格门槛，整链 FAIL |
| 非默认模型 FP32 | PASS；N=2、C=3、Q=7、XYZ=640×320×40、图像 128×192、不同 mean/std/crop/max_points/max_voxels；正常/禁用 case 模块及严格整链通过；为裁剪权重形成的确定性测试夹具，不代表训练精度 |
| Orin / DEB / V2 检测跟踪组合 / 长时性能 / mAP | NOT RUN（现有记录未提供本轮验收证据） |

当前严格失败需继续定位稀疏 FP16 误差传播与精度策略。不得放宽原有比较门槛、用高分目标较小误差或夹具结果宣称原模型整链等价。构建日志及 validation-report.json 保存在测试环境，未随源码发布；训练侧报告由训练仓库维护。完整原始工作区记录可查上述提交的 VALIDATION.md。

## 历史回归基线（非 V2 验收）

| 源码 / 环境 | 有效证据 |
|---|---|
| [ac3bd329](https://github.com/permanentchange/perception-sdk/commit/ac3bd32903def777b5774a8e47060987e6fe2ce7)，2026-12-04，x86_64 SM89 CUDA 12.8.61 / TRT 10.3.0.26 | CPU/no-backend 17/17、Mock 19/19、CenterPoint-only 18/18、BEV V1-only 21/21、GRAE-only 22/22、联合 29/29、Python 29/29、其他离线工具 17/17，均 PASS。生产目标隔离、普通安装组件契约和独立消费者 PASS。 |
| 同一 x86 基线的检测跟踪链路 | CenterPoint→GRAE 三帧检测 3/2/0、轨迹 3/3/0；BEV V1→GRAE 检测 10/9/10、轨迹 4/4/4。显式静止自车假设；仅验证流程和 ID 延续，不是移动场景 MOT 验收。 |
| [8f0c931](https://github.com/permanentchange/perception-sdk/commit/8f0c931)，Orin SM87 CUDA 12.6.68 / TRT 10.3.0.30 | 双检测器构建及普通安装、CTest 14/14、Python 15/15、BEV V1 两帧 FP32/FP16 真实烟测、ARM64 双后端 DEB 解包与独立消费 PASS；实际 apt 安装未验收。 |
| 同一 Orin V1 Benchmark | 两帧轮转、预热 10、测量 100、Profiling OFF：FP32 Mean 127.87 ms / 7.82 FPS，P95 129.43 ms；FP16 Mean 53.70 ms / 18.62 FPS，P95 55.73 ms。**不可作为 V2 性能结果。** |

完整历史证据保留在 Git 对应版本；不将旧资产路径、临时日志目录或开发阶段命令作为当前使用规范。

## 发布验收项

- 对干净源码、目标平台及所宣称后端组合重建 Release，执行 CTest、Python 测试、实际 Engine 推理、独立消费者与真实 DEB/apt 安装；记录版本、源码/资产哈希与运行环境。
- V2 原模型 FP32/FP16 严格数值、Orin、组合推理、标注精度和性能单独验收。CenterPoint 历史严格重复推理曾出现 Yaw 容差失败；GRAE 的真实移动自车、倾斜框、MOT、Profile 边界及真实设备故障仍需验证。
- 验证多实例、长序列、尾延迟、内存/热状态及故障恢复；GPU SKIP、模拟错误码或无 GT 烟测不是通过。
- 确认项目 LICENSE、改编代码、libspconv 二进制及 Xtreme1 样本再分发权。由维护者在发布验收后创建正式 Tag/Release，不自动发布。

执行方式见 [构建](BUILD_AND_RUN.md)、[打包](PACKAGING.md)、[Benchmark](BENCHMARK.md) 与各算法指南。
