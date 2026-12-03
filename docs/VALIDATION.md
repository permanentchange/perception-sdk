# 验证状态与发布门槛

本页只区分**已提供证据的验证**与**正式发布仍需完成的验证**。历史调优记录保存在 Git 提交历史中，不作为当前版本的使用说明。

## 已有验证证据

| 目标 | 已验证范围 | 不能据此推断 |
|---|---|---|
| CenterPointVoxel | x86_64、Orin 上已有真实模型及合成 GPU 测试记录；Orin 稳态约 30 ms/帧（对应旧版本/既有模型） | 所有场景的 mAP、长期稳定性；旧记录不代替最新提交复测 |
| BEVFusionDet | Orin NX Super，FP32/FP16，五路相机、两帧 Xtreme1，模型阈值 0.3，推理均成功，人工 BEV 可视化无明显异常 | 无真值标注，不代表 mAP 或严格张量逐位一致 |
| BEVFusionDet 稳态测量 | 同两帧循环，预热 10、正式 100 次；Profiling OFF：FP32 **128.04 ms / 7.81 FPS**，FP16 **53.73 ms / 18.61 FPS** | 文件加载、图像解码和初始化未计入；跨批次环境差异未完全隔离 |
| CTest | 先前阶段的 Orin 构建曾报告 10/10 通过 | 不能证明最新源码拆分、安装脚本和所有后续 GPU 测试已通过 |
| CPU 契约 | Mock/no-backend、公共头文件和 CenterPoint/工具的离线回归已有执行记录 | 不代表真实 GPU Engine 正确性 |

上述 Orin BEVFusionDet 性能对应调度修改后、架构整理前的实测源码。后续架构整理和本次发布清理**尚未获得目标机完整复验**。请不要将这些观察值写成新版本的正式性能保证。

## 正式发布前必须完成

1. 在新构建目录和目标环境，对 x86_64 / Orin 的所选真实后端分别执行 Release 编译、`ctest --output-on-failure`，核对 **GPU 测试没有 Skipped**；Mock/no-backend CPU CI 通过。
2. 使用同一组 Engine 与真实输入，在新提交上复测 CenterPointVoxel 与 BEVFusionDet 的检测数量、类别、框/分数及完整 Infer 的 Mean/P95/P99；不只检查可视化图。
3. 对宣称支持的 DEB 后端组合逐一打包、安装，检查依赖、`RUNPATH`、版本和独立 C++ 消费者实际执行；至少双后端及目标平台默认配置应有记录。
4. 使用训练参考或标注数据评估模型精度，确认点云坐标、相机标定、时间同步、类别/速度语义及数值误差。此前 CenterPoint 重复推理中出现过 Yaw 严格容差超限，不能以放宽容差作为验收。
5. 验证长序列、多个实例、功耗/热状态、内存增长和 GPU 故障恢复。不把两帧循环的低方差外推为长期稳定。
6. 确认根项目许可证、内置 libspconv 源码/二进制许可、改编代码许可和 `tests/data/bevfusion/` 数据再分发权限；清理或获授权后再公开发布。
7. 确认源码干净、CMake 构建信息/包版本与发行提交一致，核对 SHA256 和发布文件内容后再打 Tag/Release。

## 如何复验

~~~bash
# 先在目标平台配置完整真实后端，获取脚本输出的 BUILD_DIR
bash install_orin.sh --check-only
bash install_orin.sh
ctest --test-dir /absolute/path/to/build-directory --output-on-failure

# Python 离线单元测试，无真实 GPU 依赖
python3 -B -m unittest discover -s tests -p 'test_*.py' -v

# 真正的 Xtreme1 推理及性能工具见算法与 Benchmark 文档
~~~

安装及独立消费见 [构建](BUILD_AND_RUN.md)、[打包](PACKAGING.md)；输入/数值边界见 [CenterPoint](CENTERPOINT_VOXEL.md) 与 [BEVFusionDet](BEVFUSION_DET.md)。
