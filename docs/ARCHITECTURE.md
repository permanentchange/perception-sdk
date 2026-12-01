# 总体架构

状态：0.2.0 源码集成候选。CenterPoint 已在 x86 与 Orin 真实运行，作为后续 BEVFusion/GRAE 接入基础；独立精度、长期运行、完整生产验收及跨算法 API 最终冻结仍未完成。

## 原则与分层

**统一数据表达，不统一算法决策；优先解决真实问题，不建设假设中的通用框架。**

外部应用 → 公共 C++ API/数据 → 具体算法 → 必要的 CPU/CUDA/TensorRT/稀疏卷积组件。

公开三个执行边界：`ILidarDetector` 接受点云并输出 Detection；`IBEVFusion` 接受 FrameBundle 并固定输出 Detection+OCC；`ITracker` 接受 Detection+FrameContext。不要求共享万能基类，不暴露模型中间特征或底层算子接口。

CenterPoint 源码选择性改编旧部署实现：重组字段适配、voxelization、稀疏编码、TensorRT Head、解码和 NMS；不链接旧 `libinference.so`，不保留旧 C API 中转链。几何、候选属性和框架错误行为按新契约修正。仅在第二个实际使用者出现时继续提取通用组件。

## 实例、内存与错误

一个对象对应一个运行实例。模型、Stream、ExecutionContext、工作区由实例持有；无全局调度器或会话管理器。创建成功后可调用，RAII 销毁。同实例全部操作由调用方串行，跨实例并发需验证依赖库约束。

输入为非拥有式只读 View，外部保证正确地址及同步；正常或可恢复返回后不再借用输入。输出独立持有，不因下一帧或实例销毁失效。GPU 资源在对应设备释放，不主动执行全局 cudaDeviceReset。设备级致命错误可能需要外部进程恢复，不能承诺该环境下继续正常使用 GPU 或完成所有清理。

公共 Status 区分输入问题、实例失效、设备级致命错误；具体行为以 API_SPEC 为准。不能用空结果掩盖执行失败。外部决定业务降级，SDK 不主动 abort、exit 或重启进程。外部二进制库内部错误行为仍需核验。

## 配置与模型

YAML 加载为具体算法的强类型配置。公共配置只公开必要的部署字段；模型 manifest 明确 Tensor 名称、数据布局、字段语义、类别映射及算法参数。未知字段和冲突配置报错，不隐式猜测。

模型固有属性与部署覆盖分开；训练和 Engine 构建在 SDK 外部。Engine 和依赖分别适配平台。旧模型文件优先复用，旧 YAML 则明确转换，不长期维护两套配置解释。

## 构建与交付

单仓库、正式单 SDK 共享库 `libperception.so`，内部模块化。Mock 与正式构建互斥、安装前缀分离；Mock 名称 `libperception_mock.so` 且外部消费显式 opt-in。正式未实现的工厂返回 NotSupported，不链接 Mock。

CMake 3.22、C++17。启用 CenterPoint 才查找 CUDA/TensorRT/yaml-cpp/Protobuf/libspconv。公共头文件无第三方类型；私有代码符号隐藏，仅公开 API 导出。第三方动态依赖仍存在，并不属于“一个库即可在任何机器独立运行”的承诺。

libspconv 使用用户配套分发目录；CUDA 11→11.4、12→12.8 的选择规则仅针对这组分发包。显式库路径优先，其他主版本不猜测。头文件、parser 和二进制需匹配，生成的 protobuf 文件不入库。SDK 不下载或重新实现 libspconv。

## 质量与冻结

CPU 单元/契约测试、GPU 合成测试、同次网络原始输出 CPU/GPU 解码对比、训练参考回归、安装消费、性能及长期运行共同构成验证；任一层不能替代另一层。

通过真实 CenterPoint 验证后可独立冻结其边界及共享数据，无需等待全部算法。BEVFusion/GRAE 未验证的模型要求继续标记待确认。来源、实现差异和限制见 CENTERPOINT_VOXEL.md，实际执行记录见 VALIDATION.md。
