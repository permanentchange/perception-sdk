# 总体架构

统一数据表达，不统一算法决策。具体算法通过独立 C++ 接口提供，不强制共享万能输入、输出或基类。

~~~text
外部应用
    │ 公共 C++ API / 数据类型
    ├── ILidarDetector  → CenterPoint-Voxel → Detection
    ├── IBEVFusion      → BEVFusion         → Detection + OCC
    └── ITracker        → GRAE-3DMOT        → Tracking
                 算法私有 CPU / CUDA / TensorRT 等组件
~~~

当前仅 CenterPoint-Voxel 提供真实实现；BEVFusion/GRAE 的正式工厂返回 NotSupported，Mock 仅用于接口开发。

## 实例和数据

每个算法对象持有模型、Stream、ExecutionContext、工作区等资源，RAII 管理。调用者串行访问同一实例；跨实例并发仍需验证。无全局调度器、会话管理器或全局 GPU 重置。

输入为只读借用 View，生产端先同步；输出拥有存储。成功或可恢复返回后不再借用输入，失败不覆盖上次结果。设备级致命错误由宿主恢复，不能保证 GPU 正常清理。完整约定见 [API](API_SPEC.md) 与 [数据](DATA_SPEC.md)。

## 模型与配置

部署 YAML 加载为强类型配置，模型 manifest 明确字段、张量、类别、预处理和后处理。配置未知字段或不支持格式报错。模型固有属性与部署参数分开，离线转换工具生成独立模型包；运行时不加载旧配置或其他 SDK。

CenterPoint 链路为字段整理 → CUDA 体素化 → libspconv 稀疏编码 → TensorRT Head → GPU 解码 → CPU NMS。详见 [模型契约](algorithms/CENTERPOINT_VOXEL.md)。

## 构建与交付

正式共享库 `libperception.so`；公共头文件仅依赖标准库，私有符号隐藏。CMake 目标 `Perception::perception`。真实、Mock、no-backend 构建隔离；Mock 共享库名为 `libperception_mock.so`，消费需显式允许。

启用 CenterPoint 时链接 CUDA、TensorRT、yaml-cpp、Protobuf 和仓库内 libspconv。parser/protobuf 生成代码在构建目录编译；不重复实现第三方库。普通安装依赖选定的 libspconv 路径，DEB 包含对应平台 libspconv 并使用相对 RUNPATH。CUDA、TensorRT、驱动与模型仍由部署环境提供。

SDK 版本、构建来源与所选依赖信息可通过 CLI 或 C++ 版本 API 查询。见 [构建与安装](BUILD_AND_RUN.md) 和 [DEB 打包与版本](PACKAGING.md)。

## 验证层次

CPU 契约、GPU 合成算子、真实 Head 解码对照、真实模型烟测、独立安装消费、训练参考/标注精度、性能与长期运行分别验证。覆盖范围及结果见 [验证记录](VALIDATION.md)。
