# GRAE 公共 ITracker 示例

[SDK API] 示例通过 `<perception/grae_3dmot.hpp>` 的配置加载器、工厂和 `ITracker` 执行真实 TensorRT 跟踪。启动时加载一次 Engine，连续调用 `Update`，打印当前 Ego 输出，最后检查 `Reset`。所有 Status 均检查。

[EXAMPLE ONLY] 三帧检测、自车位姿及参考系名称在示例中构造，仅用于接口烟测。[APP INTEGRATION] 实际应用应替换为时间、sequence_id、Ego frame_id 完全一致的检测与 Context，并提供有效 EgoPose。同一实例串行调用。输入错误可修正后重试，`InvalidState` 需重建实例。

使用仓库构建的真实 GRAE SDK：

```bash
build/grae/grae_3dmot_demo models/grae_3dmot/deployment.example.yaml
```

完整编译及 Engine 软链接准备见 [GRAE 文档](../../docs/GRAE_3DMOT.md)。安装后也可单独构建，不需要私有头文件、YAML、CUDA 或 TensorRT 开发头文件：

```bash
# 此环境变量也供链接器定位 SDK 的间接 TensorRT 动态依赖
export TRT_ROOT=/path/to/TensorRT/targets/x86_64-linux-gnu
export LD_LIBRARY_PATH="$TRT_ROOT/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# 安装到单独前缀，避免覆盖其他 SDK 安装
cmake --install build/grae --prefix "$PWD/build/grae-install"
cmake -S examples/grae_3dmot -B build/grae-consumer \
  -DCMAKE_PREFIX_PATH="$PWD/build/grae-install"
cmake --build build/grae-consumer -j8
build/grae-consumer/grae_3dmot_consumer models/grae_3dmot/deployment.example.yaml
```

`find_package(Perception 0.3.0 EXACT CONFIG REQUIRED COMPONENTS GRAE3DMOT)` 拒绝 no-backend/Mock 包。程序仅链接 `Perception::perception`；部署时共享库仍需可找到匹配的 CUDA/TensorRT 运行库及 Engine。示例不执行检测器推理，也不承担模型精度验收。

性能测量独立于本三帧接口烟测，见 [Profiling / Benchmark](../../docs/BENCHMARK.md#grae-3dmot)。
