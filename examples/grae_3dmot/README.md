# GRAE 文件输入 Demo

[SDK API] `grae_3dmot_demo` 链接共享 `Perception::perception`，通过公共配置加载器、工厂、`ITracker::Update` 和 Profiling API 执行真实跟踪。它不执行检测，也不读取后端私有状态。

[EXAMPLE ONLY] JSONL 读取、序列校验、拥有式输入存储、计时和结果输出属于应用代码，不是公共 SDK API。文件输入与输出均属于此应用的职责。

启用真实 GRAE 和 `PERCEPTION_BUILD_EXAMPLES=ON` 后构建 `grae_3dmot_demo`。GRAE-only 不要求启用任意检测器。

```bash
BUILD_DIR=/path/to/build
"$BUILD_DIR/grae_3dmot_demo" --batch \
  /path/to/grae.yaml /path/to/replay.jsonl /path/to/new_results.jsonl
"$BUILD_DIR/grae_3dmot_demo" --benchmark \
  /path/to/grae.yaml /path/to/replay.jsonl /path/to/new_measurements.jsonl \
  --warmup 0 --iterations 100 --profile
```

每行 replay 使用 `record_type: frame`，包含 sequence、id、整数 timestamp_ns/sequence_id、frame_id、ego_pose 和 detections。pose 为匹配帧时间的 `T_reference_from_ego`，translation xyz、rotation wxyz；检测包含 class_id、score、box `[cx,cy,cz,l,w,h,yaw]`，未知 velocity 为 null。输入只允许一个严格递增的连续参考序列。配置使用 [单文件 GRAE 模板](../../models/grae_3dmot/deployment.example.yaml)，内嵌 model；object_classes/class_mapping 由调用者明确提供，history/association/lifecycle 可调参数见 [GRAE](../../docs/GRAE_3DMOT.md#算法参数)。

batch 逐帧输出；benchmark 在测量前读取输入，测量后序列化。预热消耗真实前缀帧而不循环，预热结果不计入测量。失败非零退出并保留错误记录，不发布旧结果。内部 N/M 不属于公开结果，不在常规报告中输出。

[APP INTEGRATION] 接入传感器系统时，替换文件输入、时间/位姿来源和发布逻辑。模型、Engine 和实例生命周期仍由公共 SDK 接口管理。

面向已有检测目录的 Python 入口、联合链路和可视化见 [检测与跟踪](../../docs/DETECTION_TRACKING.md)；计时口径见 [Benchmark](../../docs/BENCHMARK.md#grae-3dmot)。
