# DEB 打包和发布

DEB 在目标平台本机编译，生成 `perception-sdk_0.4.0-1_<arch>.deb`（SDK 版本由根 CMakeLists.txt 决定，公开库 SOVERSION=1，`DEB_REVISION` 默认 1）。可包含 CenterPointVoxel、BEVFusionDet、GRAE-3DMOT、GRAEKFTracker、CVPredictor 的任意非空组合；不支持 Mock 或 no-backend 的正式 DEB 打包。

## 构建 DEB

在目标平台安装并检查所选后端所需依赖，确保工作树干净：

~~~bash
git status --short
# x86_64 上
bash install_x86_64.sh --check-only
bash install_x86_64.sh --package

# Orin 上执行相应脚本
bash install_orin.sh --check-only
bash install_orin.sh --package
~~~

默认包含 CenterPointVoxel、BEVFusionDet、GRAE-3DMOT、GRAEKFTracker 和 CVPredictor；五个独立开关与 [构建指南](BUILD_AND_RUN.md) 一致。以下示例构建 GRAE-only 的生产 DEB：

~~~bash
PERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF PERCEPTION_ENABLE_BEVFUSION_DET=OFF \
  PERCEPTION_ENABLE_GRAE_3DMOT=ON PERCEPTION_ENABLE_GRAE_KF=OFF PERCEPTION_ENABLE_CV_PREDICTOR=OFF BUILD_TESTING=OFF PERCEPTION_BUILD_EXAMPLES=OFF \
  DIST_DIR="$PWD/dist/grae-only" bash install_x86_64.sh --package
~~~

不同后端组合仍是同一个 SDK 包（同名、同 ABI、不可并行安装），相同版本/修订号/架构的文件名也相同。使用独立 `DIST_DIR` 保留各组合；正式交付应明确所选组件及版本，避免用相同包标识分发不同内容。

脚本使用 `cpack`、`dpkg-deb`、`readelf`，输出到 `dist/`，**不会安装进本机 /usr，不自动运行 CTest，也不会自动上传 Release**。`DIST_DIR`、`DEB_REVISION`、`DEB_MAINTAINER` 可按需设置，正式发布请由维护者提供真实的包维护信息。

## 检查与安装

~~~bash
DEB="$PWD/dist/perception-sdk_0.4.0-1_$(dpkg --print-architecture).deb"
dpkg-deb -f "$DEB" Package Version Architecture Depends
dpkg-deb -c "$DEB"
sha256sum "$DEB"
sudo apt install "$DEB"
perception-sdk-version --version
~~~

所有真实后端组合均交付公共头文件、`libperception.so`、CMake `Perception::perception` 目标、版本信息与第三方许可文件。不包括 CUDA、TensorRT、驱动、Engine、模型、Python 工具或示例。仅启用检测器的包及包含检测器的组合包才复制所选 `libspconv.so`，并声明 `libprotobuf23` 依赖；GRAE-only 不包含这些依赖。所有包依赖 yaml-cpp 及系统 C/C++ 运行库。

在安装环境配置外部 CUDA/TensorRT 运行库后：

~~~bash
LIBDIR="/usr/lib/$(uname -m)-linux-gnu"
ldd -r "$LIBDIR/libperception.so"
readelf -d "$LIBDIR/libperception.so"
~~~

| 包内真实后端 | libspconv / Protobuf | RUNPATH |
|---|---|---|
| 含 CenterPointVoxel 或 BEVFusionDet | 包内 `perception-sdk/libspconv.so`、`libprotobuf23` 依赖 | `$ORIGIN/perception-sdk:$ORIGIN` |
| 仅 CVPredictor | 无 GPU、libspconv 或 Protobuf 依赖 | `$ORIGIN` |
| 仅 GRAE、GRAEKF 或它们与 CV 的组合 | 不打包 libspconv，不声明 Protobuf，ELF 不链接检测器专用库 | `$ORIGIN` |

CPack 在 staging 中校验实际 ELF，禁止带路径的 DT_NEEDED、非预期依赖与不符合所选后端的 RUNPATH。安装后不允许出现 missing library 或 undefined symbol。应用通过 CMake `COMPONENTS CenterPointVoxel`、`BEVFusionDet`、`GRAE3DMOT` 请求所需真实后端；固定组合使用 `CenterPointGRAETracker` 或 `BEVFusionDetGRAETracker`，要求对应检测器和 GRAE 同时启用。组合仍随同一个共享库交付，不新增运行依赖；缺少组件时拒绝配置。源码构建测试、安装后的独立消费者和真实模型推理分别验收。

CV-only 生产包可通过关闭四个 GPU 后端、启用 PERCEPTION_ENABLE_CV_PREDICTOR 构建；仅依赖 YAML 和系统 C/C++ 运行库，无 CUDA/TensorRT。安装组件 CVPredictor 可单独请求；两个 *GRAETrackerCVPredictor 组件由对应检测器、GRAE 和 CV 三者同时启用派生。GRAEKF 对应组合和组件见 [GRAEKF](GRAE_KF.md)。公共结构布局改变后，消费者应使用匹配头文件与库重新编译。

## 独立已安装消费者验收（BEVFusionDet）

在目标 GPU 上准备 BEVFusionDet 模型资产（FP32 或 FP16）与对应原始传感器文件及 benchmark 运行目录。以下测试直接读取目标架构 DEB，使用 `dpkg-deb -x` 解包至隔离目录，**不需要 sudo，不覆盖 /usr，也不链接源码树构建产物**。
此验收脚本的 `--prepared-dir` 参数接收保存 runtime/jobs/frame 描述的运行目录，不执行数据准备。
它从包内 `PerceptionConfig.cmake` 构建两个独立工程，使用 `ldd` 验证加载包内 `libperception`，然后真实推理一帧和按序循环两遍。

~~~bash
DEB=/absolute/path/to/perception-sdk_0.4.0-1_target_arch.deb
RUN=/absolute/path/to/bevfusion_benchmark_run
MODEL=/absolute/path/to/v2/model.yaml
python3 -B tests/installed_bevfusion_det_consumer.py \
  --deb "$DEB" \
  --prepared-dir "$RUN" \
  --model-config "$MODEL" \
  --work-dir "$PWD/test_outputs/bevfusion_det/installed-consumer-new"
~~~

仅在已有该模型、精度和数据的有效参考计数时使用 `--expected-counts`。其他模型或旧资产的历史计数不能用于本次验收。

`--work-dir` 必须不存在；报告、cmake 构建日志、ldd 映射和 `verification.json` 保留在该目录。不指定时创建临时目录并在完成后删除。
也可使用 `--prefix "$HOME/.local/perception-sdk"` 检验普通安装。
需 CMake、C++17 编译器、`dpkg-deb`（DEB 模式）、Python3/PyYAML、libyaml-cpp-dev、libjpeg-dev、libpng-dev，以及正常可加载的 CUDA/TensorRT/libspconv 运行环境。
必须真正成功加载 Engine 并执行全部帧；缺失模型/设备/库或者任何非零返回都视为失败。CPU CI 验证安装消费者编译与组件隔离，不执行 GPU 推理。

这属于 **解包后的独立消费者验收**，不等同于 `sudo apt install` 的系统安装验收，也不证明精度/mAP 或长时间稳定性。

GRAE-only 包也应在隔离解包目录验证实际 ELF 和组件，再以独立链接该安装包的应用通过公共 ITracker 加载目标 Engine 并执行连续 Update。源码树 Demo 或 CPU 合成 ELF 夹具均不替代真实安装消费者推理。

## 发布检查

- 用干净源码/独立构建目录生成 amd64、arm64 包，执行完整 CTest；GPU 跳过项不可视为通过。
- 按宣称的后端组合验证实际 DEB 安装、`ldd -r`、CMake 独立消费者及真实模型。
- 确认项目整体许可证、改编代码及内置 **libspconv 二进制**的再分发权；核实 `tests/data/bevfusion/` 样本的公开发布权限。缺少授权不能仅靠技术测试判定可发布。
- 记录源码提交、模型/Engine 来源、GPU/驱动/CUDA/TensorRT 版本与 SHA256；生成发行文件校验和。
- 参考 [验证状态](VALIDATION.md) 核对尚未完成的精度、尾延迟和长稳测试。当前仓库不自动发布或打 Tag。

构建选项见 [构建指南](BUILD_AND_RUN.md)，第三方来源见 [第三方说明](../third_party/README.md)。查询构建版本使用 `perception-sdk-version --version` 或公共 GetVersion/GetBuildInfo（见 [API](API_SPEC.md#8-版本查询)），部署身份以实际加载库为准。

GRAEKF 通过组件 GRAEKFTracker 及四种固定组合交付，独立开关为 PERCEPTION_ENABLE_GRAE_KF。其 KF 已改编为 SDK 内部源码，不额外交付 kalman-cpp 动态库；MIT 许可证随包安装。
