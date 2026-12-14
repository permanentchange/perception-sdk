# DEB 打包和发布

DEB 在目标平台本机编译，生成 `perception-sdk_0.3.0-1_<arch>.deb`（SDK 版本由根 CMakeLists.txt 决定，`DEB_REVISION` 默认 1）。至少包含一个真实检测器；不支持 Mock、no-backend 或 GRAE-only 的正式 DEB 打包。

## 构建 DEB

在目标平台安装并检查匹配的 CUDA、TensorRT、Protobuf、yaml-cpp、libspconv 等依赖，确保工作树干净：

~~~bash
git status --short
# x86_64 上
bash install_x86_64.sh --check-only
bash install_x86_64.sh --package

# Orin 上执行相应脚本
bash install_orin.sh --check-only
bash install_orin.sh --package
~~~

默认包含 CenterPointVoxel 和 BEVFusionDet。可以在上述命令前设置 `PERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF` 或 `PERCEPTION_ENABLE_BEVFUSION_DET=OFF` 选择单后端；不能同时关闭。首次发布需要分别验证所承诺的安装组合。

脚本使用 `cpack`、`dpkg-deb`、`readelf`，输出到 `dist/`，**不会安装进本机 /usr，不自动运行 CTest，也不会自动上传 Release**。`DIST_DIR`、`DEB_REVISION`、`DEB_MAINTAINER` 可按需设置，正式发布请由维护者提供真实的包维护信息。

## 检查与安装

~~~bash
DEB="$PWD/dist/perception-sdk_0.3.0-1_$(dpkg --print-architecture).deb"
dpkg-deb -f "$DEB" Package Version Architecture Depends
dpkg-deb -c "$DEB"
sha256sum "$DEB"
sudo apt install "$DEB"
perception-sdk-version --version
~~~

包包括公共头文件、`libperception.so`、CMake `Perception::perception` 目标、版本信息、第三方许可文件和**本机选定的** `libspconv.so`。不包括 CUDA、TensorRT、驱动、Engine、模型、Python 工具或示例。

在安装环境配置外部 CUDA/TensorRT 运行库后：

~~~bash
LIBDIR="/usr/lib/$(uname -m)-linux-gnu"
ldd -r "$LIBDIR/libperception.so"
readelf -d "$LIBDIR/libperception.so"
test -f "$LIBDIR/perception-sdk/libspconv.so"
~~~

`DT_NEEDED` 不应包含绝对路径；`RUNPATH` 应为 `$ORIGIN/perception-sdk:$ORIGIN`。不允许出现 missing library 或 undefined symbol。源码构建测试、安装后的独立 C++ 消费者和真实模型推理需分别验证。

## 独立已安装消费者验收（BEVFusionDet）

在目标 GPU 上准备 BEVFusionDet 模型资产（FP32 或 FP16）与对应 prepared 帧。以下测试直接读取目标架构 DEB，使用 `dpkg-deb -x` 解包至隔离目录，**不需要 sudo，不覆盖 /usr，也不链接源码树构建产物**。
它从包内 `PerceptionConfig.cmake` 构建两个独立工程，使用 `ldd` 验证加载包内 `libperception`，然后真实推理一帧和按序循环两遍。

~~~bash
DEB=/absolute/path/to/perception-sdk_0.3.0-1_target_arch.deb
PREPARED=/absolute/path/to/prepared
MODEL=/absolute/path/to/v2/model.yaml
python3 -B tests/installed_bevfusion_det_consumer.py \
  --deb "$DEB" \
  --prepared-dir "$PREPARED" \
  --model-config "$MODEL" \
  --work-dir "$PWD/test_outputs/bevfusion_det/installed-consumer-new"
~~~

仅在已有该模型、精度和数据的有效参考计数时使用 `--expected-counts`。其他模型或旧资产的历史计数不能用于本次验收。

`--work-dir` 必须不存在；报告、cmake 构建日志、ldd 映射和 `verification.json` 保留在该目录。不指定时创建临时目录并在完成后删除。
也可使用 `--prefix "$HOME/.local/perception-sdk"` 检验普通安装。
需 CMake、C++17 编译器、`dpkg-deb`（DEB 模式）、Python3/PyYAML、libyaml-cpp-dev、libjpeg-dev、libpng-dev，以及正常可加载的 CUDA/TensorRT/libspconv 运行环境。
必须真正成功加载 Engine 并执行全部帧；缺失模型/设备/库或者任何非零返回都视为失败。CPU CI 只验证示例可从已安装头文件编译，以及 Mock/no-backend 包拒绝 BEVFusionDet 组件，**不假称执行了 GPU 推理**。

这属于 **解包后的独立消费者验收**，不等同于 `sudo apt install` 的系统安装验收，也不证明精度/mAP 或长时间稳定性。

## 发布检查

- 用干净源码/独立构建目录生成 amd64、arm64 包，执行完整 CTest；GPU 跳过项不可视为通过。
- 按宣称的后端组合验证实际 DEB 安装、`ldd -r`、CMake 独立消费者及真实模型。
- 确认项目整体许可证、改编代码及内置 **libspconv 二进制**的再分发权；核实 `tests/data/bevfusion/` 样本的公开发布权限。缺少授权不能仅靠技术测试判定可发布。
- 记录源码提交、模型/Engine 来源、GPU/驱动/CUDA/TensorRT 版本与 SHA256；生成发行文件校验和。
- 参考 [验证状态](VALIDATION.md) 核对尚未完成的精度、尾延迟和长稳测试。当前仓库不自动发布或打 Tag。

构建选项见 [构建指南](BUILD_AND_RUN.md)，第三方来源见 [第三方说明](../third_party/README.md)。
