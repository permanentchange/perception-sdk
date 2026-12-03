# DEB 打包、安装与版本

SDK 版本来自根 `CMakeLists.txt` 的 project VERSION，当前为 0.2.0。DEB 修订号默认为 1，完整包版本为 0.2.0-1。

## 1. 打包

在对应目标平台的仓库根目录执行（依赖见 [构建指南](BUILD_AND_RUN.md)）：

~~~bash
git status --short
unset SDK_ROOT SPCONV_ROOT SPCONV_LIBRARY BUILD_DIR

# x86_64
bash install_x86_64.sh --package

# Orin（仅执行对应平台的一条）
bash install_orin.sh --package
~~~

| 平台 | 默认后端 | 默认输出 |
|---|---|---|
| x86_64 | CenterPointVoxel + BEVFusionDet | dist/perception-sdk_0.2.0-1_amd64.deb |
| aarch64 / Orin | CenterPointVoxel + BEVFusionDet | dist/perception-sdk_0.2.0-1_arm64.deb |

两个平台均可设置 `PERCEPTION_ENABLE_BEVFUSION_DET=OFF` 生成仅含 CenterPoint 的包，也可设置 `PERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF` 生成仅含 BEVFusionDet 的包；两个开关不能同时 OFF。BEVFusionDet 要求 TensorRT 10.3 或更新的 10.x。Orin 双后端的两帧推理已有记录；本次新增的 **仅 BEVFusionDet DEB** 打包/安装仍需在目标机实际验证，不应与历史的双后端 DEB 验证混淆。

打包使用 CPack/DEB，需 cpack、dpkg-deb、readelf；无需 root。只支持至少启用一个真实后端、本机编译。libspconv 的 ELF-safe 导入和打包由公共构建层配置，不依赖特定算法先创建目标。不安装到构建机 /usr，不自动测试或发布。

| 变量 | 默认值及用途 |
|---|---|
| DEB_REVISION | 1；正整数，同 SDK 版本的后续发布递增 |
| DIST_DIR | $SDK_ROOT/dist |
| DEB_MAINTAINER | Perception SDK maintainers |
| 其他构建变量 | 与普通安装相同 |

例如 `DEB_REVISION=2 bash install_orin.sh --package` 生成 0.2.0-2。相同版本/修订号/架构的文件可能覆盖；正式发布使用干净工作树，避免覆盖已发布的包。DEB 固定安装至 /usr，忽略普通安装的 INSTALL_PREFIX。

## 2. 安装

~~~bash
# 根据本机架构选择对应文件
DEB="$PWD/dist/perception-sdk_0.2.0-1_$(dpkg --print-architecture).deb"
dpkg-deb -f "$DEB" Package Version Architecture Depends
dpkg-deb -c "$DEB"
sha256sum "$DEB"
sudo apt install "$DEB"
~~~

安装内容：

~~~text
/usr/
  bin/perception-sdk-version
  include/perception/
  lib/<arch>-linux-gnu/
    libperception.so -> libperception.so.0
    libperception.so.0 -> libperception.so.0.2.0
    libperception.so.0.2.0
    perception-sdk/libspconv.so
    cmake/Perception/
  share/perception/
    build-info.txt
    licenses/
~~~

只打包所选 libspconv 二进制，不修改其内容，支持 SONAME 为 libspconv.so 或无 SONAME。打包阶段检查 SDK 的 DT_NEEDED 无路径，RUNPATH 为 $ORIGIN/perception-sdk:$ORIGIN。

公共 Profiling 接口随库及 `include/perception/profiling.hpp` 一同安装，默认关闭。Python Benchmark 工具和 C++ demo 保留在源码/构建目录中，不入包；用法见 [Benchmark](BENCHMARK.md)。

包依赖 libc6 (>= 2.34)、libstdc++6、libgcc-s1、libyaml-cpp0.7、libprotobuf23。CUDA、TensorRT、驱动、模型、模型转换器、测试与示例不入包；匹配的 GPU 栈和模型由目标环境提供。

## 3. 版本查询

~~~bash
dpkg-query -W -f='${Package} ${Version} ${Architecture}\n' perception-sdk
/usr/bin/perception-sdk-version --version
cat /usr/share/perception/build-info.txt
~~~

普通安装亦提供相同命令与元数据：

~~~bash
source "$HOME/.local/perception-sdk/env.sh"
perception-sdk-version --version
~~~

构建配置时记录 SDK 版本、Git commit、工作树 clean/dirty/unknown、CPU 架构、构建类型、后端、CUDA 编译器版本、GPU architectures、TensorRT 头文件版本、libspconv SHA256、DEB 版本（普通构建为 n/a）。源码发生变动后重新配置；dirty 包不能仅凭 commit 确定源码内容。

命令行版本程序不加载 GPU 库，适合查询安装包。要获取业务进程实际加载的 SDK，使用公共头文件 `<perception/version.hpp>` 中的 `GetVersion()` 和 `GetBuildInfo()`。两者返回有效至库卸载的只读字符串。

## 4. 运行环境与检查

不要混用普通安装的 env.sh 和 DEB。选择匹配的外部 GPU 库：

~~~bash
unset LD_PRELOAD CMAKE_PREFIX_PATH

# x86_64
TRT_ROOT="$HOME/TensorRT-10.3.0.26"
export LD_LIBRARY_PATH="/usr/local/cuda-12.8/lib64:$TRT_ROOT/targets/x86_64-linux-gnu/lib:$TRT_ROOT/lib"

# Orin（仅执行对应平台的一组）
export LD_LIBRARY_PATH="/usr/local/cuda-12.6/lib64:/usr/lib/aarch64-linux-gnu/nvidia"
~~~

~~~bash
LIBDIR="/usr/lib/$(uname -m)-linux-gnu"
ldd -r "$LIBDIR/libperception.so"
sha256sum "$LIBDIR/perception-sdk/libspconv.so"
~~~

应无 not found、undefined symbol，libspconv 来自包内私有目录，校验值与 build-info 一致。应用 CMake 显式指定 `-DPerception_DIR="$LIBDIR/cmake/Perception"`。独立消费及真实模型运行见 [构建指南](BUILD_AND_RUN.md#4-真实模型烟测与独立消费)。

打包后执行构建目录的 CTest（BUILD_DIR 为脚本输出的实际目录）：

~~~bash
BUILD_DIR=/absolute/path/to/build-directory
(
    export LD_LIBRARY_PATH="$BUILD_DIR:$PWD/third_party/libspconv/lib/$(uname -m)_cuda12.8:$LD_LIBRARY_PATH"
    ctest --test-dir "$BUILD_DIR" --output-on-failure
)
~~~

若覆盖了 SPCONV_LIBRARY，改用其实际目录。构建目录优先避免测试加载已安装的同名旧 SDK。

## 5. 发布

历史双平台双后端/CenterPoint DEB 打包、安装、动态链接与版本接口基础验证已完成；新启用的 BEVFusionDet-only 路径需要单独验证，详见 [验证记录](VALIDATION.md)。正式发布前需使用干净工作树生成两架构包、验证真实模型与安装消费者、确认第三方再分发授权，并生成包 SHA256SUMS。打包脚本不自动上传 Release；当前尚未发布。

卸载：`sudo apt remove perception-sdk`。
