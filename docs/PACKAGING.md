# DEB 打包与版本查询

适用于 Ubuntu 22.04 x86_64 / Jetson Orin aarch64 真实 GPU 构建。SDK 版本来自根 CMakeLists.txt 的 project VERSION（当前 0.2.0）；DEB 修订号独立管理。打包不是生产验收，不自动上传 GitHub Release。

## 1. 在目标平台生成 DEB

先准备之前实测的依赖环境，确认 SPCONV_ROOT/SPCONV_LIBRARY 未被残留变量覆盖为其他仓库的路径。需 CMake/CPack、dpkg-deb、readelf 及正常 GPU 构建依赖；无需 root。

~~~bash
# x86_64
bash install_x86_64.sh --check-only
bash install_x86_64.sh --package

# Jetson Orin（仅执行对应平台的一组）
bash install_orin.sh --check-only
bash install_orin.sh --package
~~~

默认输出到仓库 dist/：

| 平台 | 文件 |
|---|---|
| x86_64 | perception-sdk_0.2.0-1_amd64.deb |
| aarch64 | perception-sdk_0.2.0-1_arm64.deb |

--package 使用与普通安装相同的编译选项和依赖隔离，但在 CPack 临时目录打包，不安装到本机 /usr、不运行 CTest、不自动发布。Mock/no-backend 不允许生成正式命名的 DEB；仅支持本机编译，不支持交叉打包。

| 参数 | 默认值及用途 |
|---|---|
| DEB_REVISION | 1；正整数，同 SDK 版本重新发布时递增 |
| DIST_DIR | $SDK_ROOT/dist；DEB 输出目录 |
| DEB_MAINTAINER | Perception SDK maintainers；包 Maintainer 字段，可设为维护者姓名及邮件 |
| GPU_ARCH / CUDA_ROOT / TRT_ROOT / SPCONV_LIBRARY 等 | 沿用平台安装脚本配置（见 BUILD_AND_RUN） |

~~~bash
DEB_REVISION=2 DIST_DIR="$HOME/sdk-packages" JOBS=4 \
    bash install_orin.sh --package
~~~

生成 perception-sdk_0.2.0-2_arm64.deb。相同版本/修订号/架构的文件名相同，重新打包可能覆盖；需要保留不同构建时使用不同修订号或输出目录。INSTALL_PREFIX 不影响 DEB；DEB 固定安装到 /usr 的标准多架构目录。普通安装仍使用 ~/.local/perception-sdk 或自定义前缀。

## 2. 检查与安装

~~~bash
# x86 示例；Orin 将文件名替换为 arm64
DEB="$PWD/dist/perception-sdk_0.2.0-1_amd64.deb"
dpkg-deb -I "$DEB"
dpkg-deb -c "$DEB"
dpkg-deb -f "$DEB" Package Version Architecture Depends
sha256sum "$DEB"

sudo apt install "$DEB"
~~~

包包含共享库及版本软链接、公共头文件、CMake Package、选定的一个 libspconv.so、已有第三方许可文件、版本查询命令和构建信息。libspconv 支持 SONAME 为 libspconv.so 或无 SONAME 的分发版本（后者按库名链接）；不修改供应商二进制内容，复制实际文件至 /usr/lib/<arch>-linux-gnu/perception-sdk。SDK RUNPATH 使用 $ORIGIN/perception-sdk:$ORIGIN，打包阶段检查实际安装的 SDK ELF 必须依赖 libspconv.so 且 DT_NEEDED 不包含路径，检查不通过则拒绝生成 DEB；不再需要源码仓库的路径。其他架构/版本的 libspconv、模型、TensorRT Engine、CUDA、TensorRT、驱动、测试及示例程序不打包。

DEB 声明 Ubuntu 22.04 基础运行库依赖（libc6、libstdc++6、libgcc-s1、libyaml-cpp0.7、libprotobuf23）。GPU 栈可能来自系统包或 tar 分发，因此不自动声明其 apt 包名或安装它们；目标设备必须另行具备匹配的 CUDA、TensorRT、驱动和模型包，仍须验证二进制兼容性。源码及第三方二进制授权独立确认，确认再分发许可后才上传安装包。

## 3. 查询版本

~~~bash
dpkg-query -W -f='${Package} ${Version} ${Architecture}\n' perception-sdk
/usr/bin/perception-sdk-version --version
cat /usr/share/perception/build-info.txt
~~~

普通源码安装也提供查询命令及信息文件：

~~~bash
source "$HOME/.local/perception-sdk/env.sh"
perception-sdk-version --version
cat "$HOME/.local/perception-sdk/share/perception/build-info.txt"
~~~

版本信息包括 SDK 版本、构建时 Git commit 与工作树 clean/dirty/unknown、CPU 架构、构建类型、实际编译后端、CUDA 编译器版本、GPU architectures、TensorRT 头文件版本、所选 libspconv 的 SHA256 和 DEB 版本（非 DEB 构建为 n/a）。每次脚本执行重新配置时捕获；若直接修改源码后仅增量编译，应重新配置以更新信息。无 Git 元数据时显示 unknown，不伪造提交。CLI 自身不加载 GPU 库，因此可在 GPU 依赖未配置时查看构建版本；并不证明实际应用加载了同一个 SDK 库。

实际业务进程中通过 C++ 查询已加载的 SDK 库（链接 Perception::perception）：

~~~cpp
#include <perception/version.hpp>
#include <iostream>

// 在业务代码中调用：
std::cout << perception::GetVersion() << '\n';
std::cout << perception::GetBuildInfo();
~~~

## 4. 使用 DEB 安装的 SDK

若以前 source 过本地安装 env.sh，建议在干净终端中使用 DEB，确保 LD_LIBRARY_PATH、LD_PRELOAD、CMAKE_PREFIX_PATH 不优先选择本地 SDK 或其他 libspconv。外部 GPU 库按目标机实际路径配置。例如：

~~~bash
# x86: CUDA 12.8 / TensorRT 10.3 tar 包
TRT_ROOT="$HOME/TensorRT-10.3.0.26"
export LD_LIBRARY_PATH="/usr/local/cuda-12.8/lib64:$TRT_ROOT/targets/x86_64-linux-gnu/lib:$TRT_ROOT/lib"

# Orin: CUDA 12.6 / 系统 TensorRT 10.3（单独执行这一条）
export LD_LIBRARY_PATH="/usr/local/cuda-12.6/lib64:/usr/lib/aarch64-linux-gnu/nvidia"
~~~

手动检查（在相应平台执行）：

~~~bash
unset CMAKE_PREFIX_PATH LD_PRELOAD
LIBDIR="/usr/lib/$(uname -m)-linux-gnu"
ldd -r "$LIBDIR/libperception.so"
sha256sum "$LIBDIR/perception-sdk/libspconv.so"

# 如有 SDK 源码 checkout，可构建最小消费者并明确选择 DEB 的 CMake Package
cmake -S examples/minimal_centerpoint -B build-deb-consumer \
    -DPerception_DIR="$LIBDIR/cmake/Perception"
cmake --build build-deb-consumer -j4
~~~

ldd 必须无 not found / undefined symbol，libspconv 指向包内私有目录，SHA256 应等于 build-info 中的值。再按最小示例 README 使用真实模型和输入完成推理。源码安装与 DEB 安装可并存，但不得混用库。实际打包、安装和推理需在两台目标设备验证；未执行的验证不算通过。

卸载：

~~~bash
sudo apt remove perception-sdk
~~~
