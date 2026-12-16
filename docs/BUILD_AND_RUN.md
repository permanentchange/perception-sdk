# 构建与安装

SDK 要求 CMake 3.22+、C++17、Ubuntu 22.04。检测器使用 CUDA、TensorRT、libspconv（仓库 `third_party/libspconv`）、Protobuf/protoc、yaml-cpp；BEVFusionDet 另需 Eigen3。GRAE-only 只需 CUDA Runtime 开发包、TensorRT 10.3+ 和 yaml-cpp，不启用 CUDA 编译语言，也不需要检测器专用依赖。BEVFusionDet 文件读取示例/测试另需 libjpeg-dev、libpng-dev；生产推理库不依赖这两项。SDK 不自动安装 GPU 驱动、TensorRT 或模型。

## 平台配置

| 项目 | x86_64 参考环境 | Jetson Orin 参考环境 |
|---|---|---|
| CUDA | 12.8 | JetPack 6 / CUDA 12.6 |
| TensorRT | 10.3.x | 10.3.x |
| GPU 架构 | SM89（按设备调整） | SM87 |
| 内置 libspconv | `x86_64_cuda12.8` | `aarch64_cuda12.8`（在 CUDA 12.6 环境已使用） |
| 系统依赖 | libyaml-cpp-dev；检测器另需 libprotobuf-dev、protobuf-compiler；BEVFusionDet 另需 libeigen3-dev | 同左 |

其他 CUDA/TensorRT 组合须自行匹配依赖并验证，不能仅凭编译通过推断 Engine 兼容。BEVFusionDet 和 GRAE 要求 TensorRT 10.3+（主版本 10）；不同 GPU / TensorRT 部署应重新构建 Engine。开发测试和 BEVFusionDet 文件读取示例另按需安装 libjpeg-dev、libpng-dev；启用检测跟踪联合示例的测试需 Python3。

推荐使用相应平台脚本，在**目标机器**执行：

~~~bash
# x86_64
bash install_x86_64.sh --check-only
bash install_x86_64.sh

# Orin
bash install_orin.sh --check-only
bash install_orin.sh
~~~

三个真实后端均可独立选择，两个平台脚本使用同一安装流程：

| 环境变量 / CMake 开关 | 平台脚本默认值 |
|---|---|
| PERCEPTION_ENABLE_CENTERPOINT_VOXEL | ON |
| PERCEPTION_ENABLE_BEVFUSION_DET | ON |
| PERCEPTION_ENABLE_GRAE_3DMOT | OFF |
| BUILD_TESTING | ON |
| PERCEPTION_BUILD_EXAMPLES | ON |

所有开关接受 ON/OFF，三个真实后端至少启用一个；支持任意非空组合。以下示例只启用 GRAE 并构建生产库：

~~~bash
PERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF PERCEPTION_ENABLE_BEVFUSION_DET=OFF \
  PERCEPTION_ENABLE_GRAE_3DMOT=ON BUILD_TESTING=OFF PERCEPTION_BUILD_EXAMPLES=OFF \
  INSTALL_PREFIX="$HOME/.local/perception-grae" bash install_x86_64.sh
~~~

Orin 使用相同选项。所有组合均支持 `--package`；`--check-only` 仅做路径和版本预检，不创建构建目录或安装文件。实际 CUDA Runtime 开发包、TensorRT、yaml-cpp 等依赖仍由 CMake 校验。

常用环境变量：`CUDA_ROOT`、`TRT_ROOT`、`TRT_INCLUDE`、`TRT_LIB`、`BUILD_DIR`、`INSTALL_PREFIX`、`JOBS`；`SPCONV_LIBRARY`、`GPU_ARCH` 及 Protobuf 路径仅在启用检测器时使用。不同后端组合或 TensorRT 配置使用独立构建目录和安装前缀，避免旧 CMake 缓存或已安装产物混入。默认安装前缀为 `~/.local/perception-sdk`。

## 生产与开发目标

| 目标 | 条件 |
|---|---|
| SDK、版本查询工具 | 正常构建；共享库只链接启用的真实后端或独立 Mock 实现 |
| CenterPoint / BEV / GRAE 公共示例 | PERCEPTION_BUILD_EXAMPLES=ON 且对应后端启用 |
| 检测器 + GRAE 组合示例 | Examples=ON，且检测器和 GRAE 同时启用 |
| centerpoint_reference、BEV/GRAE module probe、grae_3dmot_benchmark | 对应后端启用，且 BUILD_TESTING 或 Examples 至少一项开启 |
| 公共合约、CPU 模块测试 | BUILD_TESTING=ON；不把测试所用的禁用算法链接进正式 SDK |
| GPU 测试 | BUILD_TESTING=ON 且对应后端启用 |

`centerpoint_core` 仅在真实 CenterPoint、Mock 或测试需要时编译；`grae_3dmot_cpu` 仅在真实 GRAE 或测试时编译；`bevfusion_det_ops` 在真实 BEV 或有 Eigen3 的测试构建中编译一次。BEV CPU 测试 contract/ops/reference/v2 不依赖 CUDA/TensorRT；缺少 Eigen3 时 CMake 报告未构建。YAML/图像读取器测试依赖 yaml-cpp/JPEG/PNG，缺少时同样报告。CPU CI 安装这些依赖并检查测试实际注册。

只交付正式产物时显式关闭开发选项，例如 GRAE-only：

~~~bash
cmake -S . -B build/production-grae -DCMAKE_BUILD_TYPE=Release \
  -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF \
  -DPERCEPTION_ENABLE_BEVFUSION_DET=OFF -DPERCEPTION_ENABLE_GRAE_3DMOT=ON \
  -DBUILD_TESTING=OFF -DPERCEPTION_BUILD_EXAMPLES=OFF \
  -DTENSORRT_ROOT=/absolute/path/to/TensorRT/targets/x86_64-linux-gnu
cmake --build build/production-grae -j4
cmake --install build/production-grae --prefix "$HOME/.local/perception-grae"
~~~

这一路径不查找 Python、JPEG、PNG、Protobuf 或 libspconv，不构建 probe、测试或示例；平台脚本设置上述生产选项后同样如此。启用检测器时仍需要其自身依赖。重新配置旧构建不会删除过去生成的可执行文件；生产验收使用独立目录。

## 验证构建

启用 BUILD_TESTING 时，平台安装脚本只**构建**测试，不自动执行。采用它打印的真实 `BUILD_DIR`：

~~~bash
BUILD_DIR=/absolute/path/to/build-directory
source "$HOME/.local/perception-sdk/env.sh"
unset LD_PRELOAD
export LD_LIBRARY_PATH="$BUILD_DIR:${LD_LIBRARY_PATH:-}"
cmake --build "$BUILD_DIR" -j4
ctest --test-dir "$BUILD_DIR" --output-on-failure
python3 -B -m unittest discover -s tests -p 'test_*.py' -v
~~~

GPU 测试必须实际通过；返回 77/Skipped 不视为硬件验收通过。Python 测试按需要安装 `python3-numpy`、`python3-pil` 和 `python3-yaml`。CUDA 真实测试覆盖所选后端的算子或模块；GRAE 的真实 GPU 测试须提供模型及参考数据配置，见 [GRAE](GRAE_3DMOT.md)。CPU 参考与公共 API 测试也应运行。

不使用 GPU 的开发者可验证 Mock 和 no-backend，但这些不是可部署检测库：

~~~bash
cmake -S . -B build-mock -DPERCEPTION_BUILD_MOCK=ON -DPERCEPTION_STRICT_WARNINGS=ON
cmake --build build-mock -j4
ctest --test-dir build-mock --output-on-failure

cmake -S . -B build-empty -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF \
  -DPERCEPTION_ENABLE_BEVFUSION_DET=OFF -DPERCEPTION_STRICT_WARNINGS=ON
cmake --build build-empty -j4
ctest --test-dir build-empty --output-on-failure
~~~

## 模型与独立使用者

工具按用途和额外依赖分类见 [工具导航](../tools/README.md)。

- CenterPoint：`tools/centerpoint_voxel/convert_centerpoint_model.py` 为已验证的 v8.0 导出生成独立部署包（需指定模型坐标假设和目标机 `trtexec`）。PCD/BIN 示例与模型约束见 [CenterPoint](CENTERPOINT_VOXEL.md)。
- BEVFusionDet：在目标 GPU 上构建三个 TensorRT Engine、保留 SparseEncoder ONNX，使用含实际 frustum_axes 的完整源包、按模型槽位配置真实标定后运行；已有 exp20261111 导出产物的顺序操作见 [BEVFusionDet](BEVFUSION_DET.md)。
- GRAE：独立 Spatial/Temporal Engine 和模型 manifest，按 [GRAE](GRAE_3DMOT.md) 准备模型与参考数据。
- 普通安装只提供 SDK 库、头文件、CMake 配置及版本查询；示例和 Python 工具保留在源码树，不随 DEB 安装。

应用端 CMake：

~~~cmake
find_package(Perception 0.4.0 EXACT CONFIG REQUIRED COMPONENTS CenterPointVoxel)
target_link_libraries(your_app PRIVATE Perception::perception)
~~~

将 `CenterPointVoxel` 改为 `BEVFusionDet` 或 `GRAE3DMOT` 即可请求对应真实组件。独立示例与安装消费检查见 [Examples](../examples/README.md)。

发布前应在**干净构建目录**重新运行所选后端测试、目标 Engine 推理、外部消费者和安装检查，不能把旧构建目录里运行的测试当作最新提交的验证。DEB 部署见 [打包](PACKAGING.md)，验收边界见 [验证状态](VALIDATION.md)。
