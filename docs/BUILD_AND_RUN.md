# 构建与安装

SDK 要求 CMake 3.22+、C++17、Ubuntu 22.04。检测器使用 CUDA、TensorRT、libspconv（仓库 `third_party/libspconv`）、Protobuf/protoc、yaml-cpp；BEVFusionDet 另需 Eigen3。GRAE-only 只需 CUDA Runtime 开发包、TensorRT 10.3+ 和 yaml-cpp，不启用 CUDA 编译语言，也不需要检测器专用依赖。GRAEKF-only 在此基础上需要 Eigen3。BEVFusionDet 文件读取示例/测试另需 libjpeg-dev、libpng-dev；生产推理库不依赖这两项。CV-only 只需 C++17 和 yaml-cpp；平台脚本也支持关闭四个 GPU 后端、仅启用 CV。SDK 不自动安装 GPU 驱动、TensorRT 或模型。

## 平台配置

| 项目 | x86_64 参考环境 | Jetson Orin 参考环境 |
|---|---|---|
| CUDA | 12.8 | JetPack 6 / CUDA 12.6 |
| TensorRT | 10.3.x | 10.3.x |
| GPU 架构 | SM89（按设备调整） | SM87 |
| 内置 libspconv | `x86_64_cuda12.8` | `aarch64_cuda12.8`（在 CUDA 12.6 环境已使用） |
| 系统依赖 | libyaml-cpp-dev；检测器另需 libprotobuf-dev、protobuf-compiler；BEVFusionDet 另需 libeigen3-dev | 同左 |

平台脚本默认路径（可由同名环境变量覆盖）：

| 变量 | x86_64 | Orin |
|---|---|---|
| CUDA_ROOT | /usr/local/cuda-12.8 | /usr/local/cuda-12.6 |
| TRT_ROOT | $HOME/TensorRT-10.3.0.26 | /usr |
| TRT_INCLUDE | $TRT_ROOT/include | $TRT_ROOT/include/aarch64-linux-gnu |
| TRT_LIB | $TRT_ROOT/targets/x86_64-linux-gnu/lib | $TRT_ROOT/lib/aarch64-linux-gnu |
| GPU_ARCH | 89 | 87 |
| JOBS | 8 | 4 |

使用目标机实际路径，安装后 source "${INSTALL_PREFIX:-$HOME/.local/perception-sdk}/env.sh"（默认前缀为 ~/.local/perception-sdk），核对 `perception-sdk-version --version` 及动态库搜索路径。手工 CMake 可传 `TENSORRT_INCLUDE_DIR`、`TENSORRT_LIBRARY`，检测器另传 `TENSORRT_PLUGIN_LIBRARY`、`SPCONV_LIBRARY`、`CMAKE_CUDA_ARCHITECTURES`；trtexec 位于实际 TensorRT 安装目录，JetPack 常用 /usr/src/tensorrt/bin/trtexec。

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

五个真实算法均可独立选择，两个平台脚本使用同一安装流程：

| 环境变量 / CMake 开关 | 平台脚本默认值 |
|---|---|
| PERCEPTION_ENABLE_CENTERPOINT_VOXEL | ON |
| PERCEPTION_ENABLE_BEVFUSION_DET | ON |
| PERCEPTION_ENABLE_GRAE_3DMOT | ON |
| PERCEPTION_ENABLE_GRAE_KF | ON |
| PERCEPTION_ENABLE_CV_PREDICTOR | ON |
| BUILD_TESTING | ON |
| PERCEPTION_BUILD_EXAMPLES | ON |

平台脚本的开关接受 ON/OFF，五个真实算法至少启用一个；支持任意非空组合。手工 CMake 的新构建默认启用五个真实算法；新 Mock 构建默认关闭五个真实算法，no-backend 需显式全部关闭。已有 CMakeCache 保留原有开关值，平台脚本会通过显式参数更新后端开关。以下示例只启用 GRAE 并构建生产库：

~~~bash
PERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF PERCEPTION_ENABLE_BEVFUSION_DET=OFF \
  PERCEPTION_ENABLE_GRAE_3DMOT=ON PERCEPTION_ENABLE_GRAE_KF=OFF PERCEPTION_ENABLE_CV_PREDICTOR=OFF BUILD_TESTING=OFF PERCEPTION_BUILD_EXAMPLES=OFF \
  INSTALL_PREFIX="$HOME/.local/perception-grae" bash install_x86_64.sh
~~~

Orin 使用相同选项。所有组合均支持 `--package`；`--check-only` 仅做路径和版本预检，不创建构建目录或安装文件。实际 CUDA Runtime 开发包、TensorRT、yaml-cpp 等依赖仍由 CMake 校验。

常用环境变量：`CUDA_ROOT`、`TRT_ROOT`、`TRT_INCLUDE`、`TRT_LIB`、`BUILD_DIR`、`INSTALL_PREFIX`、`JOBS`；`SPCONV_LIBRARY`（默认 third_party/libspconv/lib/对应架构_cuda12.8/libspconv.so）、`GPU_ARCH`、`PROTOC`、`PB_HEADERS`、`PB_LIB` 仅在启用检测器时使用。不同后端组合或 TensorRT 配置使用独立构建目录和安装前缀，避免旧 CMake 缓存或已安装产物混入。默认安装前缀为 `~/.local/perception-sdk`。

GRAEKF-only 需要 Eigen3、CUDA Runtime、TensorRT 和 yaml-cpp；关闭原 GRAE 不影响它使用自己的工厂和组合。组件 GRAEKFTracker 及四种组合、工具和调参见 [GRAEKF](GRAE_KF.md)。新非 Mock 构建和平台安装脚本默认也启用 GRAEKF；Mock/no-backend 与其隔离。

## 生产与开发目标

| 目标 | 条件 |
|---|---|
| SDK、版本查询工具 | 正常构建；共享库只链接启用的真实后端或独立 Mock 实现 |
| CenterPointGRAETracker / BEVFusionDetGRAETracker | 所需检测器和 GRAE 同时启用；不依赖 Examples 或测试开关 |
| CenterPointGRAETrackerCVPredictor / BEVFusionDetGRAETrackerCVPredictor | 对应检测器、GRAE、CV 同时启用；对应 demo 另需 Examples=ON |
| GRAEKFTracker 及其四种固定组合 | GRAEKF 启用；组合另需对应检测器，以及预测组合的 CV；对应 demo 另需 Examples=ON |
| CenterPoint / BEV / GRAE 公共示例 | PERCEPTION_BUILD_EXAMPLES=ON 且对应后端启用 |
| 检测器 + GRAE 组合示例 | Examples=ON，且检测器和 GRAE 同时启用 |
| centerpoint_reference、BEV/GRAE module probe | 对应后端启用，且 BUILD_TESTING 或 Examples 至少一项开启 |
| 公共合约、CPU 模块测试 | BUILD_TESTING=ON；不把测试所用的禁用算法链接进正式 SDK |
| GPU 测试 | BUILD_TESTING=ON 且对应后端启用 |

`centerpoint_core` 仅在真实 CenterPoint、Mock 或测试需要时编译；`grae_3dmot_cpu` 仅在真实 GRAE 或测试时编译；`bevfusion_det_ops` 在真实 BEV 或有 Eigen3 的测试构建中编译一次。BEV CPU 测试 contract/ops/reference/v2 不依赖 CUDA/TensorRT；缺少 Eigen3 时 CMake 报告未构建。YAML/图像读取器测试依赖 yaml-cpp/JPEG/PNG，缺少时同样报告。CPU CI 安装这些依赖并检查测试实际注册。

只交付正式产物时显式关闭开发选项，例如 GRAE-only：

~~~bash
cmake -S . -B build/production-grae -DCMAKE_BUILD_TYPE=Release \
  -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF \
  -DPERCEPTION_ENABLE_BEVFUSION_DET=OFF -DPERCEPTION_ENABLE_GRAE_3DMOT=ON -DPERCEPTION_ENABLE_GRAE_KF=OFF -DPERCEPTION_ENABLE_CV_PREDICTOR=OFF \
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

GPU 测试返回 77/Skipped 不视为硬件验收通过。Python 测试按需要安装 `python3-numpy`、`python3-pil`、`python3-yaml` 和 SciPy；其他离线工具测试通过 CTest 注册。CUDA 真实测试覆盖所选后端的算子或模块；GRAE 的真实 GPU 测试须提供模型及参考数据配置，见 [GRAE](GRAE_3DMOT.md)。CPU 参考与公共 API 测试也应运行。

不使用 GPU 的开发者可验证 Mock 和 no-backend，但这些不是可部署检测库：

~~~bash
cmake -S . -B build-mock -DPERCEPTION_BUILD_MOCK=ON -DPERCEPTION_STRICT_WARNINGS=ON
cmake --build build-mock -j4
ctest --test-dir build-mock --output-on-failure

cmake -S . -B build-empty -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF \
  -DPERCEPTION_ENABLE_BEVFUSION_DET=OFF -DPERCEPTION_ENABLE_GRAE_3DMOT=OFF -DPERCEPTION_ENABLE_GRAE_KF=OFF -DPERCEPTION_ENABLE_CV_PREDICTOR=OFF \
  -DPERCEPTION_STRICT_WARNINGS=ON
cmake --build build-empty -j4
ctest --test-dir build-empty --output-on-failure
~~~

## 模型与独立使用者

工具按用途和额外依赖分类见 [工具导航](../tools/README.md)。

- CenterPoint：`tools/centerpoint_voxel/convert_centerpoint_model.py` 为已验证的 v8.0 导出生成独立部署包（明确模型坐标及目标机 `trtexec`）。PCD/BIN 示例与模型约束见 [CenterPoint](CENTERPOINT_VOXEL.md)。
- BEVFusionDet：在目标 GPU 上构建三个 TensorRT Engine、保留 SparseEncoder ONNX，使用含实际 frustum_axes 的 V2 源包，配置真实标定；部署、原始 Recording 推理、GPU 容量检查和可视化见 [BEVFusionDet](BEVFUSION_DET.md)。
- CV：独立 CPU 恒速预测，配置、单独构建和安装消费见 [CVPredictor](CV_PREDICTOR.md)。
- GRAE：Spatial/Temporal Engine 和内嵌模型的单文件部署 YAML，按 [GRAE](GRAE_3DMOT.md) 准备模型与参考数据。
- 普通安装只提供 SDK 库、头文件、CMake 配置及版本查询；示例和 Python 工具保留在源码树，不随 DEB 安装。

应用端 CMake：

~~~cmake
find_package(Perception 0.4.0 EXACT CONFIG REQUIRED COMPONENTS CenterPointVoxel)
target_link_libraries(your_app PRIVATE Perception::perception)
~~~

还可请求 CVPredictor、CenterPointGRAETrackerCVPredictor、BEVFusionDetGRAETrackerCVPredictor；预测组合须同时启用对应检测器、GRAE 和 CV。

将 `CenterPointVoxel` 改为 `BEVFusionDet`、`GRAE3DMOT`、`CenterPointGRAETracker` 或 `BEVFusionDetGRAETracker` 即可请求对应真实组件。组合组件要求对应检测器和 GRAE 同时启用，无额外开关；缺少所需后端时 CMake 拒绝组件请求，组合工厂返回 NotSupported。组合调用见 [检测与跟踪](DETECTION_TRACKING.md#公共-c-组合接口)，独立示例与安装消费检查见 [Examples](../examples/README.md)。

发布前应在**干净构建目录**重新运行所选后端测试、目标 Engine 推理、外部消费者和安装检查，不能把旧构建目录里运行的测试当作最新提交的验证。DEB 部署见 [打包](PACKAGING.md)，验收边界见 [验证状态](VALIDATION.md)。
