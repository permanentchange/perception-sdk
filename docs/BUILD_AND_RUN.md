# 构建与安装

SDK 要求 CMake 3.22+、C++17、Ubuntu 22.04。真实后端使用 CUDA、TensorRT、libspconv（仓库 `third_party/libspconv`）、Protobuf/protoc、yaml-cpp；BEVFusionDet 另需 Eigen3，JPEG demo 另需 libjpeg-dev。SDK 不自动安装 GPU 驱动、TensorRT 或模型。

## 平台配置

| 项目 | x86_64 参考环境 | Jetson Orin 参考环境 |
|---|---|---|
| CUDA | 12.8 | JetPack 6 / CUDA 12.6 |
| TensorRT | 10.3.x | 10.3.x |
| GPU 架构 | SM89（按设备调整） | SM87 |
| 内置 libspconv | `x86_64_cuda12.8` | `aarch64_cuda12.8`（在 CUDA 12.6 环境已使用） |
| 系统依赖 | libyaml-cpp-dev、libprotobuf-dev、protobuf-compiler、libeigen3-dev、libjpeg-dev | 同左 |

其他 CUDA/TensorRT 组合须自行匹配依赖并验证，不能仅凭编译通过推断 Engine 兼容。BEVFusionDet 要求 TensorRT 10.3+（主版本 10）；不同 GPU / TensorRT 部署应重新构建 Engine。

推荐使用相应平台脚本，在**目标机器**执行：

~~~bash
# x86_64
bash install_x86_64.sh --check-only
bash install_x86_64.sh

# Orin
bash install_orin.sh --check-only
bash install_orin.sh
~~~

两个真实后端默认均为 ON。只需要一个时：

~~~bash
PERCEPTION_ENABLE_BEVFUSION_DET=OFF bash install_orin.sh
PERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF bash install_orin.sh
~~~

`PERCEPTION_ENABLE_CENTERPOINT_VOXEL` 与 `PERCEPTION_ENABLE_BEVFUSION_DET` 均可为 ON/OFF，不得同时 OFF；同样适用于 x86_64 脚本和 `--package`。`--check-only` 不会构建或安装。

常用环境变量：`CUDA_ROOT`、`TRT_ROOT`、`TRT_INCLUDE`、`TRT_LIB`、`SPCONV_LIBRARY`、`GPU_ARCH`、`BUILD_DIR`、`INSTALL_PREFIX`、`JOBS`。运行 `--help` 查看入口，脚本输出实际构建目录与所选依赖；不应复用不同 TensorRT 配置的旧 CMake 缓存。默认安装前缀为 `~/.local/perception-sdk`。

## 验证构建

平台安装脚本只**构建**测试，不自动执行。采用它打印的真实 `BUILD_DIR`：

~~~bash
BUILD_DIR=/absolute/path/to/build-directory
source "$HOME/.local/perception-sdk/env.sh"
unset LD_PRELOAD
export LD_LIBRARY_PATH="$BUILD_DIR:${LD_LIBRARY_PATH:-}"
cmake --build "$BUILD_DIR" -j4
ctest --test-dir "$BUILD_DIR" --output-on-failure
python3 -B -m unittest discover -s tests -p 'test_*.py' -v
~~~

GPU 测试必须实际通过；返回 77/Skipped 不视为硬件验收通过。Python 测试按需要安装 `python3-numpy`、`python3-pil` 和 `python3-yaml`。CUDA 真实测试至少覆盖 CenterPoint GPU、BEVFusionDet 的图像、体素化、深度和分支调度；CPU 参考与公共 API 测试也应运行。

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

- CenterPoint：`tools/convert_centerpoint_model.py` 为已验证的 v8.0 导出生成独立部署包（需指定模型坐标假设和目标机 `trtexec`）。PCD/BIN 示例与模型约束见 [CenterPoint](CENTERPOINT_VOXEL.md)。
- BEVFusionDet：在目标 GPU 上构建三个 TensorRT Engine、保留 SparseEncoder ONNX，准备五路相机标定后运行，见 [BEVFusionDet](BEVFUSION_DET.md)。
- 普通安装只提供 SDK 库、头文件、CMake 配置及版本查询；示例和 Python 工具保留在源码树，不随 DEB 安装。

应用端 CMake：

~~~cmake
find_package(Perception 0.2.0 EXACT CONFIG REQUIRED COMPONENTS CenterPointVoxel)
target_link_libraries(your_app PRIVATE Perception::perception)
~~~

将 `CenterPointVoxel` 改为 `BEVFusionDet` 即可请求对应真实组件。独立示例见 `examples/minimal_centerpoint/` 和 `examples/consumer/`。

发布前应在**干净构建目录**重新运行所选后端测试、目标 Engine 推理、外部消费者和安装检查，不能把旧构建目录里运行的测试当作最新提交的验证。DEB 部署见 [打包](PACKAGING.md)，验收边界见 [验证状态](VALIDATION.md)。
