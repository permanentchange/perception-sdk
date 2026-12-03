# 构建与安装

适用于 Ubuntu 22.04 的 CenterPoint-Voxel 和 BEVFusionDet 真实后端。BEVFusionDet 已在 Orin 完成两帧真实推理与性能烟测，严格精度和长期稳定性待验收。DEB 部署见 [打包与版本查询](PACKAGING.md)，无需编译源码的使用者可直接安装已取得的匹配 DEB。

## 1. 依赖

| 项目 | x86 RTX 4090 | Jetson Orin NX Super |
|---|---|---|
| CPU / GPU 架构 | x86_64 / SM89 | aarch64 / SM87 |
| CUDA | 12.8.61 | 12.6.68 |
| TensorRT | 10.3.0.26 | 10.3.0.30 |
| libspconv 目录 | x86_64_cuda12.8 | aarch64_cuda12.8 |
| Protobuf / protoc | 3.12.4 | 3.12.4 |
| yaml-cpp / CMake / GCC | 0.7 / 3.22.1 / 11.4 | 同左 |

x86_64 与 Orin 安装脚本均默认启用 CenterPointVoxel 和 BEVFusionDet，后者另需 `libeigen3-dev`、示例另需 `libjpeg-dev`。两者均包含 Profiling，运行时默认关闭。BEVFusionDet 要求 TensorRT 10.3 或更新的 10.x，不限制 GPU SM 或 CUDA 精确版本；实际 CUDA、libspconv 和 TensorRT Engine 必须匹配目标环境。Orin BEVFusionDet 已有两帧推理记录，生产精度尚未验收。

以上为平台的已有实测环境（Orin 已验证 CenterPoint 和 BEVFusionDet 两帧），不代表其他版本均兼容。CenterPoint 代码使用 TensorRT 8.5+ API；CUDA 11.7 / TRT 8.6 尚未完成复测。CMake 最低 3.22，公共 API 为 C++17。

libspconv 的头文件、parser 与二进制已在 `third_party/libspconv` 管理。CUDA 11.x 对应该分发包的 11.4，CUDA 12.x 对应 12.8；12.6 目录是内部别名。其他版本需显式指定匹配库。系统 CUDA、TensorRT、Protobuf、yaml-cpp 开发环境由用户准备，不自动升级或删除系统库。

## 2. 平台安装脚本

在仓库根目录执行。先清除历史测试中残留的路径覆盖：

~~~bash
unset SDK_ROOT SPCONV_ROOT SPCONV_LIBRARY BUILD_DIR

# x86_64
bash install_x86_64.sh --check-only
bash install_x86_64.sh

# Orin（仅执行对应平台的一组）
bash install_orin.sh --check-only
bash install_orin.sh
~~~

脚本默认从自身所在目录定位源码，因此也可以在其他目录用绝对路径运行。

`--check-only` 只检查架构、工具、路径、版本和启用后端的兼容条件；不配置、编译或安装。正常安装与 `--package` 均先预检查，再用独立构建目录进行 Release 构建。脚本编译示例与测试但不自动执行测试。`--help` 查看用法。

### 参数

路径使用绝对路径；环境变量可覆盖以下默认值。

| 变量 | x86_64 | Orin |
|---|---|---|
| SDK_ROOT | 脚本所在目录 | 同左 |
| CUDA_ROOT | /usr/local/cuda-12.8 | /usr/local/cuda-12.6 |
| TRT_ROOT | $HOME/TensorRT-10.3.0.26 | /usr |
| TRT_INCLUDE | $TRT_ROOT/include | $TRT_ROOT/include/aarch64-linux-gnu |
| TRT_LIB | $TRT_ROOT/targets/x86_64-linux-gnu/lib | $TRT_ROOT/lib/aarch64-linux-gnu |
| SPCONV_ROOT | $SDK_ROOT/third_party/libspconv | 同左 |
| SPCONV_LIBRARY | $SPCONV_ROOT/lib/x86_64_cuda12.8/libspconv.so | $SPCONV_ROOT/lib/aarch64_cuda12.8/libspconv.so |
| GPU_ARCH | 89 | 87 |
| PERCEPTION_ENABLE_BEVFUSION_DET | ON | ON |
| JOBS | 8 | 4 |
| BUILD_DIR | 自动 build-x86_64.* | 自动 build-orin.* |
| INSTALL_PREFIX | $HOME/.local/perception-sdk | 同左 |
| PROTOC | /usr/bin/protoc | 同左 |
| PB_HEADERS | /usr/include | 同左 |
| PB_LIB | /usr/lib/x86_64-linux-gnu/libprotobuf.so | /usr/lib/aarch64-linux-gnu/libprotobuf.so |

例如 `JOBS=4 GPU_ARCH=89 bash install_x86_64.sh`。其他 GPU 设置实际 SM；如仅需 CenterPoint，可设置 `PERCEPTION_ENABLE_BEVFUSION_DET=OFF`；其他依赖设置实际路径。已有环境变量优先于默认值，检查预检输出中的实际库路径。手动 CMake 配置以脚本中的完整参数为准；脚本隔离 PATH、LD_LIBRARY_PATH、CMake 搜索路径及 Protobuf 头文件，避免 /usr/local 中旧 Protobuf 干扰。无需修改系统软链接。

按需只安装一个真实后端（默认两者均 ON）：

~~~bash
PERCEPTION_ENABLE_BEVFUSION_DET=OFF bash install_x86_64.sh --check-only
PERCEPTION_ENABLE_BEVFUSION_DET=OFF bash install_x86_64.sh
# Orin 使用相同开关
# 只保留 BEVFusionDet（包括 DEB）可用：
# PERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF bash install_orin.sh [--package]
PERCEPTION_ENABLE_BEVFUSION_DET=OFF bash install_orin.sh
~~~

两个 PERCEPTION_ENABLE_* 开关只接受 ON/OFF（不区分大小写），必须至少一个为 ON；普通安装和 `--package` 均适用；环境版本不满足 BEVFusionDet 条件时会在预检阶段报错，可关闭此开关继续安装 CenterPoint。脚本始终显式传递此开关，复用 `BUILD_DIR` 时也不会继承旧 CMake Cache 中不同的后端选择。Orin 默认使用 CUDA12.6 / SM87 / ARM64 libspconv；BEVFusionDet Engine 应在目标设备重新构建，不能直接复用 x86 Engine。

Profiling 随 SDK 库和 `<perception/profiling.hpp>` 安装，无需额外依赖或构建开关。Benchmark 脚本在源码 `tools/` 中，demo 在脚本打印的构建目录中，使用 `--demo "$BUILD_DIR/centerpoint_voxel_demo"` 或 `--demo "$BUILD_DIR/bevfusion_det_demo"` 选择本次构建；它们不随普通安装或 DEB 安装。Python 3 仅在运行工具时需要，BEVFusionDet Python 工具另需 PyYAML（`python3-yaml`）。见 [Benchmark 指南](BENCHMARK.md)。

### 验证普通安装

以下使用默认安装前缀；BUILD_DIR 取安装脚本打印的实际构建目录。

~~~bash
source "$HOME/.local/perception-sdk/env.sh"
perception-sdk-version --version
ldd -r "$HOME/.local/perception-sdk/lib/libperception.so"

BUILD_DIR=/absolute/path/to/build-directory
(
    unset LD_PRELOAD
    export LD_LIBRARY_PATH="$BUILD_DIR:$LD_LIBRARY_PATH"
    ctest --test-dir "$BUILD_DIR" --output-on-failure
)
~~~

CTest 项目数随所选后端和分支演进变化，不能沿用旧版固定的 9 项计数。双后端包含两个算法的 GPU 测试；单后端只执行实际启用算法的测试。GPU 测试 Skipped 不计作通过。检查 ldd 无 not found、undefined symbol，libspconv 来自选定分发目录，Protobuf 为 libprotobuf.so.23。构建目录优先用于 CTest，避免加载旧版同 SONAME 的 SDK。

普通安装依赖其构建时选择的外部库路径；要脱离源码目录部署，使用 [DEB](PACKAGING.md)。

## 3. 模型包

已有支持的 v8.0 导出目录时，只需 `model.yaml`、`centerpoint.scn.onnx`、`rpn_centerhead.onnx`。在目标设备准备 Python 3、PyYAML（Ubuntu 包 python3-yaml）及匹配的 TensorRT trtexec；Python 仅用于离线转换。

~~~bash
MODEL_DIR="$HOME/perception_models/centerpoint_v8"

# 模型坐标经确认已是 Ego 时
python3 tools/convert_centerpoint_model.py \
    "$HOME/lidar_perception_config" "$MODEL_DIR" --assume-ego

(cd "$MODEL_DIR" && sha256sum -c SHA256SUMS)
~~~

模型不在 Ego 时改用 `--model-to-ego X Y Z YAW`（m/rad），两种参数必须且只能选一个。`--device N` 指定逻辑 CUDA 设备，默认 0。若找不到 trtexec，指定 `--trtexec /absolute/path/to/trtexec`；x86 tar 包需使用其匹配路径。输出目录必须不存在。

~~~text
centerpoint_v8/
├── deployment.yaml
├── model.yaml
├── assets/
│   ├── centerpoint.scn.onnx
│   ├── rpn_centerhead.onnx
│   └── rpn_centerhead.engine
├── SHA256SUMS
└── engine-build.log
~~~

转换器读取 v8.0 原参数并生成 schema 1 manifest，复制两个 ONNX，以 FP16 输入/FP32 输出在本机重建 Head Engine。不会复用原 Engine、复制 end2end、修改源目录或发布失败的目标目录。只支持明确的五维单帧/sin-cos 导出契约；速度保持 unavailable。详细模型约束见 [算法文档](algorithms/CENTERPOINT_VOXEL.md)。不同 GPU/TRT 组合应在目标设备重建 Engine。

应用传入 `deployment.yaml`；其中 model_config_path 指向 model.yaml。转换包无需原目录、转换工具或 Python 即可运行。转换完成仍需真实模型烟测。

## 4. 真实模型烟测与独立消费

源码构建的示例位于实际 BUILD_DIR，普通安装/DEB 不安装这些示例：

~~~bash
PCD=/absolute/path/to/ego.pcd
"$BUILD_DIR/centerpoint_pcd_batch" "$MODEL_DIR/deployment.yaml" \
    "$PCD" --assume-ego --warmup 3
~~~

PCD 必须已经在 Ego，工具不负责坐标变换或运动补偿。独立应用使用 [最小 C++ 示例](../examples/minimal_centerpoint/README.md)；只有 PCD 时，可通过公共 API 消费者运行：

~~~bash
# 选择普通源码安装；使用 DEB 时改为其 CMake 目录
PERCEPTION_DIR="$HOME/.local/perception-sdk/lib/cmake/Perception"
# DEB: PERCEPTION_DIR="/usr/lib/$(uname -m)-linux-gnu/cmake/Perception"

cmake -S examples/consumer -B build-installed-consumer \
    -DPerception_DIR="$PERCEPTION_DIR" -DPERCEPTION_REQUIRE_CENTERPOINT=ON
cmake --build build-installed-consumer -j4
ldd build-installed-consumer/centerpoint_consumer | grep libperception
./build-installed-consumer/centerpoint_consumer "$MODEL_DIR/deployment.yaml" \
    "$PCD" --assume-ego --warmup 3
~~~

运行前配置所选安装的环境，确认 ldd 解析到该安装而非其他版本。生产消费者要求真实组件：`find_package(Perception 0.2.0 EXACT CONFIG REQUIRED COMPONENTS CenterPointVoxel)`。

## 5. 批量回归

~~~bash
"$BUILD_DIR/centerpoint_pcd_batch" "$MODEL_DIR/deployment.yaml" \
    /absolute/path/to/pcd_directory --assume-ego --warmup 3 \
    > results.jsonl 2> metrics.log

python3 tools/compare_detections.py baseline.jsonl results.jsonl \
    --expected-frames 100 > comparison.json
~~~

参考 JSONL 与新结果需具有相同帧集合及类别/坐标语义；帧数按实际修改。仅在文件名为整数纳秒时为两个命令加 `--timestamp-from-stem`。比较工具按同类旋转 BEV IoU 和三维中心距离做一对一关联（默认 0.5、0.5 m），输出匹配/未匹配及框/分数差，不比较速度。退出 0 表示比较完成；`--require-all-matched` 时有未匹配返回 1，非法输入返回 2。关联门槛不是精度验收标准。BIN 与严格数值诊断见 [算法文档](algorithms/CENTERPOINT_VOXEL.md#4-诊断工具)。

## 6. CPU 开发测试

无需 CUDA/TensorRT；安装 yaml-cpp 开发包以执行 YAML 测试。

~~~bash
cmake -S . -B build-mock -DPERCEPTION_BUILD_MOCK=ON \
    -DPERCEPTION_STRICT_WARNINGS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-mock -j4
ctest --test-dir build-mock --output-on-failure
./build-mock/mock_demo

cmake -S . -B build-empty -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF \
    -DPERCEPTION_STRICT_WARNINGS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-empty -j4
ctest --test-dir build-empty --output-on-failure
~~~

Mock 与真实构建/安装目录分离。Mock 消费需显式 `PERCEPTION_ACCEPT_MOCK=ON`；no-backend 只测试正式工厂的 NotSupported 行为。两种构建均不是感知实现，不允许生成正式 DEB。
