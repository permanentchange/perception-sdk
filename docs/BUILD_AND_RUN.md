# CenterPoint-Voxel 构建、模型与部署（0.2.0）

本指南面向已具备 CUDA/TensorRT/libspconv 的 Ubuntu 22.04 x86_64 / ARM64 Linux 开发机。仅源码集成候选；实测范围与已知风险见 [VALIDATION](VALIDATION.md)。不要覆盖原业务模型，不卸载系统库，不将烟测当作生产验收。

## 1. 已实测依赖组合

| 项目 | x86 RTX 4090 | Orin NX Super |
|---|---|---|
| 架构 | x86_64 / SM89 | aarch64 / SM87 |
| CUDA | 12.8 | 12.6 |
| TensorRT | 10.3 | 10.3 |
| libspconv | x86_64_cuda12.8 | aarch64_cuda12.8 |
| Protobuf / protoc | 3.12.4 | 3.12.4 |
| yaml-cpp / CMake / GCC | 0.7 / 3.22 / 11.4 | 0.7 / 3.22 / 11.4 |

TensorRT 8.5+ 为当前代码接口要求，并非所有版本已实测；CUDA 11.7 / TRT 8.6 尚需复测。libspconv 的 CUDA 12.6 目录若是 12.8 的软链接，并不意味着有单独编译的 12.6 二进制。固定匹配的 parser、include、lib，记录依赖来源提交及 SHA256。构建依赖应位于独立分发目录；不要求任何其他感知SDK仓库或其构建产物。历史验证基线只在VALIDATION保留。

## 2. 平台安装脚本（推荐）

需要 DEB 安装包时使用 `--package`，不执行普通安装；详见 [DEB 打包与版本查询](PACKAGING.md)。普通安装和 DEB 均提供 `perception-sdk-version --version`，记录构建版本与依赖信息。

从 SDK 仓库根目录执行。先准备独立的 libspconv 分发包以及对应 CUDA/TensorRT/Protobuf/yaml-cpp 开发环境。脚本默认使用此前实测的配置，不自动安装、升级或修改系统依赖。

```bash
# x86_64
bash install_x86_64.sh --check-only
bash install_x86_64.sh

# Jetson Orin (aarch64)
bash install_orin.sh --check-only
bash install_orin.sh
```

仅执行对应平台的一组。两个脚本支持 `--help`、`--check-only`、`--package` 和不带参数的正常安装。架构不符时立即退出并提示正确脚本；不会自动选择其他 CUDA 版本或 GPU 架构。

`--check-only` 使用与安装相同的配置及隔离后的 PATH/LD_LIBRARY_PATH 检查实际指定的 nvcc、CMake/GCC/protoc、必要头文件和库路径、libspconv parser、Protobuf 版本宏；系统 yaml-cpp 文件未找到或 Protobuf 版本宏无法识别时给出警告，最终由 CMake 确认。它不创建构建目录、不配置 CMake、不编译、不安装、不运行 GPU 或推理测试；检查项失败返回 1，参数错误返回 2，检查成功返回 0。正常安装也先执行这些检查。路径/版本检查不是 ABI、动态链接或 GPU 可用性验收。

参数集中在两个脚本开头，亦可用环境变量覆盖（路径请用绝对路径）：

| 参数 | x86_64 默认值 | Orin 默认值 |
|---|---|---|
| SDK_ROOT | 当前目录 | 当前目录 |
| CUDA_ROOT | /usr/local/cuda-12.8 | /usr/local/cuda-12.6 |
| TRT_ROOT | $HOME/TensorRT-10.3.0.26 | /usr |
| TRT_INCLUDE | $TRT_ROOT/include | $TRT_ROOT/include/aarch64-linux-gnu |
| TRT_LIB | $TRT_ROOT/targets/x86_64-linux-gnu/lib | $TRT_ROOT/lib/aarch64-linux-gnu |
| SPCONV_ROOT | $PWD/third_party/libspconv | 同左 |
| SPCONV_LIBRARY | $SPCONV_ROOT/lib/x86_64_cuda12.8/libspconv.so | $SPCONV_ROOT/lib/aarch64_cuda12.8/libspconv.so |
| GPU_ARCH | 89 (RTX 4090) | 87 (Orin) |
| JOBS | 8 | 4 |
| BUILD_DIR | 自动生成 build-x86_64.* | 自动生成 build-orin.* |
| INSTALL_PREFIX | $HOME/.local/perception-sdk | 同左 |
| PROTOC | /usr/bin/protoc | 同左 |
| PB_HEADERS | /usr/include | 同左 |
| PB_LIB | /usr/lib/x86_64-linux-gnu/libprotobuf.so | /usr/lib/aarch64-linux-gnu/libprotobuf.so |

例如：

```bash
CUDA_ROOT=/usr/local/cuda-12.6 \
SPCONV_ROOT="$PWD/third_party/libspconv" JOBS=4 \
INSTALL_PREFIX="$HOME/perception-install" \
bash install_orin.sh --check-only
```

去掉 `--check-only` 并保持相同环境变量即可安装。脚本使用 Release、严格警告、真实 CenterPoint 后端及测试/示例构建，不自动执行测试。默认采用独立的新构建目录，指定已有 BUILD_DIR 时请确保缓存与依赖路径匹配。默认安装前缀已存在时会更新对应文件；保留多个版本请选择不同前缀。

安装后根据脚本打印的实际路径 source 安装目录中的 env.sh，手动执行需要的 ctest、ldd -r 和真实模型烟测；示例执行文件仍位于构建目录。

### 手动配置真实构建

在 SDK 仓库根目录执行。先将匹配的 libspconv 分发包独立部署到 `$PWD/third_party/libspconv`（包含 `include/`、`parser/`、`lib/aarch64_cuda12.8/libspconv.so` 及原许可；不使用指向其他仓库的符号链接）。现有构建若引用其他位置的 libspconv，应先改用独立路径重新构建并通过 `ldd -r`，再移除原位置。下例为 Orin 系统路径：

```bash
CUDA_ROOT=/usr/local/cuda-12.6
TRT_INCLUDE=/usr/include/aarch64-linux-gnu
TRT_LIB=/usr/lib/aarch64-linux-gnu
SPCONV_ROOT="$PWD/third_party/libspconv"
SPCONV_LIB="$SPCONV_ROOT/lib/aarch64_cuda12.8"
GPU_ARCH=87
PB_LIB=/usr/lib/aarch64-linux-gnu/libprotobuf.so
BUILD_DIR="$(mktemp -d "$PWD/build-gpu.XXXXXX")"
export PATH="$CUDA_ROOT/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export LD_LIBRARY_PATH="$CUDA_ROOT/lib64:$CUDA_ROOT/targets/$(uname -m)-linux/lib:$TRT_LIB:$TRT_LIB/nvidia:$SPCONV_LIB"
export CUDA_VISIBLE_DEVICES=0
unset CMAKE_PREFIX_PATH CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH LIBRARY_PATH
```

x86 上设置实际 CUDA12.8 路径、TensorRT include/lib 路径（部分 tar 包 lib 位于 targets/x86_64-linux-gnu/lib）、SPCONV_LIB 为 x86_64_cuda12.8、GPU_ARCH 为实际 SM（4090 为 89），PB_LIB 为系统 x86_64 libprotobuf.so；不要照抄 Orin 的 aarch64 路径。选择物理GPU后，device_id 表示进程内逻辑设备编号。

若 /usr/local 存在旧 Protobuf（Orin 用户环境实测有3.8与系统3.12.4共存），不要全局删库或改软链接。以下隔离步骤适用于 Ubuntu22.04 系统3.12.4，先确认对应系统开发包已安装。

```bash
/usr/bin/protoc --version
test "$(/usr/bin/protoc --version)" = "libprotoc 3.12.4"
test -f "$PB_LIB"
PB_INCLUDE="$BUILD_DIR/protobuf-include"
mkdir -p "$PB_INCLUDE/google"
ln -s /usr/include/google/protobuf "$PB_INCLUDE/google/protobuf"
g++ -isystem "$PB_INCLUDE" -E -dM -x c++ \
  -include google/protobuf/stubs/common.h /dev/null | grep '^#define GOOGLE_PROTOBUF_VERSION 3012004$'
ldd -r "$SPCONV_LIB/libspconv.so"

cmake -S . -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DCMAKE_CXX_FLAGS="-isystem $PB_INCLUDE" \
  -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
  -DCUDAToolkit_ROOT="$CUDA_ROOT" \
  -DCMAKE_CUDA_ARCHITECTURES="$GPU_ARCH" \
  -DPERCEPTION_BUILD_MOCK=OFF \
  -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=ON \
  -DPERCEPTION_BUILD_EXAMPLES=ON -DBUILD_TESTING=ON \
  -DPERCEPTION_STRICT_WARNINGS=ON \
  -DPERCEPTION_ENABLE_CONFIG_TESTS=ON \
  -DCMAKE_INSTALL_LIBDIR=lib \
  -DTENSORRT_INCLUDE_DIR="$TRT_INCLUDE" \
  -DTENSORRT_LIBRARY="$TRT_LIB/libnvinfer.so" \
  -DTENSORRT_PLUGIN_LIBRARY="$TRT_LIB/libnvinfer_plugin.so" \
  -DSPCONV_ROOT="$SPCONV_ROOT" \
  -DSPCONV_LIBRARY="$SPCONV_LIB/libspconv.so" \
  -DProtobuf_PROTOC_EXECUTABLE=/usr/bin/protoc \
  -DProtobuf_INCLUDE_DIR="$PB_INCLUDE" \
  -DProtobuf_LIBRARY="$PB_LIB" \
  -DProtobuf_LIBRARY_RELEASE="$PB_LIB"
cmake --build "$BUILD_DIR" -j4
ldd -r "$BUILD_DIR/libperception.so"
ctest --test-dir "$BUILD_DIR" --output-on-failure
git rev-parse HEAD
sha256sum "$SPCONV_LIB/libspconv.so"
```

检查 ldd -r 无 not found / undefined symbol，实际 Protobuf 为 libprotobuf.so.23 而非旧.so.19。真实构建的5项CTest应包含 pcd_reader、centerpoint_core、unavailable_contract、centerpoint_config、centerpoint_gpu；GPU测试Skipped不视为通过。其他已核验的Protobuf版本应使用对应的头文件、库和protoc，不套用3.12.4检查。所有命令失败均先定位错误，不继续使用不可靠的构建。

## 3. 一次性转换 v8.0 模型包

只需要现有导出目录（其中 model.yaml、centerpoint.scn.onnx、rpn_centerhead.onnx 三个文件），不需要旧应用源码、二进制或配置加载器。Python 3 / PyYAML 仅是转换工具的依赖（Ubuntu: `sudo apt install python3-yaml`）。目标设备已安装的 TensorRT trtexec 用于重新构建 Head Engine。

```bash
WORK_DIR="$HOME/perception_models/centerpoint_v8"
python3 tools/convert_centerpoint_model.py \
  "$HOME/lidar_perception_config" "$WORK_DIR" --assume-ego
(cd "$WORK_DIR" && sha256sum -c SHA256SUMS)
```

`--assume-ego` 是调用者确认模型坐标已经是 Ego，不是自动标定。若有已核验的静态平移/Yaw，使用 `--model-to-ego X Y Z YAW`（米、弧度），两者必须且只能选一个。默认逻辑 CUDA 设备 0，可用 `--device N` 指定。工具自动查找 PATH 中的 trtexec 或 Jetson 的 /usr/src/tensorrt/bin/trtexec；x86 tar 包可显式传 `--trtexec /path/to/trtexec`。在实际部署设备和正确运行环境执行。

输出目录必须不存在，成功后生成：

```text
centerpoint_v8/
  deployment.yaml
  model.yaml
  assets/
    centerpoint.scn.onnx
    rpn_centerhead.onnx
    rpn_centerhead.engine
  SHA256SUMS
  engine-build.log
```

转换工具仅支持已核验的 v8.0 CenterPoint-Voxel 五维单帧、sin/cos 与语义 Tensor 名导出契约。它按源 YAML 转换范围、体素、类别、容量、分数和分组 NMS 参数，拒绝未知/重复字段及不支持的布局。速度保持 unavailable，SDK 固有的分数优先 NMS、Top-K、容量拒绝规则不变；旧 file_list、min_voxels 和未使用的全局 NMS fallback 不进入新 manifest。两个 ONNX 按内容复制，不留软链接；不复制源 Engine 或 end2end 资产。默认使用已实测的 FP16 Head 构建参数、FP16 输入/FP32 输出。构建失败或缺少资产时不发布目标目录；正常转换不修改源目录。实际 ONNX/Engine 的 Tensor、形状及稀疏模型行为由 SDK 加载/推理检验。v8.0 示例仅供参考，不用手工复制模板来转换。

转换后的模型包可独立移动到同等兼容的部署环境，运行时无需原目录、转换器或 Python；不同 GPU/TRT 组合应在目标设备重新转换生成 Engine。确认 SHA256 并完成真实烟测后使用。

## 4. 公共API真实烟测与安装消费

用已同步、拼接和运动补偿的Ego点云；PCD工具只作读取/字段转换，不负责坐标变换或去畸变。

```bash
PCD=/absolute/path/to/ego.pcd
"$BUILD_DIR/centerpoint_pcd_batch" "$WORK_DIR/deployment.yaml" \
  "$PCD" --assume-ego --warmup 3

# 使用单独安装目录，不混用Mock / no-backend。
INSTALL_DIR="$(mktemp -d "$PWD/install-centerpoint.XXXXXX")"
cmake --install "$BUILD_DIR" --prefix "$INSTALL_DIR"
ldd -r "$INSTALL_DIR/lib/libperception.so"
cmake -S examples/consumer -B "$INSTALL_DIR/consumer-build" \
  -DCMAKE_PREFIX_PATH="$INSTALL_DIR" -DPERCEPTION_REQUIRE_CENTERPOINT=ON
cmake --build "$INSTALL_DIR/consumer-build" -j4
"$INSTALL_DIR/consumer-build/consumer"
"$INSTALL_DIR/consumer-build/centerpoint_consumer" "$WORK_DIR/deployment.yaml" \
  "$PCD" --assume-ego --warmup 3
```

消费例从SDK源码目录构建，但仅链接已安装的公开头文件和共享库，不链接内部算法对象或旧SDK。若此前配置未指定CMAKE_INSTALL_LIBDIR=lib，按实际安装路径运行ldd。部署须保持外部依赖可解析，安装不复制libspconv/TRT/模型/测试数据。生产消费者的CMake：

```cmake
find_package(Perception 0.2.0 EXACT CONFIG REQUIRED COMPONENTS CenterPointVoxel)
target_link_libraries(your_target PRIVATE Perception::perception)
```

真实安装后执行上述消费例是独立验收步骤，目前尚未获得双平台实机通过记录。正式DEB、SONAME和外部库许可另行核验。

## 5. 批量回归与诊断

准备相同的一批 Ego PCD 文件，对不同 SDK 构建或平台生成各自 JSONL。使用一致的模型、输入和公共类别语义。数字文件名仅在确为 ns 时间戳时启用 --timestamp-from-stem。

```bash
DATA=/absolute/path/to/common_pcd
"$BUILD_DIR/centerpoint_pcd_batch" "$WORK_DIR/deployment.yaml" "$DATA" \
  --assume-ego --timestamp-from-stem --warmup 3 > new.jsonl 2> new-metrics.log

python3 tools/compare_detections.py baseline.jsonl new.jsonl \
  --timestamp-from-stem --expected-frames 100 > comparison.json
```

baseline.jsonl 为已保存的参考检测结果；工具仅读取结果文件，不运行其他 SDK。非数字文件名去掉两个 --timestamp-from-stem；--expected-frames 按实际数据集设置。两份结果必须具有相同公共类别ID、Ego/中心框/尺寸/角度语义。默认关联门槛是旋转BEV IoU>=0.5、三维中心距离<=0.5m，不是业务精度标准。文件名集合必须一致；显式timestamp模式要求整数ns与文件名一致。输出每帧匹配、双方独有索引、匹配框位置/尺寸/角度/分数误差；不比较速度。0=完成比较，1=指定--require-all-matched且有未匹配目标，2=输入/比较失败。

同次Head和严格Host/Device验证参见算法文档。Orin真实test1/test3同次Head已通过；重复推理严格Yaw容差仍有超限。不要为合入放宽容差或吞掉失败。需要具体差异时使用 --diagnose-inputs 20 输出全部结果；单帧稳态性能与连续场景尾延迟分开测量。保留环境、依赖、功耗/温度、输入和报告。
