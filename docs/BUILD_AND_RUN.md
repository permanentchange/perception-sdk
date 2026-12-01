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

TensorRT 8.5+ 为当前代码接口要求，并非所有版本已实测；CUDA 11.7 / TRT 8.6 尚需复测。libspconv 的 CUDA 12.6 目录若是 12.8 的软链接，并不意味着有单独编译的 12.6 二进制。固定匹配的 parser、include、lib，记录依赖来源提交及 SHA256。迁移来源是旧仓库9e7d2f7；Orin A/B性能对照另外使用feat/jetpack6@eaafddc，不混淆两者。

## 2. 配置真实构建

在 SDK 仓库根目录执行。下例为 Orin 已实测的系统路径：

```bash
CUDA_ROOT=/usr/local/cuda-12.6
TRT_INCLUDE=/usr/include/aarch64-linux-gnu
TRT_LIB=/usr/lib/aarch64-linux-gnu
SPCONV_ROOT="$HOME/lidar-inference-tool/third_party/libspconv"
SPCONV_LIB="$SPCONV_ROOT/lib/aarch64_cuda12.8"
GPU_ARCH=87
PB_LIB=/usr/lib/aarch64-linux-gnu/libprotobuf.so
BUILD_DIR="$(mktemp -d "$PWD/build-gpu.XXXXXX")"
export PATH="$CUDA_ROOT/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export LD_LIBRARY_PATH="$CUDA_ROOT/lib64:$CUDA_ROOT/targets/aarch64-linux/lib:$TRT_LIB:$TRT_LIB/nvidia:$SPCONV_LIB"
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
git -C "$SPCONV_ROOT" rev-parse HEAD
```

检查 ldd -r 无 not found / undefined symbol，实际 Protobuf 为 libprotobuf.so.23 而非旧.so.19。真实构建的5项CTest应包含 pcd_reader、centerpoint_core、unavailable_contract、centerpoint_config、centerpoint_gpu；GPU测试Skipped不视为通过。其他已核验的Protobuf版本应使用对应的头文件、库和protoc，不套用3.12.4检查。所有命令失败均先定位错误，不继续使用不可靠的构建。

## 3. 独立准备 v8.0 模型包

假定已核验原模型的v8.0参数、Tensor名与样例一致，实际模型坐标与Ego一致，速度暂不发布。原目录只读，建立新包：

```bash
MODEL_DIR="$HOME/lidar_perception_config"
WORK_DIR="$BUILD_DIR/model-v8"
mkdir -p "$WORK_DIR/assets"
cp "$MODEL_DIR/centerpoint.scn.onnx" "$WORK_DIR/assets/"
cp "$MODEL_DIR/rpn_centerhead.onnx" "$WORK_DIR/assets/"
cp "$MODEL_DIR/model.yaml" "$WORK_DIR/source-model.yaml"
cp models/centerpoint_voxel/model.v8.example.yaml "$WORK_DIR/model.yaml"
printf 'model_config_path: model.yaml\ndevice_id: 0\nego_frame_id: ego\n' > "$WORK_DIR/deployment.yaml"
```

检查原source-model.yaml与样例的全部字段，而不只看version。样例是用户实测v8的manifest，不适用于任意同名模型。坐标、强度、has_intensity、物理速度以及训练阈值需要独立确认；identity model_to_ego不是自动外参。旧v8的min_voxels配置不属于新manifest，超容量行为和NMS排序差异见算法文档。

Orin 的 trtexec 通常在 /usr/src/tensorrt/bin/trtexec，x86选择实际TRT10.3安装路径。为目标GPU重新构建，不复制另一平台Engine。

```bash
TRTEXEC=/usr/src/tensorrt/bin/trtexec
"$TRTEXEC" --onnx="$WORK_DIR/assets/rpn_centerhead.onnx" \
  --saveEngine="$WORK_DIR/assets/rpn_centerhead.engine" \
  --fp16 --inputIOFormats=fp16:chw --outputIOFormats=fp32:chw \
  --profilingVerbosity=detailed --skipInference
sha256sum "$WORK_DIR"/assets/* "$WORK_DIR"/*.yaml > "$WORK_DIR/SHA256SUMS"
```

v8 Head输入FP16[1,256,40,60]、36个FP32输出，样例按明确语义名绑定。生成Engine成功不等于模型推理成功。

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

准备仅包含同一批 .pcd 的目录（不混BIN或重复样本），新旧进程各自隔离运行依赖，使用相同SCN/本机Engine、模型参数和已映射公共类别。旧版按其CLI的实际版本选择参数，详见对应仓库。数字文件名仅在确为ns时间戳时启用 --timestamp-from-stem。

```bash
DATA=/absolute/path/to/common_pcd
"$BUILD_DIR/centerpoint_pcd_batch" "$WORK_DIR/deployment.yaml" "$DATA" \
  --assume-ego --timestamp-from-stem --warmup 3 > new.jsonl 2> new-metrics.log

python3 tools/compare_detections.py \
  /absolute/path/to/old/sequence_detections.jsonl new.jsonl \
  --timestamp-from-stem --expected-frames 100 > comparison.json
```

旧版本使用infer_debug_tool的目录模式输出sequence_detections.jsonl；建议先固定旧提交并记录所有输入/资产哈希。旧9e7d2f7和feat/jetpack6的CLI选项不同，请先查 -h。非数字文件名去掉两个 --timestamp-from-stem；--expected-frames 按实际数据集设置。比较器也支持两份新SDK batch JSONL，必须具有同样的公共类别ID、Ego/中心框/尺寸/角度语义。默认关联门槛是旋转BEV IoU>=0.5、三维中心距离<=0.5m，不是业务精度标准。文件名集合必须完全一致；显式timestamp模式要求两份ns整数与文件名一致。输出各帧匹配、双方独有索引、匹配框位置/尺寸/角度/分数误差；不比较速度。0=完成比较，1=指定--require-all-matched且有未匹配目标，2=输入/比较失败。全部匹配也不代表精度合格；已知NMS排序变化应单独解释。

同次Head和严格Host/Device验证参见算法文档。Orin真实test1/test3同次Head已通过；重复推理严格Yaw容差仍有超限。不要为合入放宽容差或吞掉失败。需要具体差异时使用 --diagnose-inputs 20 输出全部结果；单帧稳态性能与连续场景尾延迟分开测量。保留环境、依赖、功耗/温度、输入和报告。
