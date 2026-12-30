# Shared by the x86_64 and Orin platform entrypoints; not a runtime dependency.
unset LD_PRELOAD

# ---- Command-line mode ----
check_only=0
package_mode=OFF
case "${1:-}" in
    --check-only) check_only=1 ;;
    --package) package_mode=ON ;;
    -h|--help)
        printf 'Usage: bash %s [--check-only | --package]\n' "${0##*/}"
        printf 'Override paths/build options using environment variables (see docs/BUILD_AND_RUN.md).\n'
        printf 'PERCEPTION_ENABLE_CENTERPOINT_VOXEL=ON|OFF; PERCEPTION_ENABLE_BEVFUSION_DET=ON|OFF (both default ON).\n'
        printf 'PERCEPTION_ENABLE_GRAE_3DMOT=ON|OFF; PERCEPTION_ENABLE_CV_PREDICTOR=ON|OFF (both default ON).\n'
        printf 'PERCEPTION_ENABLE_GRAE_KF=ON|OFF (default ON).\n'
        printf 'BUILD_TESTING=ON|OFF; PERCEPTION_BUILD_EXAMPLES=ON|OFF (both default ON).\n'
        printf 'At least one real backend is required. Profiling is disabled by default.\n'
        exit 0 ;;
    "") ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    printf 'Expected at most one option: --check-only or --package\n' >&2
    exit 2
fi
host_arch="$(uname -m)"
if [[ "$host_arch" != "$platform_arch" ]]; then
    printf '[FAIL] %s requires %s; detected %s.\n' "${0##*/}" "$platform_arch" "$host_arch" >&2
    exit 1
fi

# ---- Customizable paths and build options ----
SDK_ROOT="${SDK_ROOT:-$script_dir}"
SDK_ROOT="$(cd -- "$SDK_ROOT" >/dev/null && pwd)"
case "$platform_arch" in
    x86_64)
        CUDA_ROOT="${CUDA_ROOT:-/usr/local/cuda-12.8}"
        TRT_ROOT="${TRT_ROOT:-$HOME/TensorRT-10.3.0.26}"
        TRT_INCLUDE="${TRT_INCLUDE:-$TRT_ROOT/include}"
        TRT_LIB="${TRT_LIB:-$TRT_ROOT/targets/x86_64-linux-gnu/lib}"
        trt_runtime="$TRT_LIB:$TRT_ROOT/lib"
        trt_bins="$TRT_ROOT/targets/x86_64-linux-gnu/bin:$TRT_ROOT/bin"
        GPU_ARCH="${GPU_ARCH:-89}"
        JOBS="${JOBS:-8}"
        build_template=build-x86_64
        ;;
    aarch64)
        CUDA_ROOT="${CUDA_ROOT:-/usr/local/cuda-12.6}"
        TRT_ROOT="${TRT_ROOT:-/usr}"
        TRT_INCLUDE="${TRT_INCLUDE:-$TRT_ROOT/include/aarch64-linux-gnu}"
        TRT_LIB="${TRT_LIB:-$TRT_ROOT/lib/aarch64-linux-gnu}"
        trt_runtime="$TRT_LIB:$TRT_LIB/nvidia"
        trt_bins=/usr/src/tensorrt/bin
        GPU_ARCH="${GPU_ARCH:-87}"
        JOBS="${JOBS:-4}"
        build_template=build-orin
        ;;
esac
SPCONV_ROOT="${SPCONV_ROOT:-$SDK_ROOT/third_party/libspconv}"
SPCONV_LIBRARY="${SPCONV_LIBRARY:-$SPCONV_ROOT/lib/${host_arch}_cuda12.8/libspconv.so}"
PERCEPTION_ENABLE_CENTERPOINT_VOXEL="${PERCEPTION_ENABLE_CENTERPOINT_VOXEL:-ON}"
PERCEPTION_ENABLE_BEVFUSION_DET="${PERCEPTION_ENABLE_BEVFUSION_DET:-ON}"
PERCEPTION_ENABLE_GRAE_3DMOT="${PERCEPTION_ENABLE_GRAE_3DMOT:-ON}"
PERCEPTION_ENABLE_GRAE_KF="${PERCEPTION_ENABLE_GRAE_KF:-ON}"
PERCEPTION_ENABLE_CV_PREDICTOR="${PERCEPTION_ENABLE_CV_PREDICTOR:-ON}"
BUILD_TESTING="${BUILD_TESTING:-ON}"
PERCEPTION_BUILD_EXAMPLES="${PERCEPTION_BUILD_EXAMPLES:-ON}"
for option in PERCEPTION_ENABLE_CENTERPOINT_VOXEL PERCEPTION_ENABLE_BEVFUSION_DET \
              PERCEPTION_ENABLE_GRAE_3DMOT PERCEPTION_ENABLE_GRAE_KF PERCEPTION_ENABLE_CV_PREDICTOR BUILD_TESTING PERCEPTION_BUILD_EXAMPLES; do
    value="${!option}"
    value="${value^^}"
    if [[ "$value" != ON && "$value" != OFF ]]; then
        printf '[FAIL] %s must be ON or OFF\n' "$option" >&2
        exit 1
    fi
    printf -v "$option" '%s' "$value"
done
if [[ "$PERCEPTION_ENABLE_CENTERPOINT_VOXEL" == OFF && "$PERCEPTION_ENABLE_BEVFUSION_DET" == OFF &&
      "$PERCEPTION_ENABLE_GRAE_3DMOT" == OFF && "$PERCEPTION_ENABLE_GRAE_KF" == OFF && "$PERCEPTION_ENABLE_CV_PREDICTOR" == OFF ]]; then
    printf '[FAIL] At least one real backend must be enabled\n' >&2
    exit 1
fi
needs_gpu=OFF
if [[ "$PERCEPTION_ENABLE_CENTERPOINT_VOXEL" == ON || "$PERCEPTION_ENABLE_BEVFUSION_DET" == ON || "$PERCEPTION_ENABLE_GRAE_3DMOT" == ON || "$PERCEPTION_ENABLE_GRAE_KF" == ON ]]; then
    needs_gpu=ON
fi
# These two backends actually require CUDA compilation and the sparse parser.
needs_sparse=OFF
if [[ "$PERCEPTION_ENABLE_CENTERPOINT_VOXEL" == ON || "$PERCEPTION_ENABLE_BEVFUSION_DET" == ON ]]; then
    needs_sparse=ON
fi
INSTALL_PREFIX="${INSTALL_PREFIX:-$HOME/.local/perception-sdk}"
DIST_DIR="${DIST_DIR:-$SDK_ROOT/dist}"
DEB_REVISION="${DEB_REVISION:-1}"
DEB_MAINTAINER="${DEB_MAINTAINER:-Perception SDK maintainers}"
PROTOC="${PROTOC:-/usr/bin/protoc}"
PB_HEADERS="${PB_HEADERS:-/usr/include}"
PB_LIB="${PB_LIB:-/usr/lib/$host_arch-linux-gnu/libprotobuf.so}"

# ---- Clean build environment ----
INSTALL_PREFIX="$(realpath -m "$INSTALL_PREFIX")"
INSTALL_LIBDIR=lib
if [[ "$package_mode" == ON ]]; then
    INSTALL_PREFIX=/usr
    INSTALL_LIBDIR="lib/$host_arch-linux-gnu"
    DIST_DIR="$(realpath -m "$DIST_DIR")"
fi
export PATH="/usr/bin:/bin:/usr/sbin:/sbin"
RUNTIME_LIBS="/usr/lib/$host_arch-linux-gnu"
if [[ "$needs_gpu" == ON ]]; then
    export PATH="$CUDA_ROOT/bin:$PATH"
    RUNTIME_LIBS="$CUDA_ROOT/lib64:$CUDA_ROOT/targets/$host_arch-linux/lib:$trt_runtime:$RUNTIME_LIBS"
fi
if [[ "$needs_sparse" == ON ]]; then
    RUNTIME_LIBS+=":$(dirname "$SPCONV_LIBRARY"):$(dirname "$PB_LIB")"
fi
RUNTIME_LIBS+=":/usr/lib/$host_arch-linux-gnu"
export LD_LIBRARY_PATH="$RUNTIME_LIBS"
unset CMAKE_PREFIX_PATH CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH LIBRARY_PATH

# ---- Read-only preflight (also runs before normal installation) ----
errors=0
check_file() {
    if [[ -f "$1" && -r "$1" ]]; then
        printf '[OK]   %s\n' "$1"
    else
        printf '[FAIL] missing/unreadable file: %s\n' "$1" >&2
        errors=$((errors + 1))
    fi
}
check_tool() {
    local version
    if [[ -x "$1" ]] && version="$("$1" --version 2>&1)"; then
        printf '[OK]   %s\n%s\n' "$1" "$version"
    else
        printf '[FAIL] cannot execute %s --version\n' "$1" >&2
        errors=$((errors + 1))
    fi
}

printf '\n===== Environment check =====\n'
printf 'Platform: %s | JOBS=%s\n' "$host_arch" "$JOBS"
if [[ "$needs_sparse" == ON ]]; then
    printf 'CUDA kernel architecture: %s\n' "$GPU_ARCH"
elif [[ "$needs_gpu" == ON ]]; then
    printf 'CUDA kernel architecture: external engines (no CUDA compilation)\n'
else
    printf 'CPU-only algorithms (no GPU dependencies)\n'
fi
printf 'Backends: CenterPointVoxel=%s | BEVFusionDet=%s | GRAE3DMOT=%s | GRAEKFTracker=%s | CVPredictor=%s\n' "$PERCEPTION_ENABLE_CENTERPOINT_VOXEL" "$PERCEPTION_ENABLE_BEVFUSION_DET" "$PERCEPTION_ENABLE_GRAE_3DMOT" "$PERCEPTION_ENABLE_GRAE_KF" "$PERCEPTION_ENABLE_CV_PREDICTOR"
printf 'Tests=%s | Examples=%s\n' "$BUILD_TESTING" "$PERCEPTION_BUILD_EXAMPLES"
printf 'Profiling: runtime opt-in (disabled by default)\n'
printf 'SDK_ROOT=%s\nCUDA_ROOT=%s\nTRT_INCLUDE=%s\nTRT_LIB=%s\n' "$SDK_ROOT" "$CUDA_ROOT" "$TRT_INCLUDE" "$TRT_LIB"
if [[ "$needs_sparse" == ON ]]; then
    printf 'SPCONV_ROOT=%s\nSPCONV_LIBRARY=%s\nPROTOC=%s\nPB_HEADERS=%s\nPB_LIB=%s\n' "$SPCONV_ROOT" "$SPCONV_LIBRARY" "$PROTOC" "$PB_HEADERS" "$PB_LIB"
fi
printf 'BUILD_DIR=%s\nINSTALL_PREFIX=%s\n' "${BUILD_DIR:-auto (created only for install)}" "$INSTALL_PREFIX"
check_file "$SDK_ROOT/CMakeLists.txt"
if [[ "$PERCEPTION_ENABLE_CENTERPOINT_VOXEL" == ON ]]; then
    check_file "$SDK_ROOT/cmake/CenterPoint.cmake"
fi
check_tool /usr/bin/cmake
check_tool /usr/bin/g++
if [[ "$needs_gpu" == ON ]]; then
    check_file "$CUDA_ROOT/include/cuda_runtime_api.h"
    check_file "$TRT_INCLUDE/NvInfer.h"
    check_file "$TRT_INCLUDE/NvInferVersion.h"
    check_file "$TRT_LIB/libnvinfer.so"
fi
if [[ "$needs_sparse" == ON ]]; then
    check_tool "$CUDA_ROOT/bin/nvcc"
    check_file "$CUDA_ROOT/include/cuda_runtime.h"
    check_file "$TRT_LIB/libnvinfer_plugin.so"
fi
if [[ "$PERCEPTION_ENABLE_GRAE_3DMOT" == ON ]]; then
    check_file "$SDK_ROOT/cmake/GRAE3DMOT.cmake"
fi
if [[ "$needs_gpu" == ON && -r "$TRT_INCLUDE/NvInferVersion.h" ]]; then
    awk '/^#define NV_TENSORRT_(MAJOR|MINOR|PATCH|BUILD)[[:space:]]/ {print "       " $0}' "$TRT_INCLUDE/NvInferVersion.h"
fi
if [[ "$needs_sparse" == ON ]]; then
    for relative in include/spconv/engine.hpp include/spconv/tensor.hpp \
        parser/onnx-parser.cpp parser/onnx-parser.hpp \
        parser/onnx/onnx-ml.proto parser/onnx/onnx-operators-ml.proto; do
        check_file "$SPCONV_ROOT/$relative"
    done
    check_file "$SPCONV_LIBRARY"
    check_tool "$PROTOC"
    check_file "$PB_HEADERS/google/protobuf/stubs/common.h"
    check_file "$PB_LIB"
    # The tested Ubuntu 22.04 Protobuf headers expose a numeric version macro.
    # Report mismatches before CMake; CMake remains authoritative for other versions.
    if [[ -r "$PB_HEADERS/google/protobuf/stubs/common.h" && -x "$PROTOC" ]]; then
        pb_number="$(awk '$1=="#define" && $2=="GOOGLE_PROTOBUF_VERSION" {print $3; exit}' "$PB_HEADERS/google/protobuf/stubs/common.h")"
        if [[ "$pb_number" =~ ^[0-9]{1,9}$ ]]; then
            pb_major=$((10#$pb_number / 1000000))
            pb_minor=$((10#$pb_number / 1000 % 1000))
            pb_patch=$((10#$pb_number % 1000))
            expected_protoc="$pb_major.$pb_minor.$pb_patch"
            if (( pb_major >= 4 )); then expected_protoc="$pb_minor.$pb_patch"; fi
            actual_protoc="$("$PROTOC" --version 2>/dev/null || true)"
            if [[ "$actual_protoc" == "libprotoc $expected_protoc" ]]; then
                printf '[OK]   Protobuf headers and protoc match: %s.%s.%s\n' "$pb_major" "$pb_minor" "$pb_patch"
            else
                printf '[FAIL] Protobuf headers require protoc %s; got %s\n' "$expected_protoc" "$actual_protoc" >&2
                errors=$((errors + 1))
            fi
        else
            printf '[WARN] Protobuf header version not detected; CMake will check it.\n'
        fi
    fi
fi
# Ubuntu package defaults. Other installations are resolved by CMake itself.
if [[ -r /usr/include/yaml-cpp/yaml.h && -r /usr/lib/$host_arch-linux-gnu/libyaml-cpp.so ]]; then
    printf '[OK]   System yaml-cpp development files\n'
else
    printf '[WARN] System yaml-cpp development files not found; ensure yaml-cpp CONFIG is available (Ubuntu: libyaml-cpp-dev).\n'
fi
# These TensorRT 10 backends share the same minimum version requirement.
if [[ "$PERCEPTION_ENABLE_BEVFUSION_DET" == ON || "$PERCEPTION_ENABLE_GRAE_3DMOT" == ON || "$PERCEPTION_ENABLE_GRAE_KF" == ON ]]; then
    if [[ -r "$TRT_INCLUDE/NvInferVersion.h" ]]; then
        if ! awk '$1=="#define" && $2=="NV_TENSORRT_MAJOR" {major=$3}
                  $1=="#define" && $2=="NV_TENSORRT_MINOR" {minor=$3}
                  END {exit !(major=="10" && minor ~ /^[0-9]+$/ && minor+0>=3)}' "$TRT_INCLUDE/NvInferVersion.h"; then
            printf '[FAIL] BEVFusionDet/GRAE3DMOT/GRAEKFTracker require TensorRT 10.3 or later within major 10.\n' >&2
            errors=$((errors + 1))
        fi
    fi
fi
if [[ "$PERCEPTION_ENABLE_GRAE_KF" == ON ]]; then
    check_file "$SDK_ROOT/cmake/GRAEKF.cmake"
    if [[ ! -r /usr/include/eigen3/Eigen/Core ]]; then
        printf '[WARN] GRAEKF requires Eigen3; install libeigen3-dev or provide Eigen3 CONFIG.\n'
    fi
fi
if [[ "$PERCEPTION_ENABLE_BEVFUSION_DET" == ON ]]; then
    check_file "$SDK_ROOT/cmake/BEVFusionDet.cmake"
    if [[ -r /usr/include/eigen3/Eigen/Core ]]; then
        printf '[OK]   System Eigen3 development headers\n'
    else
        printf '[WARN] Eigen3 not found at the system path; install libeigen3-dev or provide Eigen3 CONFIG to CMake.\n'
    fi
    if [[ "$PERCEPTION_BUILD_EXAMPLES" == ON ]]; then
        if [[ -r /usr/include/jpeglib.h && -r /usr/lib/$host_arch-linux-gnu/libjpeg.so ]]; then
            printf '[OK]   System JPEG development files (BEVFusionDet demo)\n'
        else
            printf '[WARN] System JPEG development files not found; BEVFusionDet demo requires libjpeg-dev.\n'
        fi
        if [[ -r /usr/include/png.h && -r /usr/lib/$host_arch-linux-gnu/libpng.so ]]; then
            printf '[OK]   System PNG development files (BEVFusionDet demo)\n'
        else
            printf '[WARN] System PNG development files not found; BEVFusionDet demo requires libpng-dev.\n'
        fi
    fi
fi
if [[ ! "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
    printf '[FAIL] JOBS must be a positive integer\n' >&2
    errors=$((errors + 1))
fi
if [[ "$package_mode" == ON ]]; then
    printf 'DEB output: %s | revision: %s\n' "$DIST_DIR" "$DEB_REVISION"
    check_tool /usr/bin/cpack
    check_tool /usr/bin/dpkg-deb
    check_tool /usr/bin/readelf
    if [[ ! "$DEB_REVISION" =~ ^[1-9][0-9]*$ ]]; then
        printf '[FAIL] DEB_REVISION must be a positive integer\n' >&2
        errors=$((errors + 1))
    fi
fi
if (( errors > 0 )); then
    printf '\nEnvironment check failed: %s error(s). No build or install started.\n' "$errors" >&2
    exit 1
fi
printf '\nEnvironment preflight passed (path/version checks only).\n'
if [[ "$check_only" == 1 ]]; then
    printf 'Check only: no build directory created, no compilation, no installation.\n'
    exit 0
fi

BUILD_DIR="${BUILD_DIR:-$(mktemp -d "$SDK_ROOT/$build_template.XXXXXX")}"
BUILD_DIR="$(realpath -m "$BUILD_DIR")"

# Only the selected backends contribute compiler and dependency arguments.
cmake_args=(
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_CXX_COMPILER=/usr/bin/g++
    -DPERCEPTION_BUILD_MOCK=OFF
    -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL="$PERCEPTION_ENABLE_CENTERPOINT_VOXEL"
    -DPERCEPTION_ENABLE_BEVFUSION_DET="$PERCEPTION_ENABLE_BEVFUSION_DET"
    -DPERCEPTION_ENABLE_GRAE_3DMOT="$PERCEPTION_ENABLE_GRAE_3DMOT"
    -DPERCEPTION_ENABLE_GRAE_KF="$PERCEPTION_ENABLE_GRAE_KF"
    -DPERCEPTION_ENABLE_CV_PREDICTOR="$PERCEPTION_ENABLE_CV_PREDICTOR"
    -DPERCEPTION_BUILD_EXAMPLES="$PERCEPTION_BUILD_EXAMPLES"
    -DPERCEPTION_STRICT_WARNINGS=ON
    -DPERCEPTION_ENABLE_CONFIG_TESTS=ON
    -DBUILD_TESTING="$BUILD_TESTING"
    -DCMAKE_INSTALL_LIBDIR="$INSTALL_LIBDIR"
    -DCMAKE_INSTALL_BINDIR=bin
    -DCMAKE_INSTALL_INCLUDEDIR=include
    -DCMAKE_INSTALL_DATADIR=share
    -DCMAKE_INSTALL_PREFIX="$INSTALL_PREFIX"
    -DPERCEPTION_ENABLE_DEB="$package_mode"
    -DPERCEPTION_DEB_REVISION="$DEB_REVISION"
    -DPERCEPTION_DEB_MAINTAINER="$DEB_MAINTAINER"
)
if [[ "$needs_gpu" == ON ]]; then
    cmake_args+=(-DCUDAToolkit_ROOT="$CUDA_ROOT" -DTENSORRT_INCLUDE_DIR="$TRT_INCLUDE" -DTENSORRT_LIBRARY="$TRT_LIB/libnvinfer.so")
fi
if [[ "$needs_sparse" == ON ]]; then
    # Prefer matching system Protobuf headers over /usr/local.
    PB_INCLUDE="$BUILD_DIR/protobuf-include"
    mkdir -p "$PB_INCLUDE/google"
    ln -sfn "$PB_HEADERS/google/protobuf" "$PB_INCLUDE/google/protobuf"
    cmake_args+=(
        -DCMAKE_CXX_FLAGS="-isystem \"$PB_INCLUDE\""
        -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc"
        -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++
        -DCMAKE_CUDA_ARCHITECTURES="$GPU_ARCH"
        -DTENSORRT_PLUGIN_LIBRARY="$TRT_LIB/libnvinfer_plugin.so"
        -DSPCONV_ROOT="$SPCONV_ROOT"
        -DSPCONV_LIBRARY="$SPCONV_LIBRARY"
        -DProtobuf_PROTOC_EXECUTABLE="$PROTOC"
        -DProtobuf_INCLUDE_DIR="$PB_INCLUDE"
        -DProtobuf_LIBRARY="$PB_LIB"
        -DProtobuf_LIBRARY_RELEASE="$PB_LIB"
    )
fi
# ---- Configure, build, install ----
cmake -S "$SDK_ROOT" -B "$BUILD_DIR" "${cmake_args[@]}"
cmake --build "$BUILD_DIR" -j "$JOBS"
if [[ "$package_mode" == ON ]]; then
    # Package in a staging directory; never install into /usr on the builder.
    mkdir -p "$DIST_DIR"
    cpack --config "$BUILD_DIR/CPackConfig.cmake" -G DEB -B "$DIST_DIR"
    printf '\nDEB output directory: %s\nBuild directory: %s\n' "$DIST_DIR" "$BUILD_DIR"
    printf 'Build version: %q --version\n' "$BUILD_DIR/perception-sdk-version"
    if [[ "$BUILD_TESTING" == ON ]]; then
        printf 'Manual tests: ctest --test-dir %q --output-on-failure\n' "$BUILD_DIR"
    fi
    exit 0
fi
cmake --install "$BUILD_DIR"

# ---- Optional runtime environment for a new terminal ----
# Source this file to select this installation and its matching dependencies.
{
    printf 'export LD_LIBRARY_PATH=%q\n' "$INSTALL_PREFIX/lib:$RUNTIME_LIBS"
    printf 'export CMAKE_PREFIX_PATH=%q\n' "$INSTALL_PREFIX"
    if [[ "$needs_gpu" == ON ]]; then
        printf 'export PATH=%q:"$PATH"\n' "$INSTALL_PREFIX/bin:$CUDA_ROOT/bin:$trt_bins"
    else
        printf 'export PATH=%q:"$PATH"\n' "$INSTALL_PREFIX/bin"
    fi
} > "$INSTALL_PREFIX/env.sh"

printf '\nBuild directory: %s\nInstall prefix: %s\n' "$BUILD_DIR" "$INSTALL_PREFIX"
printf 'Runtime: source %q\n' "$INSTALL_PREFIX/env.sh"
printf 'Version: %q --version\n' "$INSTALL_PREFIX/bin/perception-sdk-version"
if [[ "$BUILD_TESTING" == ON ]]; then
    printf 'Manual tests: ctest --test-dir %q --output-on-failure\n' "$BUILD_DIR"
fi
printf 'Manual link check: ldd -r %q\n' "$INSTALL_PREFIX/lib/libperception.so"

if [[ "$PERCEPTION_BUILD_EXAMPLES" == ON && "$PERCEPTION_ENABLE_CENTERPOINT_VOXEL" == ON ]]; then
    printf 'CenterPoint benchmark: python3 %q DEPLOYMENT.yaml --pcd-file POINTS.pcd --demo %q --profile\n' \
        "$SDK_ROOT/tools/centerpoint_voxel/benchmark_centerpoint_voxel.py" "$BUILD_DIR/centerpoint_voxel_demo"
fi
if [[ "$PERCEPTION_BUILD_EXAMPLES" == ON && "$PERCEPTION_ENABLE_BEVFUSION_DET" == ON ]]; then
    printf 'BEVFusionDet benchmark: python3 %q --runtime RUNTIME.yaml --nus-root RECORDING --demo %q --profile\n' \
        "$SDK_ROOT/tools/bevfusion_det/benchmark_bevfusion_det.py" "$BUILD_DIR/bevfusion_det_demo"
fi
if [[ "$PERCEPTION_BUILD_EXAMPLES" == ON && "$PERCEPTION_ENABLE_GRAE_3DMOT" == ON ]]; then
    printf 'GRAE benchmark: python3 %q DEPLOYMENT.yaml --detections-dir DETECTOR_RUN --nus-root RECORDING --demo %q --profile\n' \
        "$SDK_ROOT/tools/grae_3dmot/benchmark_grae_3dmot.py" "$BUILD_DIR/grae_3dmot_demo"
    if [[ "$PERCEPTION_ENABLE_CENTERPOINT_VOXEL" == ON ]]; then
        printf 'CenterPoint + GRAE: python3 %q DETECTOR.yaml --tracker-config GRAE.yaml --nus-root RECORDING --demo %q --profile\n' \
            "$SDK_ROOT/tools/centerpoint_grae/benchmark_centerpoint_grae.py" "$BUILD_DIR/centerpoint_grae_demo"
    fi
    if [[ "$PERCEPTION_ENABLE_BEVFUSION_DET" == ON ]]; then
        printf 'BEVFusionDet + GRAE: python3 %q --runtime RUNTIME.yaml --nus-root RECORDING --tracker-config GRAE.yaml --demo %q --profile\n' \
            "$SDK_ROOT/tools/bevfusion_det_grae/benchmark_bevfusion_det_grae.py" "$BUILD_DIR/bevfusion_det_grae_demo"
    fi
fi

if [[ "$PERCEPTION_BUILD_EXAMPLES" == ON && "$PERCEPTION_ENABLE_GRAE_3DMOT" == ON && "$PERCEPTION_ENABLE_CV_PREDICTOR" == ON ]]; then
    for detector in centerpoint bevfusion_det; do
        if [[ "$detector" == centerpoint && "$PERCEPTION_ENABLE_CENTERPOINT_VOXEL" != ON ]]; then continue; fi
        if [[ "$detector" == bevfusion_det && "$PERCEPTION_ENABLE_BEVFUSION_DET" != ON ]]; then continue; fi
        printf 'Detection + GRAE + CV demo: %q (tools/%s_grae_cv_predictor/)\n' "$BUILD_DIR/${detector}_grae_cv_predictor_demo" "$detector"
    done
fi

if [[ "$PERCEPTION_BUILD_EXAMPLES" == ON && "$PERCEPTION_ENABLE_GRAE_KF" == ON ]]; then
    printf 'GRAEKF benchmark: python3 %q GRAEKF.yaml --detections-dir DETECTOR_RUN --nus-root RECORDING --demo %q --profile\n' \
        "$SDK_ROOT/tools/grae_kf/benchmark_grae_kf.py" "$BUILD_DIR/grae_kf_demo"
    if [[ "$PERCEPTION_ENABLE_CENTERPOINT_VOXEL" == ON ]]; then
        printf 'CenterPoint + GRAEKF: python3 %q DETECTOR.yaml --tracker-config GRAEKF.yaml --nus-root RECORDING --demo %q --profile\n' \
            "$SDK_ROOT/tools/centerpoint_grae_kf/benchmark_centerpoint_grae_kf.py" "$BUILD_DIR/centerpoint_grae_kf_demo"
    fi
    if [[ "$PERCEPTION_ENABLE_BEVFUSION_DET" == ON ]]; then
        printf 'BEVFusionDet + GRAEKF: python3 %q --runtime RUNTIME.yaml --tracker-config GRAEKF.yaml --nus-root RECORDING --demo %q --profile\n' \
            "$SDK_ROOT/tools/bevfusion_det_grae_kf/benchmark_bevfusion_det_grae_kf.py" "$BUILD_DIR/bevfusion_det_grae_kf_demo"
    fi
fi
