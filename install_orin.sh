#!/usr/bin/env bash
# Ubuntu 22.04 / Jetson Orin NX / JetPack 6.2: CUDA 12.6 + TensorRT 10.3.
# SDK_ROOT defaults to this script's directory; environment overrides are supported.
# PERCEPTION_ENABLE_CENTERPOINT_VOXEL and PERCEPTION_ENABLE_BEVFUSION_DET:
# ON/OFF, both default ON; at least one real backend is required.
set -euo pipefail
unset LD_PRELOAD

# ---- Command-line mode ----
check_only=0
package_mode=OFF
case "${1:-}" in
    --check-only) check_only=1 ;;
    --package) package_mode=ON ;;
    -h|--help)
        printf 'Usage: bash install_orin.sh [--check-only | --package]\n'
        printf 'Override paths/build options using environment variables (see docs/BUILD_AND_RUN.md).\n'
        printf 'PERCEPTION_ENABLE_CENTERPOINT_VOXEL=ON|OFF; PERCEPTION_ENABLE_BEVFUSION_DET=ON|OFF (both default ON).\n'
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
if [[ "$host_arch" != "aarch64" ]]; then
    printf '[FAIL] install_orin.sh requires aarch64; detected %s.\n' "$host_arch" >&2
    printf 'Use install_x86_64.sh on the other supported platform.\n' >&2
    exit 1
fi

# ---- Customizable paths and build options ----
# This is the same CUDA 12.8 ARM64 libspconv distribution used with CUDA 12.6.
SDK_ROOT="${SDK_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)}"
SDK_ROOT="$(cd -- "$SDK_ROOT" >/dev/null && pwd)"
CUDA_ROOT="${CUDA_ROOT:-/usr/local/cuda-12.6}"
TRT_ROOT="${TRT_ROOT:-/usr}"
TRT_INCLUDE="${TRT_INCLUDE:-$TRT_ROOT/include/aarch64-linux-gnu}"
TRT_LIB="${TRT_LIB:-$TRT_ROOT/lib/aarch64-linux-gnu}"
SPCONV_ROOT="${SPCONV_ROOT:-$SDK_ROOT/third_party/libspconv}"
SPCONV_LIBRARY="${SPCONV_LIBRARY:-$SPCONV_ROOT/lib/aarch64_cuda12.8/libspconv.so}"
GPU_ARCH="${GPU_ARCH:-87}"
JOBS="${JOBS:-4}"
PERCEPTION_ENABLE_CENTERPOINT_VOXEL="${PERCEPTION_ENABLE_CENTERPOINT_VOXEL:-ON}"
PERCEPTION_ENABLE_CENTERPOINT_VOXEL="${PERCEPTION_ENABLE_CENTERPOINT_VOXEL^^}"
PERCEPTION_ENABLE_BEVFUSION_DET="${PERCEPTION_ENABLE_BEVFUSION_DET:-ON}"
PERCEPTION_ENABLE_BEVFUSION_DET="${PERCEPTION_ENABLE_BEVFUSION_DET^^}"
INSTALL_PREFIX="${INSTALL_PREFIX:-$HOME/.local/perception-sdk}"
DIST_DIR="${DIST_DIR:-$SDK_ROOT/dist}"
DEB_REVISION="${DEB_REVISION:-1}"
DEB_MAINTAINER="${DEB_MAINTAINER:-Perception SDK maintainers}"
PROTOC="${PROTOC:-/usr/bin/protoc}"
PB_HEADERS="${PB_HEADERS:-/usr/include}"
PB_LIB="${PB_LIB:-/usr/lib/aarch64-linux-gnu/libprotobuf.so}"

# ---- Clean build environment ----
INSTALL_PREFIX="$(realpath -m "$INSTALL_PREFIX")"
INSTALL_LIBDIR=lib
if [[ "$package_mode" == ON ]]; then
    INSTALL_PREFIX=/usr
    INSTALL_LIBDIR="lib/$host_arch-linux-gnu"
    DIST_DIR="$(realpath -m "$DIST_DIR")"
fi
export PATH="$CUDA_ROOT/bin:/usr/bin:/bin:/usr/sbin:/sbin"
RUNTIME_LIBS="$CUDA_ROOT/lib64:$CUDA_ROOT/targets/aarch64-linux/lib:$TRT_LIB:$TRT_LIB/nvidia:$(dirname "$SPCONV_LIBRARY"):$(dirname "$PB_LIB"):/usr/lib/aarch64-linux-gnu"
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
printf 'Platform: %s | GPU_ARCH=%s | JOBS=%s\n' "$host_arch" "$GPU_ARCH" "$JOBS"
printf 'Backends: CenterPointVoxel=%s | BEVFusionDet=%s\n' "$PERCEPTION_ENABLE_CENTERPOINT_VOXEL" "$PERCEPTION_ENABLE_BEVFUSION_DET"
printf 'Profiling: runtime opt-in (disabled by default)\n'
printf 'SDK_ROOT=%s\nCUDA_ROOT=%s\nTRT_INCLUDE=%s\nTRT_LIB=%s\n' "$SDK_ROOT" "$CUDA_ROOT" "$TRT_INCLUDE" "$TRT_LIB"
printf 'SPCONV_ROOT=%s\nSPCONV_LIBRARY=%s\nPROTOC=%s\nPB_HEADERS=%s\nPB_LIB=%s\n' "$SPCONV_ROOT" "$SPCONV_LIBRARY" "$PROTOC" "$PB_HEADERS" "$PB_LIB"
printf 'BUILD_DIR=%s\nINSTALL_PREFIX=%s\n' "${BUILD_DIR:-auto (created only for install)}" "$INSTALL_PREFIX"
check_file "$SDK_ROOT/CMakeLists.txt"
if [[ "$PERCEPTION_ENABLE_CENTERPOINT_VOXEL" == ON ]]; then
    check_file "$SDK_ROOT/cmake/CenterPoint.cmake"
fi
check_tool /usr/bin/cmake
check_tool /usr/bin/g++
check_tool "$CUDA_ROOT/bin/nvcc"
check_file "$CUDA_ROOT/include/cuda_runtime.h"
check_file "$TRT_INCLUDE/NvInfer.h"
check_file "$TRT_INCLUDE/NvInferVersion.h"
check_file "$TRT_LIB/libnvinfer.so"
check_file "$TRT_LIB/libnvinfer_plugin.so"
if [[ -r "$TRT_INCLUDE/NvInferVersion.h" ]]; then
    awk '/^#define NV_TENSORRT_(MAJOR|MINOR|PATCH|BUILD)[[:space:]]/ {print "       " $0}' "$TRT_INCLUDE/NvInferVersion.h"
fi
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
# Ubuntu package defaults. Other installations are resolved by CMake itself.
if [[ -r /usr/include/yaml-cpp/yaml.h && -r /usr/lib/$host_arch-linux-gnu/libyaml-cpp.so ]]; then
    printf '[OK]   System yaml-cpp development files\n'
else
    printf '[WARN] System yaml-cpp development files not found; ensure yaml-cpp CONFIG is available (Ubuntu: libyaml-cpp-dev).\n'
fi
# Validate both backend switches before starting a build.
if [[ "$PERCEPTION_ENABLE_CENTERPOINT_VOXEL" != ON && "$PERCEPTION_ENABLE_CENTERPOINT_VOXEL" != OFF ]]; then
    printf '[FAIL] PERCEPTION_ENABLE_CENTERPOINT_VOXEL must be ON or OFF\n' >&2
    errors=$((errors + 1))
fi
if [[ "$PERCEPTION_ENABLE_CENTERPOINT_VOXEL" == OFF && "$PERCEPTION_ENABLE_BEVFUSION_DET" == OFF ]]; then
    printf '[FAIL] At least one real backend must be enabled\n' >&2
    errors=$((errors + 1))
fi
if [[ "$PERCEPTION_ENABLE_BEVFUSION_DET" != ON && "$PERCEPTION_ENABLE_BEVFUSION_DET" != OFF ]]; then
    printf '[FAIL] PERCEPTION_ENABLE_BEVFUSION_DET must be ON or OFF\n' >&2
    errors=$((errors + 1))
elif [[ "$PERCEPTION_ENABLE_BEVFUSION_DET" == ON ]]; then
    check_file "$SDK_ROOT/cmake/BEVFusionDet.cmake"
    # Check the API generation, not the GPU model or exact CUDA/TRT build.
    # Actual Engine compatibility is checked by the runtime.
    if [[ -r "$TRT_INCLUDE/NvInferVersion.h" ]]; then
        if ! awk '$1=="#define" && $2=="NV_TENSORRT_MAJOR" {major=$3}
                  $1=="#define" && $2=="NV_TENSORRT_MINOR" {minor=$3}
                  END {exit !(major=="10" && minor ~ /^[0-9]+$/ && minor+0>=3)}' "$TRT_INCLUDE/NvInferVersion.h"; then
            printf '[FAIL] BEVFusionDet requires TensorRT 10.3 or later within major 10.\n' >&2
            errors=$((errors + 1))
        fi
    fi
    # As with yaml-cpp, CMake resolves non-system dependency installations.
    if [[ -r /usr/include/eigen3/Eigen/Core ]]; then
        printf '[OK]   System Eigen3 development headers\n'
    else
        printf '[WARN] Eigen3 not found at the system path; install libeigen3-dev or provide Eigen3 CONFIG to CMake.\n'
    fi
    if [[ -r /usr/include/jpeglib.h && -r /usr/lib/$host_arch-linux-gnu/libjpeg.so ]]; then
        printf '[OK]   System JPEG development files (BEVFusionDet demo)\n'
    else
        printf '[WARN] System JPEG development files not found; BEVFusionDet demo requires libjpeg-dev.\n'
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

BUILD_DIR="${BUILD_DIR:-$(mktemp -d "$SDK_ROOT/build-orin.XXXXXX")}"
BUILD_DIR="$(realpath -m "$BUILD_DIR")"

# Explicitly prefer the matching system Protobuf headers over /usr/local.
PB_INCLUDE="$BUILD_DIR/protobuf-include"
mkdir -p "$PB_INCLUDE/google"
ln -sfn "$PB_HEADERS/google/protobuf" "$PB_INCLUDE/google/protobuf"

# ---- Configure, build, install ----
cmake -S "$SDK_ROOT" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
    -DCMAKE_CXX_FLAGS="-isystem \"$PB_INCLUDE\"" \
    -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" \
    -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
    -DCUDAToolkit_ROOT="$CUDA_ROOT" \
    -DCMAKE_CUDA_ARCHITECTURES="$GPU_ARCH" \
    -DPERCEPTION_BUILD_MOCK=OFF \
    -DPERCEPTION_ENABLE_CENTERPOINT_VOXEL="$PERCEPTION_ENABLE_CENTERPOINT_VOXEL" \
    -DPERCEPTION_ENABLE_BEVFUSION_DET="$PERCEPTION_ENABLE_BEVFUSION_DET" \
    -DPERCEPTION_BUILD_EXAMPLES=ON \
    -DPERCEPTION_STRICT_WARNINGS=ON \
    -DPERCEPTION_ENABLE_CONFIG_TESTS=ON \
    -DBUILD_TESTING=ON \
    -DCMAKE_INSTALL_LIBDIR="$INSTALL_LIBDIR" \
    -DCMAKE_INSTALL_BINDIR=bin \
    -DCMAKE_INSTALL_INCLUDEDIR=include \
    -DCMAKE_INSTALL_DATADIR=share \
    -DCMAKE_INSTALL_PREFIX="$INSTALL_PREFIX" \
    -DPERCEPTION_ENABLE_DEB="$package_mode" \
    -DPERCEPTION_DEB_REVISION="$DEB_REVISION" \
    -DPERCEPTION_DEB_MAINTAINER="$DEB_MAINTAINER" \
    -DTENSORRT_INCLUDE_DIR="$TRT_INCLUDE" \
    -DTENSORRT_LIBRARY="$TRT_LIB/libnvinfer.so" \
    -DTENSORRT_PLUGIN_LIBRARY="$TRT_LIB/libnvinfer_plugin.so" \
    -DSPCONV_ROOT="$SPCONV_ROOT" \
    -DSPCONV_LIBRARY="$SPCONV_LIBRARY" \
    -DProtobuf_PROTOC_EXECUTABLE="$PROTOC" \
    -DProtobuf_INCLUDE_DIR="$PB_INCLUDE" \
    -DProtobuf_LIBRARY="$PB_LIB" \
    -DProtobuf_LIBRARY_RELEASE="$PB_LIB"
cmake --build "$BUILD_DIR" -j "$JOBS"
if [[ "$package_mode" == ON ]]; then
    # Package in a staging directory; never install into /usr on the builder.
    mkdir -p "$DIST_DIR"
    cpack --config "$BUILD_DIR/CPackConfig.cmake" -G DEB -B "$DIST_DIR"
    printf '\nDEB output directory: %s\nBuild directory: %s\n' "$DIST_DIR" "$BUILD_DIR"
    printf 'Build version: %q --version\n' "$BUILD_DIR/perception-sdk-version"
    printf 'Manual tests: ctest --test-dir %q --output-on-failure\n' "$BUILD_DIR"
    exit 0
fi
cmake --install "$BUILD_DIR"

# ---- Optional runtime environment for a new terminal ----
# Source this file to select this installation and its matching dependencies.
{
    printf 'export LD_LIBRARY_PATH=%q\n' "$INSTALL_PREFIX/lib:$RUNTIME_LIBS"
    printf 'export CMAKE_PREFIX_PATH=%q\n' "$INSTALL_PREFIX"
    printf 'export PATH=%q:"$PATH"\n' "$INSTALL_PREFIX/bin:$CUDA_ROOT/bin:/usr/src/tensorrt/bin"
} > "$INSTALL_PREFIX/env.sh"

printf '\nBuild directory: %s\nInstall prefix: %s\n' "$BUILD_DIR" "$INSTALL_PREFIX"
printf 'Runtime: source %q\n' "$INSTALL_PREFIX/env.sh"
printf 'Version: %q --version\n' "$INSTALL_PREFIX/bin/perception-sdk-version"
printf 'Manual tests: ctest --test-dir %q --output-on-failure\n' "$BUILD_DIR"
printf 'Manual link check: ldd -r %q\n' "$INSTALL_PREFIX/lib/libperception.so"

if [[ "$PERCEPTION_ENABLE_CENTERPOINT_VOXEL" == ON ]]; then
    printf 'CenterPoint benchmark: python3 %q DEPLOYMENT.yaml POINTS.pcd --demo %q --profile\n' \
        "$SDK_ROOT/tools/benchmark_centerpoint_voxel.py" "$BUILD_DIR/centerpoint_voxel_demo"
fi
if [[ "$PERCEPTION_ENABLE_BEVFUSION_DET" == ON ]]; then
    printf 'BEVFusionDet benchmark: python3 %q --prepared-dir PREPARED_DIR --demo %q --profile\n' \
        "$SDK_ROOT/tools/benchmark_bevfusion_det.py" "$BUILD_DIR/bevfusion_det_demo"
fi
