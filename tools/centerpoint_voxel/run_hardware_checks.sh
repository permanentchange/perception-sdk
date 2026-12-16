#!/usr/bin/env bash
set -eu
if [ "$#" -ne 5 ]; then
    echo 'Usage: bash tools/centerpoint_voxel/run_hardware_checks.sh BUILD_DIR DEPLOYMENT_YAML POINTS_BIN FIELDS_CSV REPORT_DIR' >&2
    exit 2
fi
build=$1; deployment=$2; points=$3; fields=$4; report=$5
mkdir -p "$report"
{
    uname -a
    command -v nvcc >/dev/null 2>&1 && nvcc --version
    command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi
    command -v nvpmodel >/dev/null 2>&1 && nvpmodel -q
    sha256sum "$deployment" "$points"
    echo 'Record model assets, manifest hashes, JetPack, power mode and thermal conditions separately.'
} > "$report/environment.txt" 2>&1 || true
# A skip (77), failure, or absent executable is NOT a successful hardware acceptance.
"$build/centerpoint_gpu_test" > "$report/gpu-test.txt" 2>&1
"$build/centerpoint_voxel_demo" "$deployment" "$points" "$fields" --verify-inputs \
    > "$report/host.json" 2> "$report/host-metrics.txt"
"$build/centerpoint_voxel_demo" "$deployment" "$points" "$fields" --device-input \
    > "$report/device.json" 2> "$report/device-metrics.txt"
echo 'Technical smoke checks passed. Model-reference accuracy, repeated/long-run stability and the other platform still require separate acceptance.' | tee "$report/result.txt"
