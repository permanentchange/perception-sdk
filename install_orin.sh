#!/usr/bin/env bash
# Ubuntu 22.04 / Jetson Orin / JetPack 6: CUDA 12.6 + TensorRT 10.3.
set -euo pipefail
platform_arch=aarch64
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
source "$script_dir/tools/install_common.sh"
