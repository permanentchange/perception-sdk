#!/usr/bin/env bash
# Ubuntu 22.04 / x86_64 / RTX 4090: CUDA 12.8 + TensorRT 10.3.
set -euo pipefail
platform_arch=x86_64
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
source "$script_dir/tools/install_common.sh"
