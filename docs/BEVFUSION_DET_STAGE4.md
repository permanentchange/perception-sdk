# BEVFusionDet stage 4: GPU sparse depth projection

This commit follows stage 3 and is independently reviewable. It reuses the GPU
Float32 ROI point view without a point-cloud D2H round trip. Model assets, Engine
IO, public API/ABI, threshold 0.3 and CenterPointVoxel remain unchanged.

## Implementation

- Camera projection/augmentation matrices are uploaded once from StaticCameraPlan.
- The GPU projects the complete ordered ROI point set for each enabled camera,
  retains FP32 arithmetic and [1e-5,1e5] depth clamp, checks continuous image bounds
  before integer conversion, then stably compacts visible candidates with CUB.
- Device-resident candidate counts drive the existing four-writes-per-thread
  scatter organization. Normal inference does not copy counts/candidates to the
  CPU or synchronize between camera projections. Disabled slots are cleared.
- Pixel collisions remain overwrite races, NOT nearest-depth/atomicMin or a new
  first/last-point rule. Candidate order is retained but the nondeterministic
  winner is not guaranteed identical to any previous run. Tests compare candidate
  streams exactly and check collision outputs belong to the candidate set.
- Reusable scratch grows with actual point counts. Error paths drain before
  storage is released. Same-instance use remains serial, on the existing stream.
  This is not the later multi-stream scheduling stage.
- Optional diagnostics still produce points, voxel_features, coors, num_points,
  depth_pixels, depth_candidates and sparse_depth. Diagnostic readbacks are not
  used by the normal inference path; benchmark keeps tensor dumps disabled.

## Profiling

`cpu.sparse_depth_submit` replaces the CPU projection/readback/scatter path.
GPU intervals `sparse_depth_clear`, `sparse_depth_projection`,
`sparse_depth_compact`, `sparse_depth_scatter` include all five cameras (same-name
intervals are accumulated). `range_points_d2h` and `sparse_depth_scatter_h2d`
disappear. Stage-3 voxel metadata synchronization remains necessary for libspconv
shapes/capacity/input errors. No whole-array point/depth transfers are hidden
outside Infer timing. Do not add overlapping CPU/GPU times as an end-to-end sum.

## Verification after BOTH commits

No Engine rebuild, model re-export or data preparation is needed. New GPU CTests
`bevfusion_det_voxelization` and `bevfusion_det_sparse_depth` must actually pass;
a skip on a machine without CUDA is not a pass. The latter covers FP32 projection,
ordered candidates, viewport/clamp cases, collisions, disabled cameras, empty
input, buffer guards, repeat calls and the GPU voxel-to-depth connection.

```bash
cd /home/nvidia/perception-sdk
git switch feat/bevfusion-det && git pull --ff-only
export BUILD_DIR="$PWD/build/orin-bevfusion-release"
source "$PWD/build/orin-bevfusion-install/env.sh"
unset LD_PRELOAD
export LD_LIBRARY_PATH="$BUILD_DIR:$LD_LIBRARY_PATH"
cmake --build "$BUILD_DIR" -j4 &&
ctest --test-dir "$BUILD_DIR" --output-on-failure
```

After tests pass, run this Bash loop once for FP32 and FP16. Old outputs are kept.

```bash
export OUT="$PWD/test_outputs/bevfusion_det/orin"
for PRECISION in fp32 fp16; do
  /usr/bin/python3 -B tools/run_bevfusion_det_xtreme1.py \
    --prepared-dir "$OUT/prepared" \
    --model-config "$OUT/$PRECISION/model.yaml" \
    --demo "$BUILD_DIR/bevfusion_det_demo" \
    --score-threshold 0.3 --keep-library-env || break
  for PROFILE in off on; do
    ARGS=()
    [[ "$PROFILE" == on ]] && ARGS+=(--profile)
    /usr/bin/python3 -B tools/benchmark_bevfusion_det.py \
      --prepared-dir "$OUT/prepared" \
      --model-config "$OUT/$PRECISION/model.yaml" \
      --demo "$BUILD_DIR/bevfusion_det_demo" \
      --output-dir "$OUT/stage34/$PRECISION/$PROFILE" \
      --mode sequence --warmup 10 --iterations 100 \
      --score-threshold 0.3 --keep-library-env "${ARGS[@]}" || break 2
  done
done
```

Review BEV images and numeric boxes/classes/scores, not counts alone. Target GPU
compilation, CTest, real-model correctness and speed measurements are pending;
source-level checks/CPU simulations are not CUDA verification or a performance
claim. CUB comes with the selected CUDA toolkit; no extra third-party package,
model hash gate or publication workflow is introduced.
