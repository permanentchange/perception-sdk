# BEVFusionDet stage 1: static plans and reusable scratch

Development continues on `feat/bevfusion-det`. This change does not alter model
assets, TensorRT bindings, public API/ABI, score threshold (0.3), CUDA kernels,
point selection or image sampling rules. Existing FP32 and FP16 engines and
prepared Xtreme1 inputs can be reused. No model re-export or rebuild is needed.

## Changes

- `StaticCameraPlan` is built once during detector creation from the configured
  calibration, image sizes and disabled camera slots. It owns the augmentation
  matrices, original Bicubic coefficients, geometry and stable pooling topology.
  Pooling indices and the camera mask are uploaded once. Per-frame image size,
  stride, timestamps and input validity are still checked. Disabled slots remain
  zero. Unsupported configured image sizes now fail at creation, not first Infer.
- Capacity checking retains the existing fixed sparse network's 200000-coordinate
  limit. A first regular convolution can produce at most eight outputs per input,
  so <=25000 voxels take an allocation-free fast path. Otherwise a reusable
  806400-bit bitmap counts only the first layer's unique coordinates. The later
  output grids have at most 105600, 12000 and 4800 cells and cannot exceed the limit.
  These bounds apply only to this backend's existing fixed sparse topology.
- Per-instance scratch retains image buffers, normalized images, voxel arrays,
  VFE accumulators, half features, depth candidates, local scores, query IDs and
  prediction buffers. A bounded reusable flat lookup replaces per-frame map node
  allocations without changing voxel first-occurrence order, first-ten-point
  selection, four-accumulator arithmetic, or capacity truncation. All range-filtered
  points are retained for depth projection, including points not selected for VFE.
- Point-dependent values are rebuilt each frame; no inference output is cached.
  Major scratch buffers grow with observed workloads, not the 10-million-point
  upper bound. Public result ownership is unchanged. Small temporary allocations
  (for example stable-sort scratch) are not claimed to be eliminated.
- Async input/output scratch is instance-owned and survives error-path draining.
  Normal Infer retains the original stream and synchronization points. No new
  model checksum, release manifest or numerical acceptance requirement is added.

Geometry is intentionally retained on the host for optional tensor diagnostics.
Diagnostic geometry.npy, coors.npy and other outputs retain their meaning. Tensor
Dump is still opt-in and must remain disabled for normal performance measurements.

## Profiling differences

Static-plan CPU work and uploads are now included in initialization_wall rather
than every Infer. cpu.geometry and cpu.pooling_plan no longer appear in steady
inference. gpu.images_mask_h2d is renamed gpu.images_h2d; gpu.bev_pooling_h2d is
renamed gpu.bev_pooling, because the static data is no longer uploaded each frame.
All CPU/GPU overlap caveats still apply: removed stage times must not be added up
as an assumed wall-clock speedup. Compare complete infer_wall measurements.

## Tests

The new CTest `bevfusion_det_stage1` runs CPU reference comparisons for:

- Cached Bicubic on both supported aspect ratios, padding/stride, changing frames,
  invalid images and stable scratch addresses.
- Voxel ordering, first-ten selection, padded fields, range boundaries, 160000
  voxel truncation, changing point counts and recovery after invalid attributes.
- Capacity fast/exact paths, exactly 200000 outputs, overflow, randomized inputs
  against the original four-layer algorithm, and bitmap reuse after rejection.
- Native and ego camera calibration, disabled slots, separate instances, empty
  pooling topology, and reused query ordering.

Full SDK compilation, GPU correctness and target-device performance must be
verified on the actual CUDA/TensorRT environment. CPU tests alone are not evidence
of ARM GPU correctness or a claimed speedup.

## Orin verification with existing assets

Run from the repository root after pulling the branch:

```bash
BUILD_DIR="$PWD/build/orin-bevfusion-release"
cmake --build "$BUILD_DIR" -j4
source "$PWD/build/orin-bevfusion-install/env.sh"
unset LD_PRELOAD
export LD_LIBRARY_PATH="$BUILD_DIR:$LD_LIBRARY_PATH"
ctest --test-dir "$BUILD_DIR" --output-on-failure

OUT="$PWD/test_outputs/bevfusion_det/orin"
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
      --output-dir "$OUT/stage1/$PRECISION/$PROFILE" \
      --mode sequence --warmup 10 --iterations 100 \
      --score-threshold 0.3 --keep-library-env "${ARGS[@]}" || break 2
  done
done
```

The visualization tool creates a fresh run directory by default; benchmark creates
unique child directories under each output parent. Existing baseline results are
not overwritten. Compare boxes/classes/scores as well as counts. Existing depth
pixel collisions can remain nondeterministic; matching counts alone do not prove
numerical parity. No new engine build, data preparation or baseline-gathering step
is required before running these checks.
