# BEVFusionDet stage 2: CUDA image preprocessing

Continue on `feat/bevfusion-det`, following stage 1. Existing FP32/FP16 Engines,
ONNX assets, prepared Xtreme1 inputs, API/ABI and threshold 0.3 are unchanged.
CenterPointVoxel is unchanged. There is no new model checksum or release gate.

## Implementation

- Reuse the CPU-generated crop/augmentation and 22-bit signed Bicubic coefficients
  from the static camera plan; flatten and upload the coefficients once.
- Upload only the RGB8 crop, not full padded images or normalized Float32 images.
  Pageable Host input is packed into one reusable pinned crop buffer per camera;
  HostPinned input uses a pitched asynchronous crop copy directly. Original row
  stride and the crop offsets are respected. HostPinned metadata is the caller's
  existing responsibility; no per-frame host registration is introduced.
- Run the horizontal filter to UInt8 on CUDA, preserving the intermediate rounding
  and clipping. The vertical filter rounds/clips to UInt8 again, then normalizes
  and writes planar Float32 directly into the Camera Engine's `images` buffer.
  This is not a Bilinear replacement, a texture approximation or an FP16 input.
  Normalize uses separate round-to-nearest Float32 subtract/divide operations.
- Clear disabled slots to zero on every call. Validate enabled image metadata
  before any GPU work; retain the original timestamp/camera checks in the runtime.
- Reuse per-instance crop, pinned staging and horizontal buffers sized from the
  configured images. These increase working memory by the stored crop buffers;
  no raw-image-size allocation occurs on the normal per-frame path.
- Keep the original CPU Preprocess as a regression reference. Normal inference
  has no silent CPU fallback and no per-stage synchronization. The original
  single inference stream is retained; GPU preprocessing is queued after input
  voxel/capacity checks and before SparseEncoder work. No multi-stream change is
  included in this stage. Error paths drain before async storage is released.
- `images.npy`, when diagnostics are explicitly enabled, now downloads the actual
  GPU network input. This extra transfer/synchronization is diagnostics-only;
  ordinary Infer does not materialize normalized images on the CPU.

## Profiling

`cpu.input_validation_image_preprocess` is replaced by:

- `cpu.input_validation`: input metadata/timestamps, no pixel filtering.
- `cpu.image_preprocess_submit`: Host crop packing and CUDA submission (not pure
  CPU computation; CUDA APIs can also wait).
- `gpu.images_h2d`: raw RGB8 crop transfers, summed across enabled cameras.
- `gpu.image_resize_horizontal`: horizontal Bicubic kernels.
- `gpu.image_resize_normalize`: vertical Bicubic + normalization + CHW output.
- `gpu.image_disabled_zero`: present only for disabled camera slots.

Coefficients and allocations are in initialization. Image copies remain inside
Infer timing; benchmark does not pre-upload them. Compare complete `infer_wall`,
not just the disappearing CPU stage or sums of overlapping CPU/GPU intervals.
No performance improvement is claimed until target-device measurements succeed.

## Regression test

New CTest `bevfusion_det_image_preprocess` uses synthetic RGB images and no model
assets. It compares GPU output bit-for-bit with the retained CPU reference and
also compares the horizontal UInt8 intermediate. Cases cover both supported aspect
ratios, crop/downsample/upsample, high-contrast edges, padded and unaligned rows,
changing frames, Host/HostPinned paths, disabled/all-disabled slots, output guards,
invalid input followed by recovery, and Profiling on/off with reused Events.
No CUDA device yields a CTest skip (77), not GPU verification success.

This change requires real CUDA compilation and Orin/RTX execution. Source-level
review or CPU indexing checks do not establish GPU correctness or speedup.

## Orin verification (reuse existing assets)

From the repository root after pulling `feat/bevfusion-det`:

```bash
export BUILD_DIR="$PWD/build/orin-bevfusion-release"
cmake --build "$BUILD_DIR" -j4
source "$PWD/build/orin-bevfusion-install/env.sh"
unset LD_PRELOAD
export LD_LIBRARY_PATH="$BUILD_DIR:$LD_LIBRARY_PATH"
ctest --test-dir "$BUILD_DIR" --output-on-failure
```

Expect the new GPU test to run, not skip. Then repeat inference and measurement:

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
      --output-dir "$OUT/stage2/$PRECISION/$PROFILE" \
      --mode sequence --warmup 10 --iterations 100 \
      --score-threshold 0.3 --keep-library-env "${ARGS[@]}" || break 2
  done
done
```

Fresh result directories retain stage-1 reports. Compare detections as well as
counts and latency. Existing depth-pixel collision nondeterminism is unchanged.
No Engine rebuild or new data preparation is needed. Reinstall the SDK only after
verification if applications should use the updated installed library.
