# BEVFusionDet stage 5A: camera-first dual-branch scheduling

Continue on `feat/bevfusion-det` after stage 4 (`71eabb1`). This change only
implements 5A. Model assets, Engine IO, precision, public API/ABI, score threshold
0.3, preprocessing math, voxel selection and depth collision semantics are
unchanged. CenterPointVoxel is unchanged. Existing FP32/FP16 Engines and prepared
Xtreme1 data are reused. No new checksum, release gate or baseline setup is needed.

## Schedule

Each detector owns two nonblocking CUDA streams and one persistent, non-timing
camera-ready event. One CPU thread submits both branches; no thread pool or
cross-frame pipelining is introduced. Same-instance Infer calls remain serial.

1. Main stream: upload/filter points, Voxel/VFE, capacity checks and the existing
   metadata readback/fence. This fence is retained for libspconv input sizes and
   input errors, and makes the point/voxel views ready for both streams.
2. Reserve point-count-dependent sparse-depth scratch before either network
   branch starts. Image scratch was already allocated during initialization.
3. Camera stream: image preprocessing, sparse-depth projection, Camera Encoder,
   BEV Pooling. Record camera-ready after all camera-branch work is submitted.
4. Main stream: SparseEncoder and the existing HalfToFloat into lidar_bev.
   The entire camera branch is already queued when entering libspconv forward,
   whose host call may block. Merely adding a stream without changing submission
   order would not achieve this.
5. Main stream: cudaStreamWaitEvent(camera-ready), then BEV Features, the existing
   CPU Query selection, Query Decoder, result readbacks and CPU Box Decode.

The join is a GPU queue dependency, not a new CPU wait. Existing successful-call
completion on Main now transitively covers both streams. No camera-stream work
is queued after the camera-ready event for that frame. Static uploads still use
Main during initialization and finish before the detector becomes callable.

## Ownership and errors

`BranchSchedule` privately owns both streams and its dependency event, separately
from the optional profiling event pool. A missing/current-frame-unrecorded event
cannot be used for fusion. Events are reused only across serial, completed calls.

Cleanup attempts to drain both streams independently, including exceptions before
recording or joining the camera-ready event. A drain failure invalidates the
instance; device-lost errors retain the existing device-lost policy. Modules and
async source/destination buffers remain alive until draining. Destruction handles
partial stream/event construction and restores the caller's CUDA device on a
best-effort basis after errors. No device-wide synchronization is introduced.

Optional tensor diagnostics read camera outputs on Main AFTER the join, so they
cannot inspect unfinished camera data or force a host wait before LiDAR has been
submitted. File names and tensor meanings are unchanged. Tensor dumps still alter
performance and should remain disabled for benchmarks.

`CudaSparseDepth::Prepare` caches the scan scratch requirement for the current
point count; the normal runtime prepares it before camera submission. Forward
retains preparation for standalone callers/tests. It does not enqueue projection
work or change arithmetic, and requires prior use of its workspace to be complete.

## Profiling and scope

Existing camera stages are timed on Camera; LiDAR/fusion/query stages on Main.
Each timing pair stays on one stream and is collected only after final completion.
New intervals:

- cpu.branch_prepare: scratch preparation and per-call diagnostic setup.
- cpu.camera_branch_join_submit: submitting the dependency, not waiting on CPU.
- gpu.camera_branch_join: residual camera wait seen on Main, not the full duration
  of the camera branch. It can be close to zero if Camera has already finished.

Correctness events exist even when profiling is OFF. Do not sum overlapping GPU
stage intervals into an end-to-end latency. Two streams do not guarantee useful
hardware concurrency: library synchronization, compute/memory contention and
Engine tactics may limit or negate gains. Compare complete infer_wall for both
FP32 and FP16; no target-device speedup is claimed before local verification.

5B/5C are NOT included: Engine::Connect still copies D2D, prediction outputs still
use the existing Download path, Query selection remains on CPU, and model/Kernel
arithmetic is unchanged. There is no automatic serial fallback or hidden tuning.

## Tests

New CTest `bevfusion_det_branch_schedule` needs CUDA but no model assets. It covers
fusion dependencies with either branch delayed, repeated event reuse, profiling
ON/OFF, zero camera contribution, output guards, failures before record/after
record/after join, unjoined destruction and independent instances. It checks
correctness, not an assumed amount of overlap. No CUDA device returns skip 77;
this is not evidence of a passing GPU test.

The original implementation did not have local target-device verification at commit time. Subsequent Orin user logs show two-frame FP32/FP16 inference succeeded, visualizations were manually checked, and 100-call steady-state means were 128.04 ms FP32 and 53.73 ms FP16 (Profiling OFF). The 5A speedup relative to stage 3/4 was negligible. The new GPU CTest output was not supplied in that report, so do not infer that it passed; strict numerical/long-run acceptance remains open.

## Orin verification

Run from the existing repository. No Engine rebuild or data conversion is needed.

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

After CTest succeeds (the new GPU test must not be skipped):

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
      --output-dir "$OUT/stage5a/$PRECISION/$PROFILE" \
      --mode sequence --warmup 10 --iterations 100 \
      --score-threshold 0.3 --keep-library-env "${ARGS[@]}" || break 2
  done
done
```

The visualization tool creates fresh run directories, and benchmark creates unique
children beneath stage5a. Existing stage34 reports remain untouched. Check boxes,
classes and scores, not just counts. Existing duplicate-depth pixel overwrites can
remain nondeterministic; scheduling changes do not promise identical winners.
