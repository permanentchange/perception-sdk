# BEVFusionDet stage 3: GPU voxelization and VFE

Continue on `feat/bevfusion-det`. Public API/ABI, current ONNX/Engines,
FP32/FP16 graph IO, five point fields, score threshold 0.3 and CenterPoint are
unchanged. This does not adopt the CenterPoint atomic first-writer sampler.

## Implementation

- Upload packed Float32 XYZIH once. Packed HostPinned input is copied directly;
  ordinary Host input uses reusable pinned staging. Padded/unaligned/reordered
  fields are byte-packed on the host without changing scalar values. Device
  points remain an internal interface, not a new public input mode.
- GPU validation checks all five attributes (including points outside the ROI),
  then applies the existing strict ROI and FP32 voxel-index arithmetic. All
  range-filtered points are compacted in input order for depth projection.
- CUDA-toolkit CUB stable radix sort groups voxel keys. First-group markers are
  scattered back to original point positions and scanned there: this preserves
  voxel first-occurrence order, the 160000-voxel truncation and first ten points
  in each retained voxel. It does not use atomic arrival order for sampling.
- VFE uses the same four FP32 accumulators and ordered additions/division, then
  converts to FP16 only at the sparse input. Float32 means remain available for
  diagnostics. The existing CPU implementation remains the test reference.
- Capacity protection uses the <=25000-voxel bound or a first-layer GPU bitmap.
  Later grids remain statically below 200000. No model identity checks are added.
- One small metadata D2H plus stream wait returns counts and input/capacity errors
  before libspconv consumes dynamic shapes. This synchronization is necessary;
  it is not hidden from Infer timing. Buffers and CUB scratch grow with observed
  workloads and are reused, not allocated for ten million points unconditionally.
- Stage 3 alone keeps CPU depth projection and therefore downloads the compacted
  range points. The following stage-4 commit removes this transitional copy.

## Profiling

`cpu.voxelization_vfe_submit_wait` includes layout packing, submissions and the
metadata wait. GPU stages are `points_h2d`, `points_filter`, `points_compact`,
`voxel_group`, `voxel_vfe`, `sparse_capacity_check`, `voxel_metadata_d2h`.
Old CPU VFE/capacity intervals and `gpu.voxels_h2d` disappear. Stage 3 additionally
has `range_points_d2h_wait` / `range_points_d2h` until stage 4 is applied.
Do not sum CPU and GPU durations; compare complete `infer_wall`.

## Regression and status

CTest `bevfusion_det_voxelization` requires a CUDA GPU but no model assets. It
compares against CPU voxelization/capacity checking: points, coordinates, first
samples, counts, Float32 means and FP16 features, including packed/padded/pinned
inputs, changing sizes, invalid attributes outside ROI, 160000 truncation,
exactly 200000 sparse outputs, overflow/recovery, and profiling.
A missing GPU returns skip code 77, which is not GPU validation success.
The implementation must be built and run on the target CUDA/TensorRT environment;
no target-device accuracy or speedup is claimed by this source change.
