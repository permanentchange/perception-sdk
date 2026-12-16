#pragma once
#include <perception/types/sensor.hpp>
#include <cuda_runtime_api.h>
#include <memory>
#include <vector>

namespace perception::profiling { class GpuProfiler; }
namespace perception::bevfusion_det {
struct Voxels;
struct ModelSpec;
struct SparseContract;
// Borrowed device storage, valid until the next Forward or destruction. Points
// are ALL strict-ROI points in input order, not just the samples selected by VFE.
struct DeviceVoxels {
    const float* points{nullptr};
    const float* means{nullptr};
    const void* features{nullptr}; // FP16, [voxel_count,5]
    const std::int32_t* coors{nullptr}; // BZYX
    const std::int32_t* counts{nullptr};
    int point_count{0},voxel_count{0};
};
class CudaVoxelizer {
public:
    explicit CudaVoxelizer(const ModelSpec&,const SparseContract* =nullptr,cudaStream_t =nullptr);
    // If a supplied graph needs intermediate coordinate propagation, the caller
    // must perform the full CPU check before submitting either network.
    bool NeedsCpuSparseCapacity() const noexcept;
    ~CudaVoxelizer();
    CudaVoxelizer(const CudaVoxelizer&)=delete;
    CudaVoxelizer& operator=(const CudaVoxelizer&)=delete;
    // Uses one metadata synchronization for dynamic sparse shapes and errors.
    // Drains on failure so invalid input can be corrected and retried safely.
    DeviceVoxels Forward(const PointCloudView&,cudaStream_t,profiling::GpuProfiler* =nullptr);
    // CPU reference/debug consumers only; stage 4 does not call these normally.
    void DownloadPoints(const DeviceVoxels&,std::vector<float>&,cudaStream_t,
                        profiling::GpuProfiler* =nullptr) const;
    void Download(const DeviceVoxels&,Voxels&,cudaStream_t) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace perception::bevfusion_det
