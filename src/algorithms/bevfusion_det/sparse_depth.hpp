#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <memory>
#include <vector>

namespace perception::profiling { class GpuProfiler; }
namespace perception::bevfusion_det {
struct StaticCameraPlan;
class CudaSparseDepth {
public:
    CudaSparseDepth(const StaticCameraPlan&,cudaStream_t);
    ~CudaSparseDepth();
    CudaSparseDepth(const CudaSparseDepth&)=delete;
    CudaSparseDepth& operator=(const CudaSparseDepth&)=delete;
    // Reserve scratch before starting either network branch. This submits no
    // kernels; prior use must be complete. Forward also calls it for standalone use.
    void Prepare(int count,cudaStream_t);
    // Input is the compacted Float32 XYZIH device view returned by CudaVoxelizer.
    // Same-stream serial use. Caller drains work before freeing input/output.
    void Forward(const float* points,int count,float* out,std::size_t size,
                 cudaStream_t,profiling::GpuProfiler* =nullptr);
    // Diagnostics/tests only: concatenate candidates in camera then point order.
    void DownloadCandidates(std::vector<int>&,std::vector<float>&,cudaStream_t) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace perception::bevfusion_det
