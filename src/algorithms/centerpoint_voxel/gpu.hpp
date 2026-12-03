#pragma once
namespace perception::profiling {class GpuProfiler;}
#include "core.hpp"
#include "decode_math.hpp"
#include "common/cuda.hpp"
#include <cuda_runtime_api.h>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace perception::centerpoint {
using ::perception::gpu::CudaFailure;
using ::perception::gpu::CudaCheck;
using ::perception::gpu::DeviceScope;
using ::perception::gpu::DeviceBytes;
using ::perception::gpu::PinnedBytes;
// Existing CenterPoint internals keep their historical CUDA check macro.
#define CP_CUDA(expr) PERCEPTION_CUDA(expr)
struct VoxelParameters {
    float minimum[3], maximum[3], voxel[3];
    int grid[3], features, max_voxels, max_points_per_voxel;
};
struct SparseInput {void* features{nullptr}; void* indices{nullptr}; int count{0};};
class Voxelizer {
public:
    explicit Voxelizer(const Model& model);
    Status Run(const float* points,int count,cudaStream_t stream,SparseInput& result,profiling::GpuProfiler* profile=nullptr);
private:
    VoxelParameters p_{}; int capacity_{0};
    DeviceBytes table_,count_,points_per_voxel_,voxels_,features_,indices_;
    PinnedBytes host_count_;
};
void PackDevice(const void* source,std::size_t stride,int count,const FieldBinding* bindings,
                int fields,float* target,const std::array<float,4>& transform,cudaStream_t stream);
void DecodeDevice(const DecodeParameters& params,const HeadPointers& head,const int* labels,
                  int classes,TopKPolicy policy,std::uint64_t ordinal,Candidate* workspace,cudaStream_t stream);

} // namespace perception::centerpoint
