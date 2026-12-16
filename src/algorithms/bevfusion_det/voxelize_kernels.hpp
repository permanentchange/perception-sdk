#pragma once
#include <cuda_runtime_api.h>
#include "sparse_contract.hpp"
#include <cstddef>
#include <cstdint>

namespace perception::bevfusion_det::pointops {
struct Parameters {float range[6],voxel[3];int grid[3],max_voxels,max_points;};
struct Metadata { int points,voxels; unsigned errors,capacity_count; int capacity_failure; };
struct CapacityParameters {
    int shape[3],steps[3],offsets[3],bound,safe_inputs,check_id;
};
void CheckCapacity(const int*,int,CapacityParameters,const SparseAxisSpan*,unsigned*,Metadata*,cudaStream_t);
// CUB wrappers use the CUDA-toolkit-supplied headers, no runtime dependency.
cudaError_t Sort(void*,std::size_t&,const std::uint32_t*,std::uint32_t*,
                 const int*,int*,int,cudaStream_t);
void Classify(const float*,int,Parameters,int*,std::uint32_t*,int*,Metadata*,cudaStream_t);
void Compact(const float*,int,const int*,const int*,float*,Metadata*,cudaStream_t);
void MarkFirst(int,const std::uint32_t*,const int*,int*,int*,cudaStream_t);
void MakeVoxels(const float*,int,Parameters,const std::uint32_t*,const int*,const int*,const int*,
                const int*,float*,void*,int*,int*,Metadata*,cudaStream_t);
} // namespace perception::bevfusion_det::pointops
