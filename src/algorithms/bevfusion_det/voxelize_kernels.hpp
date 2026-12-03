#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace perception::bevfusion_det::pointops {
inline constexpr int kMaxVoxels=160000;
inline constexpr int kSparseLimit=200000;
inline constexpr int kFirstLayerCells=21*160*240;
inline constexpr int kCapacityWords=(kFirstLayerCells+31)/32;
struct Metadata { int points,voxels,active; unsigned errors; };
// CUB wrappers use the CUDA-toolkit-supplied headers, no runtime dependency.
cudaError_t Scan(void*,std::size_t&,const int*,int*,int,cudaStream_t);
cudaError_t Sort(void*,std::size_t&,const std::uint32_t*,std::uint32_t*,
                 const int*,int*,int,cudaStream_t);
void Classify(const float*,int,int*,std::uint32_t*,int*,Metadata*,cudaStream_t);
void Compact(const float*,int,const int*,const int*,float*,Metadata*,cudaStream_t);
void MarkFirst(int,const std::uint32_t*,const int*,int*,int*,cudaStream_t);
void MakeVoxels(const float*,int,const std::uint32_t*,const int*,const int*,const int*,
                const int*,float*,void*,int*,int*,Metadata*,cudaStream_t);
void CheckCapacity(int,const int*,unsigned*,Metadata*,cudaStream_t);
} // namespace perception::bevfusion_det::pointops
