// Candidate sorting/decoding adapted from lidar-inference-tool 9e7d2f7 (MIT).
// Copyright (c) 2026 lidar-inference-tool contributors.
#include "gpu.hpp"
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>

namespace perception::centerpoint {
namespace {
__global__ void decode(DecodeParameters p,HeadPointers h,const int* labels,int classes,TopKPolicy policy,
                        std::uint64_t base,Candidate* workspace) {
    const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const std::size_t hw=std::size_t(p.width)*p.height;
    if(i>=hw*classes) return;
    auto a=DecodeOne(p,h,labels[i/hw],static_cast<int>(i/hw),i%hw,base+i);
    if(!a.valid && policy==TopKPolicy::FilterThenTopK) a.score=-1;
    workspace[i]=a;
}
struct Compare {
    __host__ __device__ bool operator()(const Candidate& a,const Candidate& b) const {
        return a.score>b.score || (a.score==b.score && a.ordinal<b.ordinal);
    }
};
}
void DecodeDevice(const DecodeParameters& p,const HeadPointers& h,const int* labels,int classes,TopKPolicy policy,
                  std::uint64_t base,Candidate* workspace,cudaStream_t stream) {
    const std::size_t count=std::size_t(p.width)*p.height*classes;
    decode<<<static_cast<unsigned int>((count+255)/256),256,0,stream>>>(p,h,labels,classes,policy,base,workspace);
    CP_CUDA(cudaGetLastError());
    thrust::device_ptr<Candidate> begin(workspace);
    thrust::sort(thrust::cuda::par.on(stream),begin,begin+count,Compare{});
    CP_CUDA(cudaGetLastError());
}
} // namespace perception::centerpoint
