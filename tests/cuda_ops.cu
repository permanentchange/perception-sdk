// GPU-only contract for shared CUDA scan and stable compaction indices.
#include "ops/cuda/scan.hpp"
#include "ops/cuda/stable_compact.cuh"
#include "common/cuda.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <vector>

#define CHECK(x) do {if(!(x))throw std::runtime_error(#x);}while(false)
namespace {
using perception::gpu::DeviceBytes;
struct Stream {
    cudaStream_t value{nullptr};
    Stream() {PERCEPTION_CUDA(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking));}
    ~Stream() {if(value){(void)cudaStreamSynchronize(value);(void)cudaStreamDestroy(value);}}
};
__global__ void CompactIndices(const int* flags,const int* prefix,int n,int* indices,int* count) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const int slot=perception::gpu::ops::StableCompactSlot(i,n,flags,prefix,count);
    if(slot>=0)indices[slot]=i;
}
void Run(const std::vector<int>& flags,const std::vector<int>& expected_prefix,
         const std::vector<int>& expected_indices,cudaStream_t stream) {
    CHECK(!flags.empty() && flags.size()==expected_prefix.size());
    const int n=static_cast<int>(flags.size());
    DeviceBytes input,prefix,indices,count,scratch;
    input.Reserve(flags.size()*sizeof(int));prefix.Reserve(flags.size()*sizeof(int));
    indices.Reserve(flags.size()*sizeof(int));count.Reserve(sizeof(int));
    PERCEPTION_CUDA(cudaMemcpyAsync(input.data(),flags.data(),flags.size()*sizeof(int),cudaMemcpyHostToDevice,stream));
    PERCEPTION_CUDA(cudaMemsetAsync(indices.data(),0xff,flags.size()*sizeof(int),stream));
    PERCEPTION_CUDA(cudaMemsetAsync(count.data(),0xff,sizeof(int),stream));
    std::size_t bytes=0;
    PERCEPTION_CUDA(perception::gpu::ops::InclusiveSumI32(nullptr,bytes,input.as<int>(),
                                                          prefix.as<int>(),n,stream));
    scratch.Reserve(bytes);
    PERCEPTION_CUDA(perception::gpu::ops::InclusiveSumI32(scratch.data(),bytes,input.as<int>(),
                                                          prefix.as<int>(),n,stream));
    CompactIndices<<<(n+255)/256,256,0,stream>>>(input.as<int>(),prefix.as<int>(),n,
                                                  indices.as<int>(),count.as<int>());
    PERCEPTION_CUDA(cudaGetLastError());
    std::vector<int> actual_prefix(n),actual_indices(n);
    int actual_count=-1;
    PERCEPTION_CUDA(cudaMemcpyAsync(actual_prefix.data(),prefix.data(),n*sizeof(int),cudaMemcpyDeviceToHost,stream));
    PERCEPTION_CUDA(cudaMemcpyAsync(actual_indices.data(),indices.data(),n*sizeof(int),cudaMemcpyDeviceToHost,stream));
    PERCEPTION_CUDA(cudaMemcpyAsync(&actual_count,count.data(),sizeof(int),cudaMemcpyDeviceToHost,stream));
    PERCEPTION_CUDA(cudaStreamSynchronize(stream));
    CHECK(actual_prefix==expected_prefix);
    CHECK(actual_count==static_cast<int>(expected_indices.size()));
    CHECK(std::equal(expected_indices.begin(),expected_indices.end(),actual_indices.begin()));
    for(int i=actual_count;i<n;++i)CHECK(actual_indices[i]==-1);
}
void Test() {
    Stream stream;
    Run({1,0,1,1,0,1,0},{1,1,2,3,3,4,4},{0,2,3,5},stream.value);
    Run({0,0,0,0},{0,0,0,0},{},stream.value);
    Run({1,1,1,1},{1,2,3,4},{0,1,2,3},stream.value);
    Run({0},{0},{},stream.value);
    Run({1},{1},{0},stream.value);
    // A non-block-sized input checks tail bounds and stable source ordering.
    std::vector<int> flags(513),prefix(513),indices;
    for(int i=0,sum=0;i<513;++i) {
        flags[i]=(i%5==0 || i%7==0)?1:0;
        sum+=flags[i];prefix[i]=sum;
        if(flags[i])indices.push_back(i);
    }
    Run(flags,prefix,indices,stream.value);
}
} // namespace
int main() {
    int count=0;const auto status=cudaGetDeviceCount(&count);
    if(status==cudaErrorNoDevice || status==cudaErrorInsufficientDriver || (status==cudaSuccess&&!count)) {
        std::cout<<"SKIP: CUDA device unavailable\n";return 77;
    }
    try {
        PERCEPTION_CUDA(status);perception::gpu::DeviceScope selected(0);Test();
        std::cout<<"CUDA inclusive scan and stable compact indices passed\n";return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
