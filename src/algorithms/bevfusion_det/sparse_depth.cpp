#include "sparse_depth.hpp"
#include "sparse_depth_kernels.hpp"
#include "ops/cuda/scan.hpp"
#include "static_plan.hpp"
#include "gpu_profiling.hpp"
#include "common/cuda.hpp"
#include <algorithm>

namespace perception::bevfusion_det {
using gpu::DeviceBytes;
using gpu::PinnedBytes;
struct CudaSparseDepth::Impl {
    std::vector<depthops::Projection> matrices;
    std::vector<bool> enabled;
    std::size_t image_pixels{};
    DeviceBytes params,pixels,depths,flags,prefix,out_pixels,out_depths,counts,temp;
    PinnedBytes host_counts;
    std::size_t capacity{0};
    int last_count{0};
    int prepared_count{-1};
    std::size_t scan_bytes{0};
    void Reserve(int n) {
        if(std::size_t(n)<=capacity)return;
        const auto next=std::max(std::size_t(n),std::min<std::size_t>(10000000,capacity+capacity/2));
        for(auto* p:{&pixels,&depths,&flags,&prefix})p->Reserve(next*4);
        out_pixels.Reserve(next*matrices.size()*4);out_depths.Reserve(next*matrices.size()*4);
        capacity=next;
    }
};
CudaSparseDepth::CudaSparseDepth(const StaticCameraPlan& plan,cudaStream_t stream):impl_(std::make_unique<Impl>()) {
    auto& w=*impl_;
    w.matrices.resize(plan.spec.views);w.enabled.resize(plan.spec.views);w.image_pixels=plan.spec.ImagePixels();
    for(int n=0;n<plan.spec.views;++n) {
        w.matrices[n].height=plan.spec.image[0];w.matrices[n].width=plan.spec.image[1];
        w.enabled[n]=plan.cameras[n].valid;
        for(int a=0;a<3;++a)for(int b=0;b<4;++b) {
            w.matrices[n].lidar2img[a*4+b]=plan.cameras[n].lidar2img(a,b);
            w.matrices[n].augmentation[a*4+b]=plan.cameras[n].aug(a,b);
        }
    }
    try {
        w.params.Reserve(w.matrices.size()*sizeof(depthops::Projection));w.counts.Reserve(w.matrices.size()*sizeof(int));w.host_counts.Reserve(w.matrices.size()*sizeof(int));
        PERCEPTION_CUDA(cudaMemcpyAsync(w.params.data(),w.matrices.data(),w.matrices.size()*sizeof(depthops::Projection),cudaMemcpyHostToDevice,stream));
        PERCEPTION_CUDA(cudaMemsetAsync(w.counts.data(),0,w.matrices.size()*sizeof(int),stream));
    } catch(...) {(void)cudaStreamSynchronize(stream);throw;}
}
CudaSparseDepth::~CudaSparseDepth()=default;
void CudaSparseDepth::Prepare(int n,cudaStream_t stream) {
    Require(n>=0&&n<=10000000,"Invalid sparse depth point count");
    auto& w=*impl_;
    if(w.prepared_count==n)return;
    // Invalidate first so a failed resize/query cannot leave a stale fast path.
    w.prepared_count=-1;
    if(n && std::any_of(w.enabled.begin(),w.enabled.end(),[](bool b){return b;})) {
        w.Reserve(n);
        std::size_t bytes=0;
        PERCEPTION_CUDA(gpu::ops::InclusiveSumI32(nullptr,bytes,w.flags.as<int>(),w.prefix.as<int>(),n,stream));
        w.temp.Reserve(bytes);w.scan_bytes=bytes;
    }
    w.prepared_count=n;
}
void CudaSparseDepth::Forward(const float* points,int n,float* out,std::size_t size,
                              cudaStream_t stream,profiling::GpuProfiler* profile) {
    Require(n>=0&&n<=10000000&&(!n||points),"Invalid sparse depth point buffer");
    auto& w=*impl_;
    Require(out&&size>=w.matrices.size()*w.image_pixels,"Sparse depth output buffer too short",ErrorCode::InternalError);
    try {
        const bool active=n && std::any_of(w.enabled.begin(),w.enabled.end(),[](bool b){return b;});
        Prepare(n,stream);
        std::size_t scan_bytes=w.scan_bytes;
        auto start=[&](const char* name){return profile?profile->Start(name,stream):-1;};
        auto stop=[&](int token){if(profile)profile->Stop(token,stream);PERCEPTION_CUDA(cudaPeekAtLastError());};
        int token=start("sparse_depth_clear");
        PERCEPTION_CUDA(cudaMemsetAsync(out,0,w.matrices.size()*w.image_pixels*sizeof(float),stream));
        PERCEPTION_CUDA(cudaMemsetAsync(w.counts.data(),0,w.matrices.size()*sizeof(int),stream));stop(token);
        w.last_count=n;
        if(!active)return;
        for(int c=0;c<int(w.matrices.size());++c) {
            if(!w.enabled[c])continue;
            const auto offset=std::size_t(c)*w.capacity;
            auto* px=w.out_pixels.as<int>()+offset;auto* ds=w.out_depths.as<float>()+offset;
            auto* count=w.counts.as<int>()+c;
            token=start("sparse_depth_projection");
            depthops::Project(points,n,c,w.params.as<depthops::Projection>(),w.pixels.as<int>(),w.depths.as<float>(),w.flags.as<int>(),stream);stop(token);
            token=start("sparse_depth_compact");
            PERCEPTION_CUDA(gpu::ops::InclusiveSumI32(w.temp.data(),scan_bytes,w.flags.as<int>(),w.prefix.as<int>(),n,stream));
            depthops::Compact(n,w.pixels.as<int>(),w.depths.as<float>(),w.flags.as<int>(),w.prefix.as<int>(),px,ds,count,stream);stop(token);
            token=start("sparse_depth_scatter");
            depthops::Scatter(n,px,ds,count,out,stream);stop(token);
        }
    } catch(...) {(void)cudaStreamSynchronize(stream);throw;}
}
void CudaSparseDepth::DownloadCandidates(std::vector<int>& pixels,std::vector<float>& depths,cudaStream_t stream) const {
    auto& w=*impl_;
    try {
        PERCEPTION_CUDA(cudaMemcpyAsync(w.host_counts.data(),w.counts.data(),w.matrices.size()*sizeof(int),cudaMemcpyDeviceToHost,stream));
        PERCEPTION_CUDA(cudaStreamSynchronize(stream));
        const auto* count=w.host_counts.as<int>();std::size_t total=0;
        for(int c=0;c<int(w.matrices.size());++c){Require(count[c]>=0&&count[c]<=w.last_count,"Invalid depth candidate count",ErrorCode::InternalError);total+=count[c];}
        pixels.resize(total);depths.resize(total);std::size_t offset=0;
        for(int c=0;c<int(w.matrices.size());++c) {
            if(!count[c])continue;
            PERCEPTION_CUDA(cudaMemcpyAsync(pixels.data()+offset,w.out_pixels.as<int>()+std::size_t(c)*w.capacity,count[c]*sizeof(int),cudaMemcpyDeviceToHost,stream));
            PERCEPTION_CUDA(cudaMemcpyAsync(depths.data()+offset,w.out_depths.as<float>()+std::size_t(c)*w.capacity,count[c]*sizeof(float),cudaMemcpyDeviceToHost,stream));
            offset+=count[c];
        }
        PERCEPTION_CUDA(cudaStreamSynchronize(stream));
    } catch(...) {(void)cudaStreamSynchronize(stream);throw;}
}
} // namespace perception::bevfusion_det
