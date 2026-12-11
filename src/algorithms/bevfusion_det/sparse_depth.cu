#include "sparse_depth_kernels.hpp"
#include "ops/cuda/stable_compact.cuh"
#include <cuda_runtime.h>
#include <cstddef>

namespace perception::bevfusion_det::depthops {
namespace {
__global__ void project(const float* points,int n,int camera,const Projection* matrices,
                        int* pixels,float* depths,int* keep) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    const float* p=points+std::size_t(i)*5;const auto& m=matrices[camera];
    float v[3]{};
    for(int a=0;a<3;++a) {
        for(int b=0;b<3;++b)v[a]=__fadd_rn(v[a],__fmul_rn(m.lidar2img[a*4+b],p[b]));
        v[a]=__fadd_rn(v[a],m.lidar2img[a*4+3]);
    }
    // Preserve std::clamp's comparison behavior and the existing projection.
    const float z=v[2]<1e-5f?1e-5f:(v[2]>1e5f?1e5f:v[2]);
    v[0]=__fdiv_rn(v[0],z);v[1]=__fdiv_rn(v[1],z);v[2]=z;
    float xy[2];
    for(int a=0;a<2;++a) {
        const float first=__fmul_rn(m.augmentation[a*4],v[0]);
        const float second=__fmul_rn(m.augmentation[a*4+1],v[1]);
        const float third=__fmul_rn(m.augmentation[a*4+2],v[2]);
        xy[a]=__fadd_rn(__fadd_rn(__fadd_rn(first,second),third),m.augmentation[a*4+3]);
    }
    const bool valid=xy[0]>=0.f && xy[0]<float(m.width) && xy[1]>=0.f && xy[1]<float(m.height);
    keep[i]=valid?1:0;pixels[i]=-1;depths[i]=z;
    if(valid)pixels[i]=camera*m.height*m.width+int(xy[1])*m.width+int(xy[0]);
}
__global__ void compact(int n,const int* pixels,const float* depths,const int* keep,
                        const int* prefix,int* out_pixels,float* out_depth,int* count) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    const int slot=gpu::ops::StableCompactSlot(i,n,keep,prefix,count);
    if(slot>=0){out_pixels[slot]=pixels[i];out_depth[slot]=depths[i];}
}
__global__ void scatter(int bound,const int* pixels,const float* depths,const int* count,float* out) {
    // Keep the original four writes per thread and overwrite semantics. Extra
    // inactive blocks avoid reading the compacted count back to the CPU.
    const int n=*count;int i=blockIdx.x*512+threadIdx.x;
    #pragma unroll
    for(int k=0;k<4;++k,i+=128)if(i<bound && i<n)out[pixels[i]]=depths[i];
}
}
void Project(const float* p,int n,int c,const Projection* m,int* px,float* d,int* keep,cudaStream_t s) {
    project<<<(n+255)/256,256,0,s>>>(p,n,c,m,px,d,keep);
}
void Compact(int n,const int* px,const float* d,const int* keep,const int* prefix,
             int* out_px,float* out_d,int* count,cudaStream_t s) {
    compact<<<(n+255)/256,256,0,s>>>(n,px,d,keep,prefix,out_px,out_d,count);
}
void Scatter(int n,const int* px,const float* d,const int* count,float* out,cudaStream_t s) {
    scatter<<<(n+511)/512,128,0,s>>>(n,px,d,count,out);
}
} // namespace perception::bevfusion_det::depthops
