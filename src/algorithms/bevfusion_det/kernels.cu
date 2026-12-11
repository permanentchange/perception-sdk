#include "kernels.hpp"
#include <cuda_fp16.h>
namespace perception::bevfusion_det {
__global__ void Cast(const __half* in,float* out,std::size_t n) {
    std::size_t i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=__half2float(in[i]);
}
void HalfToFloat(const void* in,float* out,std::size_t n,cudaStream_t s) {Cast<<<(n+255)/256,256,0,s>>>(static_cast<const __half*>(in),out,n);}
__global__ void Reduce(const float* f,const float* d,const int* ids,const int* starts,const int* ranks,int intervals,float* out,int channels,int feature_pixels,int depths,int pool_pixels) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=intervals*channels)return;
    int seg=i/channels,c=i%channels;float sum=0;
    for(int j=starts[seg];j<starts[seg+1];++j) {
        int p=ids[j],pixel=p%feature_pixels,cam=p/(depths*feature_pixels);
        // Materialize the FP32 lift product before the sequential addition.
        sum=__fadd_rn(sum,__fmul_rn(f[(cam*channels+c)*feature_pixels+pixel],d[p]));
    }out[c*pool_pixels+ranks[seg]]=sum;
}
void Pool(const float* f,const float* d,const int* ids,const int* starts,const int* ranks,int n,float* out,int channels,int feature_pixels,int depths,int pool_pixels,cudaStream_t s) {
    if(n) Reduce<<<(n*channels+255)/256,256,0,s>>>(f,d,ids,starts,ranks,n,out,channels,feature_pixels,depths,pool_pixels);
}
}
