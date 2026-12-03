#include "kernels.hpp"
#include <cuda_fp16.h>
namespace perception::bevfusion_det {
__global__ void Cast(const __half* in,float* out,std::size_t n) {
    std::size_t i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=__half2float(in[i]);
}
void HalfToFloat(const void* in,float* out,std::size_t n,cudaStream_t s) {Cast<<<(n+255)/256,256,0,s>>>(static_cast<const __half*>(in),out,n);}
__global__ void Reduce(const float* f,const float* d,const int* ids,const int* starts,const int* ranks,int intervals,float* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=intervals*80)return;
    int seg=i/80,c=i%80;float sum=0;
    for(int j=starts[seg];j<starts[seg+1];++j) {
        int p=ids[j],pixel=p%(28*48),cam=p/(58*28*48);
        // Materialize the FP32 lift product before the sequential addition.
        sum=__fadd_rn(sum,__fmul_rn(f[(cam*80+c)*28*48+pixel],d[p]));
    }out[c*80*120+ranks[seg]]=sum;
}
void Pool(const float* f,const float* d,const int* ids,const int* starts,const int* ranks,int n,float* out,cudaStream_t s) {
    if(n) Reduce<<<(n*80+255)/256,256,0,s>>>(f,d,ids,starts,ranks,n,out);
}
}
