#include "image_preprocess_kernels.hpp"
#include <cuda_runtime.h>
namespace perception::bevfusion_det {
namespace {
__global__ void Fused(const unsigned char* source,ImageParameters p,const int* offsets,const SamplingTap* taps,float* output) {
    int i=blockIdx.x*blockDim.x+threadIdx.x,count=p.height*p.width;
    if(i>=count)return;
    float sum[3]={};
    for(int j=offsets[i];j<offsets[i+1];++j){
        const auto t=taps[j];
        #pragma unroll
        for(int c=0;c<3;++c){
            const unsigned char value=t.index<0?p.border[c]:source[t.index*3+c];
            sum[c]=__fadd_rn(sum[c],__fmul_rn(float(value),t.weight));
        }
    }
    #pragma unroll
    for(int c=0;c<3;++c){
        float pixel=fminf(255.f,fmaxf(0.f,floorf(sum[c]+.5f)));
        output[c*count+i]=__fdiv_rn(__fsub_rn(pixel,p.mean[c]),p.stddev[c]);
    }
}
}
void FusedImagePreprocess(const unsigned char* source,ImageParameters p,const int* offsets,const SamplingTap* taps,float* output,cudaStream_t stream){
    const int n=p.height*p.width;Fused<<<(n+255)/256,256,0,stream>>>(source,p,offsets,taps,output);
}
}
