#include "image_preprocess_kernels.hpp"
#include <cuda_runtime.h>

namespace perception::bevfusion_det {
namespace {
// Match the CPU's two signed fixed-point filters, including rounding and
// clipping to UInt8 BETWEEN passes. Do not replace this with texture bilinear.
__device__ unsigned char ClipPixel(int sum) {
    const int value=sum>>22;
    return static_cast<unsigned char>(value<0?0:(value>255?255:value));
}
__global__ void Horizontal(const unsigned char* crop,int width,int count,
                           const ImageResizeSpan* spans,const int* weights,
                           unsigned char* output) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    const int channel=i%3,x=(i/3)%384,y=i/(384*3);
    const auto span=spans[x];
    int sum=1<<21;
    for(int k=0;k<span.count;++k)
        sum+=int(crop[(y*width+span.start+k)*3+channel])*weights[span.offset+k];
    output[i]=ClipPixel(sum);
}
__global__ void VerticalNormalize(const unsigned char* horizontal,
                                  const ImageResizeSpan* spans,const int* weights,
                                  float* output) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=3*224*384)return;
    const int channel=i/(224*384),pixel=i%(224*384),x=pixel%384,y=pixel/384;
    const auto span=spans[y];
    int sum=1<<21;
    for(int k=0;k<span.count;++k)
        sum+=int(horizontal[((span.start+k)*384+x)*3+channel])*weights[span.offset+k];
    const float mean=channel==0?123.675f:(channel==1?116.28f:103.53f);
    const float stdv=channel==0?58.395f:(channel==1?57.12f:57.375f);
    // Separate correctly-rounded operations preserve the CPU Float32 contract;
    // FP16 TensorRT tactics do not change the Engine's Float32 image input.
    output[i]=__fdiv_rn(__fsub_rn(float(ClipPixel(sum)),mean),stdv);
}
} // namespace
void ResizeImageHorizontal(const unsigned char* crop,int width,int height,
                           const ImageResizeSpan* spans,const int* weights,
                           unsigned char* output,cudaStream_t stream) {
    const int count=height*384*3;
    Horizontal<<<(count+255)/256,256,0,stream>>>(crop,width,count,spans,weights,output);
}
void ResizeImageVerticalNormalize(const unsigned char* horizontal,
                                  const ImageResizeSpan* spans,const int* weights,
                                  float* output,cudaStream_t stream) {
    constexpr int count=3*224*384;
    VerticalNormalize<<<(count+255)/256,256,0,stream>>>(horizontal,spans,weights,output);
}
} // namespace perception::bevfusion_det
