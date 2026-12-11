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
__global__ void Horizontal(const unsigned char* crop,int width,int count,int output_width,
                           const ImageResizeSpan* spans,const int* weights,
                           unsigned char* output) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    const int channel=i%3,x=(i/3)%output_width,y=i/(output_width*3);
    const auto span=spans[x];
    int sum=1<<21;
    for(int k=0;k<span.count;++k)
        sum+=int(crop[(y*width+span.start+k)*3+channel])*weights[span.offset+k];
    output[i]=ClipPixel(sum);
}
__global__ void VerticalNormalize(const unsigned char* horizontal,ImageParameters p,
                                  const ImageResizeSpan* spans,const int* weights,
                                  float* output) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=3*p.height*p.width)return;
    const int channel=i/(p.height*p.width),pixel=i%(p.height*p.width),x=pixel%p.width,y=pixel/p.width;
    const auto span=spans[y];
    int sum=1<<21;
    for(int k=0;k<span.count;++k)
        sum+=int(horizontal[((span.start+k)*p.width+x)*3+channel])*weights[span.offset+k];
    const float mean=p.mean[channel];
    const float stdv=p.stddev[channel];
    // Separate correctly-rounded operations preserve the CPU Float32 contract;
    // FP16 TensorRT tactics do not change the Engine's Float32 image input.
    output[i]=__fdiv_rn(__fsub_rn(float(ClipPixel(sum)),mean),stdv);
}
} // namespace
void ResizeImageHorizontal(const unsigned char* crop,int width,int height,int output_width,
                           const ImageResizeSpan* spans,const int* weights,
                           unsigned char* output,cudaStream_t stream) {
    const int count=height*output_width*3;
    Horizontal<<<(count+255)/256,256,0,stream>>>(crop,width,count,output_width,spans,weights,output);
}
void ResizeImageVerticalNormalize(const unsigned char* horizontal,ImageParameters p,
                                  const ImageResizeSpan* spans,const int* weights,
                                  float* output,cudaStream_t stream) {
    const int count=3*p.height*p.width;
    VerticalNormalize<<<(count+255)/256,256,0,stream>>>(horizontal,p,spans,weights,output);
}
} // namespace perception::bevfusion_det
