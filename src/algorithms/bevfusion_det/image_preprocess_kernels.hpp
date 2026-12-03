#pragma once
#include <cuda_runtime_api.h>

namespace perception::bevfusion_det {
// Flat representation of the original CPU Bicubic coefficients.
struct ImageResizeSpan {int start,offset,count;};
void ResizeImageHorizontal(const unsigned char* crop,int crop_width,int crop_height,
                           const ImageResizeSpan*,const int* weights,
                           unsigned char* horizontal,cudaStream_t);
void ResizeImageVerticalNormalize(const unsigned char* horizontal,
                                  const ImageResizeSpan*,const int* weights,
                                  float* normalized,cudaStream_t);
} // namespace perception::bevfusion_det
