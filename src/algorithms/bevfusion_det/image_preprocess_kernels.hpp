#pragma once
#include <cuda_runtime_api.h>
#include "sampling_tap.hpp"
namespace perception::bevfusion_det {
struct ImageParameters {int height,width;float mean[3],stddev[3];unsigned char border[3];};
void FusedImagePreprocess(const unsigned char*,ImageParameters,const int*,const SamplingTap*,float*,cudaStream_t);
} // namespace perception::bevfusion_det
