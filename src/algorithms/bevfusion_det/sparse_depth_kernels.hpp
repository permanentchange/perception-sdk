#pragma once
#include <cuda_runtime_api.h>
namespace perception::bevfusion_det::depthops {
struct Projection {int height,width;float lidar2img[12],augmentation[12];}; // row-major 3x4
void Project(const float*,int,int,const Projection*,int*,float*,int*,cudaStream_t);
void Compact(int,const int*,const float*,const int*,const int*,int*,float*,int*,cudaStream_t);
void Scatter(int,const int*,const float*,const int*,float*,cudaStream_t);
} // namespace perception::bevfusion_det::depthops
