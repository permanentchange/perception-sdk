#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
namespace perception::bf1111 {
void HalfToFloat(const void*,float*,std::size_t,cudaStream_t);
void ScatterDepth(const int*,const float*,int,float*,cudaStream_t);
void Pool(const float*,const float*,const int*,const int*,const int*,int,float*,cudaStream_t);
}
