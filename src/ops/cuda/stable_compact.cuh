#pragma once
// Device-side stable compaction index shared by voxel and depth scatter kernels.
// The payload layout/validation stay with each algorithm.
#include <cuda_runtime.h>

namespace perception::gpu::ops {
// Preconditions: 0 <= index < count, count > 0, flags are 0/1,
// and prefix is the inclusive scan of flags on the same stream.
// The last input thread publishes the selected count even if it is filtered.
// Returns -1 for a discarded element, otherwise its stable output position.
__device__ __forceinline__ int StableCompactSlot(int index,int count,
                                                   const int* flags,const int* prefix,
                                                   int* selected_count) {
    if(index==count-1)*selected_count=prefix[index];
    return flags[index] ? prefix[index]-1 : -1;
}
} // namespace perception::gpu::ops
