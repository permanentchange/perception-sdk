#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace perception::gpu::ops {

// RGB8 inverse remap with OpenCV INTER_LINEAR/BORDER_CONSTANT sampling.
// Map arrays are row-major Float32 source coordinates; all buffers are device
// memory. The operation is enqueued on the caller-owned stream.
void RemapRGB8(
    const std::uint8_t* source,
    int source_width,
    int source_height,
    std::size_t source_stride_bytes,
    const float* map_x,
    const float* map_y,
    int output_width,
    int output_height,
    const std::uint8_t border_rgb[3],
    std::uint8_t* output,
    std::size_t output_stride_bytes,
    cudaStream_t stream);

}  // namespace perception::gpu::ops
