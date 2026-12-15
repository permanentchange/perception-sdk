#include "ops/cuda/image_remap.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace perception::gpu::ops {
namespace {

__device__ int FloorDiv32(int value) {
    const int quotient = value / 32;
    return value % 32 < 0 ? quotient - 1 : quotient;
}

__device__ unsigned char ReadPixel(
    const unsigned char* source,
    std::size_t stride,
    int x,
    int y,
    int channel,
    int width,
    int height,
    unsigned char border) {
    if (x < 0 || y < 0 || x >= width || y >= height) return border;
    return source[static_cast<std::size_t>(y) * stride +
                  static_cast<std::size_t>(x) * 3 +
                  static_cast<std::size_t>(channel)];
}

__global__ void RemapKernel(
    const unsigned char* source,
    int source_width,
    int source_height,
    std::size_t source_stride,
    const float* map_x,
    const float* map_y,
    int output_width,
    int output_height,
    unsigned char border_r,
    unsigned char border_g,
    unsigned char border_b,
    unsigned char* output,
    std::size_t output_stride) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = output_width * output_height;
    if (index >= count) return;

    const float sx = map_x[index];
    const float sy = map_y[index];
    auto* destination =
        output + static_cast<std::size_t>(index / output_width) * output_stride +
        static_cast<std::size_t>(index % output_width) * 3;

    if (!isfinite(sx) || !isfinite(sy) ||
        sx <= -1.0f || sy <= -1.0f ||
        sx >= static_cast<float>(source_width) ||
        sy >= static_cast<float>(source_height)) {
        destination[0] = border_r;
        destination[1] = border_g;
        destination[2] = border_b;
        return;
    }

    // Match OpenCV's INTER_BITS=5 coordinate quantization (round-to-even).
    const int fixed_x = __float2int_rn(sx * 32.0f);
    const int fixed_y = __float2int_rn(sy * 32.0f);
    const int x0 = FloorDiv32(fixed_x);
    const int y0 = FloorDiv32(fixed_y);
    const int fx = fixed_x - x0 * 32;
    const int fy = fixed_y - y0 * 32;

    // OpenCV's 15-bit interpolation table; coefficients sum to 1<<15.
    const int w00 = (32 - fx) * (32 - fy) * 32;
    const int w01 = fx * (32 - fy) * 32;
    const int w10 = (32 - fx) * fy * 32;
    const int w11 = fx * fy * 32;

    const unsigned char border[3] = {border_r, border_g, border_b};
    #pragma unroll
    for (int channel = 0; channel < 3; ++channel) {
        const int p00 = ReadPixel(source, source_stride, x0, y0, channel,
                                  source_width, source_height, border[channel]);
        const int p01 = ReadPixel(source, source_stride, x0 + 1, y0, channel,
                                  source_width, source_height, border[channel]);
        const int p10 = ReadPixel(source, source_stride, x0, y0 + 1, channel,
                                  source_width, source_height, border[channel]);
        const int p11 = ReadPixel(source, source_stride, x0 + 1, y0 + 1, channel,
                                  source_width, source_height, border[channel]);
        const int sum = p00 * w00 + p01 * w01 + p10 * w10 + p11 * w11;
        const int value = (sum + (1 << 14)) >> 15;
        destination[channel] = static_cast<unsigned char>(
            value < 0 ? 0 : (value > 255 ? 255 : value));
    }
}

}  // namespace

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
    cudaStream_t stream) {
    const int count = output_width * output_height;
    RemapKernel<<<(count + 255) / 256, 256, 0, stream>>>(
        source, source_width, source_height, source_stride_bytes,
        map_x, map_y, output_width, output_height,
        border_rgb[0], border_rgb[1], border_rgb[2],
        output, output_stride_bytes);
}

}  // namespace perception::gpu::ops
