#pragma once
#include <perception/types/sensor.hpp>
#include <cuda_runtime_api.h>
#include <array>
#include <cstddef>
#include <memory>

namespace perception::profiling {class GpuProfiler;}
namespace perception::bevfusion_det {
struct StaticCameraPlan;
// Private, fixed-calibration CUDA image path. Use on the detector's device and
// stream; drain submitted work before destruction or reuse after a failure.
class CudaImagePreprocessor {
public:
    CudaImagePreprocessor(const StaticCameraPlan&,cudaStream_t);
    ~CudaImagePreprocessor();
    CudaImagePreprocessor(const CudaImagePreprocessor&)=delete;
    CudaImagePreprocessor& operator=(const CudaImagePreprocessor&)=delete;
    // Performs all current-image checks without submitting GPU work.
    void Validate(const std::array<const ImageView*,5>&) const;
    // Writes five Float32 CHW slots, including zeros for disabled cameras.
    // Host crops are staged in instance-owned pinned buffers. HostPinned crops
    // are copied directly; caller buffers must live until the stream completes.
    // No image-buffer allocation or synchronization occurs in the normal path.
    void Forward(const std::array<const ImageView*,5>&,float* device_output,
                 std::size_t output_floats,cudaStream_t,
                 profiling::GpuProfiler* profile=nullptr);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace perception::bevfusion_det
