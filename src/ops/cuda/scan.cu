#include "scan.hpp"
#include <cub/device/device_scan.cuh>

namespace perception::gpu::ops {
cudaError_t InclusiveSumI32(void* temporary,std::size_t& temporary_bytes,
                             const int* flags,int* prefix,int count,cudaStream_t stream) {
    return cub::DeviceScan::InclusiveSum(temporary,temporary_bytes,flags,prefix,count,stream);
}
} // namespace perception::gpu::ops
