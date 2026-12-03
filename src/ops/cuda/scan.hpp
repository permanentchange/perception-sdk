#pragma once
// Internal CUDA scan primitive. Callers own scratch and stream lifetime.
#include <cuda_runtime_api.h>
#include <cstddef>

namespace perception::gpu::ops {
// Inclusive sum of nonnegative Int32 flags. For count > 0, pass nullptr as
// temporary to query required bytes; reuse the same scratch for execution.
// No host synchronization or allocation is performed here.
cudaError_t InclusiveSumI32(void* temporary,std::size_t& temporary_bytes,
                             const int* flags,int* prefix,int count,cudaStream_t stream);
} // namespace perception::gpu::ops
