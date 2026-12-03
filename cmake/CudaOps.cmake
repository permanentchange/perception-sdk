include_guard(GLOBAL)
# Private reusable CUDA primitives. Embed objects in whichever detector needs
# them; avoid a new public ABI or extra runtime library in the DEB.
add_library(perception_cuda_ops OBJECT src/ops/cuda/scan.cu)
perception_cpp(perception_cuda_ops)
target_link_libraries(perception_cuda_ops PRIVATE CUDA::cudart)
set_target_properties(perception_cuda_ops PROPERTIES
    CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_VISIBILITY_PRESET hidden)
