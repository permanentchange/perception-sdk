#pragma once
#include "ops.hpp"

namespace perception::bevfusion_det {
// Owned by a serial-use detector. Async copies never reference stack-local
// scratch that could be destroyed before the inference error path drains GPU work.
struct Workspace {
    VoxelWorkspace voxel;
    SparseCapacityWorkspace sparse_capacity;
    // Allocated only for opt-in diagnostics; normal image inputs stay on GPU.
    std::vector<float> diagnostic_images;
    std::vector<Eigen::half> half_voxels;
    std::vector<int> depth_pixels;
    std::vector<float> depth_values,local_scores;
    std::vector<std::int64_t> query_ids;
    std::map<std::string,std::vector<float>> predictions;
};
} // namespace perception::bevfusion_det
