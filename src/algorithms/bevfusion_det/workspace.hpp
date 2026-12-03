#pragma once
#include "ops.hpp"

namespace perception::bevfusion_det {
// Owned by a serial-use detector. Async copies never reference stack-local
// scratch that could be destroyed before the inference error path drains GPU work.
struct Workspace {
    ImageWorkspace image;
    VoxelWorkspace voxel;
    SparseCapacityWorkspace sparse_capacity;
    std::vector<float> normalized=std::vector<float>(5*3*224*384,0.f);
    std::vector<Eigen::half> half_voxels;
    std::vector<int> depth_pixels;
    std::vector<float> depth_values,local_scores;
    std::vector<std::int64_t> query_ids;
    std::map<std::string,std::vector<float>> predictions;
};
} // namespace perception::bevfusion_det
