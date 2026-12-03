#pragma once
#include "ops.hpp"

namespace perception::bevfusion_det {
// Owned by a serial-use detector. Async copies never reference stack-local
// scratch that could be destroyed before the inference error path drains GPU work.
struct Workspace {
    Voxels diagnostic_voxels;
    // Stage 3 transitional readback; removed from normal inference by stage 4.
    std::vector<float> depth_points;
    std::vector<float> diagnostic_images;
    std::vector<int> depth_pixels;
    std::vector<float> depth_values,local_scores;
    std::vector<std::int64_t> query_ids;
    std::map<std::string,std::vector<float>> predictions;
};
} // namespace perception::bevfusion_det
