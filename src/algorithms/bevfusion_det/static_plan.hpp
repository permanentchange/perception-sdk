#pragma once
#include "ops.hpp"

namespace perception::bevfusion_det {
// Private immutable-by-convention plan for the lifetime of one detector.
// Calibration, enabled slots and image dimensions are fixed by its config.
struct StaticCameraPlan {
    std::array<Camera,5> cameras;
    std::array<PreprocessPlan,5> preprocess;
    std::vector<float> mask=std::vector<float>(5,0.f);
    std::vector<float> geometry;
    PoolPlan pool;
};
StaticCameraPlan BuildStaticCameraPlan(const BEVFusionDetConfig&,const std::vector<std::string>& slots);
} // namespace perception::bevfusion_det
