#pragma once
#include "ops.hpp"
#include "ops/camera/undistortion.hpp"

namespace perception::bevfusion_det {
// Private immutable-by-convention plan for the lifetime of one detector.
// Calibration, enabled slots and image dimensions are fixed by its config.
struct StaticCameraPlan {
    ModelSpec spec;
    std::vector<Camera> cameras;
    std::vector<PreprocessPlan> preprocess;
    std::vector<camera::RemapPlan> remap;
    std::vector<bool> remap_enabled;
    std::vector<float> mask;
    std::vector<float> geometry;
    PoolPlan pool;
};
StaticCameraPlan BuildStaticCameraPlan(const BEVFusionDetConfig&,const std::vector<std::string>& slots,const ModelSpec&);
} // namespace perception::bevfusion_det
