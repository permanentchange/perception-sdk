#pragma once
#include "ops.hpp"
#include "ops/camera/undistortion.hpp"
#include "sampling_tap.hpp"

namespace perception::bevfusion_det {
struct FusedSamplingPlan {
    unsigned source_width{},source_height{};
    std::array<unsigned char,3> border{};
    std::vector<int> offsets;
    std::vector<SamplingTap> taps;
};
FusedSamplingPlan BuildFusedSamplingPlan(const PreprocessPlan&,bool antialias,
    const camera::FisheyeCalibration* source=nullptr,const camera::PinholeCalibration* target=nullptr,
    std::array<unsigned char,3> border={});
void FusedImageReference(const ImageView&,const PreprocessPlan&,const FusedSamplingPlan&,float*,std::size_t);
// Fixed calibration and sampling maps for one detector instance.
struct StaticCameraPlan {
    ModelSpec spec;
    std::vector<Camera> cameras;
    std::vector<PreprocessPlan> preprocess;
    std::vector<FusedSamplingPlan> sampling;
    std::vector<float> mask;
    std::vector<float> geometry;
    PoolPlan pool;
};
StaticCameraPlan BuildStaticCameraPlan(const BEVFusionDetConfig&,const std::vector<std::string>& slots,const ModelSpec&);
} // namespace perception::bevfusion_det
