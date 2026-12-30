#include <perception/centerpoint_grae_tracker.hpp>
#include <perception/bevfusion_det_grae_tracker.hpp>
#include <iostream>
#include <perception/centerpoint_grae_cv_predictor.hpp>
#include <perception/bevfusion_det_grae_cv_predictor.hpp>

// Only unavailable factories are exercised; no model/device is required.
int main() {
    using namespace perception;
#ifndef PERCEPTION_TEST_HAS_CENTERPOINT_GRAE
    std::unique_ptr<ICenterPointGRAETracker> lidar;
    if (CreateCenterPointGRAETracker({},lidar).code!=ErrorCode::NotSupported || lidar) return 1;
#endif
#ifndef PERCEPTION_TEST_HAS_BEVFUSION_DET_GRAE
    std::unique_ptr<IBEVFusionDetGRAETracker> fusion;
    if (CreateBEVFusionDetGRAETracker({},fusion).code!=ErrorCode::NotSupported || fusion) return 1;
#endif
#ifndef PERCEPTION_TEST_HAS_CENTERPOINT_GRAE_CV
    std::unique_ptr<ICenterPointGRAETrackerCVPredictor> lidar_cv;
    if (CreateCenterPointGRAETrackerCVPredictor({},lidar_cv).code!=ErrorCode::NotSupported || lidar_cv) return 1;
#endif
#ifndef PERCEPTION_TEST_HAS_BEVFUSION_DET_GRAE_CV
    std::unique_ptr<IBEVFusionDetGRAETrackerCVPredictor> fusion_cv;
    if (CreateBEVFusionDetGRAETrackerCVPredictor({},fusion_cv).code!=ErrorCode::NotSupported || fusion_cv) return 1;
#endif
    std::cout<<"PASS unavailable compositions return NotSupported\n";
}
