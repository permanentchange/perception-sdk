#include <perception/centerpoint_grae_tracker.hpp>
#include <perception/bevfusion_det_grae_tracker.hpp>
#include <iostream>
#include <perception/centerpoint_grae_cv_predictor.hpp>
#include <perception/bevfusion_det_grae_cv_predictor.hpp>

// Only unavailable factories are exercised; no model/device is required.
int main() {
    using namespace perception;
#ifndef PERCEPTION_TEST_HAS_CENTERPOINT_GRAE
    CenterPointGRAETrackerConfig lidar_config;lidar_config.tracker.ego_frame_id="keep";
    if (LoadCenterPointGRAETrackerConfig("missing",lidar_config).code!=ErrorCode::NotSupported || lidar_config.tracker.ego_frame_id!="keep") return 1;
    std::unique_ptr<ICenterPointGRAETracker> lidar;
    if (CreateCenterPointGRAETracker({},lidar).code!=ErrorCode::NotSupported || lidar) return 1;
#endif
#ifndef PERCEPTION_TEST_HAS_BEVFUSION_DET_GRAE
    BEVFusionDetGRAETrackerConfig fusion_config;fusion_config.tracker.ego_frame_id="keep";
    if (LoadBEVFusionDetGRAETrackerConfig("missing",fusion_config).code!=ErrorCode::NotSupported || fusion_config.tracker.ego_frame_id!="keep") return 1;
    std::unique_ptr<IBEVFusionDetGRAETracker> fusion;
    if (CreateBEVFusionDetGRAETracker({},fusion).code!=ErrorCode::NotSupported || fusion) return 1;
#endif
#ifndef PERCEPTION_TEST_HAS_CENTERPOINT_GRAE_CV
    CenterPointGRAETrackerCVPredictorConfig lidar_cv_config;lidar_cv_config.tracker.ego_frame_id="keep";
    if (LoadCenterPointGRAETrackerCVPredictorConfig("missing",lidar_cv_config).code!=ErrorCode::NotSupported || lidar_cv_config.tracker.ego_frame_id!="keep") return 1;
    std::unique_ptr<ICenterPointGRAETrackerCVPredictor> lidar_cv;
    if (CreateCenterPointGRAETrackerCVPredictor({},lidar_cv).code!=ErrorCode::NotSupported || lidar_cv) return 1;
#endif
#ifndef PERCEPTION_TEST_HAS_BEVFUSION_DET_GRAE_CV
    BEVFusionDetGRAETrackerCVPredictorConfig fusion_cv_config;fusion_cv_config.tracker.ego_frame_id="keep";
    if (LoadBEVFusionDetGRAETrackerCVPredictorConfig("missing",fusion_cv_config).code!=ErrorCode::NotSupported || fusion_cv_config.tracker.ego_frame_id!="keep") return 1;
    std::unique_ptr<IBEVFusionDetGRAETrackerCVPredictor> fusion_cv;
    if (CreateBEVFusionDetGRAETrackerCVPredictor({},fusion_cv).code!=ErrorCode::NotSupported || fusion_cv) return 1;
#endif
    std::cout<<"PASS unavailable compositions return NotSupported\n";
}
