#include <perception/grae_kf.hpp>
#include <perception/centerpoint_grae_kf_tracker.hpp>
#include <perception/bevfusion_det_grae_kf_tracker.hpp>
#include <perception/centerpoint_grae_kf_cv_predictor.hpp>
#include <perception/bevfusion_det_grae_kf_cv_predictor.hpp>
int main() {
    using namespace perception;
#ifndef PERCEPTION_TEST_HAS_GRAE_KF
    GRAEKFTrackerConfig config;config.ego_frame_id="keep";
    std::unique_ptr<IGRAEKFTracker> tracker;
    if (CreateGRAEKFTracker(config,tracker).code!=ErrorCode::NotSupported || tracker) return 1;
    if (LoadGRAEKFTrackerConfig("unused",config).code!=ErrorCode::NotSupported || config.ego_frame_id!="keep") return 1;
#endif
#ifndef PERCEPTION_TEST_HAS_CENTERPOINT_GRAE_KF
    CenterPointGRAEKFTrackerConfig lidar_config;lidar_config.tracker.ego_frame_id="keep";
    if (LoadCenterPointGRAEKFTrackerConfig("missing",lidar_config).code!=ErrorCode::NotSupported || lidar_config.tracker.ego_frame_id!="keep") return 1;
    std::unique_ptr<ICenterPointGRAEKFTracker> lidar;
    if (CreateCenterPointGRAEKFTracker({},lidar).code!=ErrorCode::NotSupported || lidar) return 1;
#endif
#ifndef PERCEPTION_TEST_HAS_BEVFUSION_DET_GRAE_KF
    BEVFusionDetGRAEKFTrackerConfig fusion_config;fusion_config.tracker.ego_frame_id="keep";
    if (LoadBEVFusionDetGRAEKFTrackerConfig("missing",fusion_config).code!=ErrorCode::NotSupported || fusion_config.tracker.ego_frame_id!="keep") return 1;
    std::unique_ptr<IBEVFusionDetGRAEKFTracker> fusion;
    if (CreateBEVFusionDetGRAEKFTracker({},fusion).code!=ErrorCode::NotSupported || fusion) return 1;
#endif
#ifndef PERCEPTION_TEST_HAS_CENTERPOINT_GRAE_KF_CV
    CenterPointGRAEKFTrackerCVPredictorConfig lidar_cv_config;lidar_cv_config.tracker.ego_frame_id="keep";
    if (LoadCenterPointGRAEKFTrackerCVPredictorConfig("missing",lidar_cv_config).code!=ErrorCode::NotSupported || lidar_cv_config.tracker.ego_frame_id!="keep") return 1;
    std::unique_ptr<ICenterPointGRAEKFTrackerCVPredictor> lidar_cv;
    if (CreateCenterPointGRAEKFTrackerCVPredictor({},lidar_cv).code!=ErrorCode::NotSupported || lidar_cv) return 1;
#endif
#ifndef PERCEPTION_TEST_HAS_BEVFUSION_DET_GRAE_KF_CV
    BEVFusionDetGRAEKFTrackerCVPredictorConfig fusion_cv_config;fusion_cv_config.tracker.ego_frame_id="keep";
    if (LoadBEVFusionDetGRAEKFTrackerCVPredictorConfig("missing",fusion_cv_config).code!=ErrorCode::NotSupported || fusion_cv_config.tracker.ego_frame_id!="keep") return 1;
    std::unique_ptr<IBEVFusionDetGRAEKFTrackerCVPredictor> fusion_cv;
    if (CreateBEVFusionDetGRAEKFTrackerCVPredictor({},fusion_cv).code!=ErrorCode::NotSupported || fusion_cv) return 1;
#endif
    return 0;
}
