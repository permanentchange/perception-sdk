// Fixed-composition config loading crosses only public algorithm APIs.
#if (defined(PERCEPTION_HAS_CENTERPOINT_VOXEL) || defined(PERCEPTION_HAS_BEVFUSION_DET)) && \
    (defined(PERCEPTION_HAS_GRAE_3DMOT) || defined(PERCEPTION_HAS_GRAE_KF))
#include "common/config_yaml.hpp"
#endif
#include <perception/centerpoint_grae_tracker.hpp>
#include <perception/centerpoint_grae_cv_predictor.hpp>
#include <perception/centerpoint_grae_kf_tracker.hpp>
#include <perception/centerpoint_grae_kf_cv_predictor.hpp>
#include <perception/bevfusion_det_grae_tracker.hpp>
#include <perception/bevfusion_det_grae_cv_predictor.hpp>
#include <perception/bevfusion_det_grae_kf_tracker.hpp>
#include <perception/bevfusion_det_grae_kf_cv_predictor.hpp>
#include <new>
#include <utility>

namespace perception {
Status LoadCenterPointGRAETrackerConfig(const std::string& path,CenterPointGRAETrackerConfig& output) {
#if defined(PERCEPTION_HAS_CENTERPOINT_VOXEL) && defined(PERCEPTION_HAS_GRAE_3DMOT)
    try {
        const auto root=config_yaml::Read(path,{},"centerpoint_grae");
        config_yaml::Keys(root,{"schema_version","kind","detector","tracker","tools"});
        CenterPointGRAETrackerConfig config;
        auto status=LoadCenterPointVoxelConfig(path,config.detector,"detector");if(!status.ok()) return status;
        status=LoadGRAETrackerConfig(path,config.tracker,"tracker");if(!status.ok()) return status;
        config.tracker.object_classes=config.detector.model.public_classes;
        if(config.detector.device_id!=config.tracker.device_id || config.detector.ego_frame_id!=config.tracker.ego_frame_id)
            return {ErrorCode::InvalidConfig,"Detector/tracker device_id and ego_frame_id must match"};
        output=std::move(config);return {};
    } catch(const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"Composite config allocation failed"};}
      catch(const std::exception& e) {return {ErrorCode::InvalidConfig,path+": "+e.what()};}
#else
    (void)path;(void)output;
    return {ErrorCode::NotSupported,"Required composition backends are disabled"};
#endif
}
Status LoadCenterPointGRAETrackerCVPredictorConfig(const std::string& path,CenterPointGRAETrackerCVPredictorConfig& output) {
#if defined(PERCEPTION_HAS_CENTERPOINT_VOXEL) && defined(PERCEPTION_HAS_GRAE_3DMOT) && defined(PERCEPTION_HAS_CV_PREDICTOR)
    try {
        const auto root=config_yaml::Read(path,{},"centerpoint_grae_cv_predictor");
        config_yaml::Keys(root,{"schema_version","kind","detector","tracker","tools","predictor"});
        CenterPointGRAETrackerCVPredictorConfig config;
        auto status=LoadCenterPointVoxelConfig(path,config.detector,"detector");if(!status.ok()) return status;
        status=LoadGRAETrackerConfig(path,config.tracker,"tracker");if(!status.ok()) return status;
        config.tracker.object_classes=config.detector.model.public_classes;
        if(config.detector.device_id!=config.tracker.device_id || config.detector.ego_frame_id!=config.tracker.ego_frame_id)
            return {ErrorCode::InvalidConfig,"Detector/tracker device_id and ego_frame_id must match"};
        status=LoadCVPredictorConfig(path,config.predictor,"predictor");if(!status.ok()) return status;
        output=std::move(config);return {};
    } catch(const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"Composite config allocation failed"};}
      catch(const std::exception& e) {return {ErrorCode::InvalidConfig,path+": "+e.what()};}
#else
    (void)path;(void)output;
    return {ErrorCode::NotSupported,"Required composition backends are disabled"};
#endif
}
Status LoadCenterPointGRAEKFTrackerConfig(const std::string& path,CenterPointGRAEKFTrackerConfig& output) {
#if defined(PERCEPTION_HAS_CENTERPOINT_VOXEL) && defined(PERCEPTION_HAS_GRAE_KF)
    try {
        const auto root=config_yaml::Read(path,{},"centerpoint_grae_kf");
        config_yaml::Keys(root,{"schema_version","kind","detector","tracker","tools"});
        CenterPointGRAEKFTrackerConfig config;
        auto status=LoadCenterPointVoxelConfig(path,config.detector,"detector");if(!status.ok()) return status;
        status=LoadGRAEKFTrackerConfig(path,config.tracker,"tracker");if(!status.ok()) return status;
        config.tracker.object_classes=config.detector.model.public_classes;
        if(config.detector.device_id!=config.tracker.device_id || config.detector.ego_frame_id!=config.tracker.ego_frame_id)
            return {ErrorCode::InvalidConfig,"Detector/tracker device_id and ego_frame_id must match"};
        output=std::move(config);return {};
    } catch(const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"Composite config allocation failed"};}
      catch(const std::exception& e) {return {ErrorCode::InvalidConfig,path+": "+e.what()};}
#else
    (void)path;(void)output;
    return {ErrorCode::NotSupported,"Required composition backends are disabled"};
#endif
}
Status LoadCenterPointGRAEKFTrackerCVPredictorConfig(const std::string& path,CenterPointGRAEKFTrackerCVPredictorConfig& output) {
#if defined(PERCEPTION_HAS_CENTERPOINT_VOXEL) && defined(PERCEPTION_HAS_GRAE_KF) && defined(PERCEPTION_HAS_CV_PREDICTOR)
    try {
        const auto root=config_yaml::Read(path,{},"centerpoint_grae_kf_cv_predictor");
        config_yaml::Keys(root,{"schema_version","kind","detector","tracker","tools","predictor"});
        CenterPointGRAEKFTrackerCVPredictorConfig config;
        auto status=LoadCenterPointVoxelConfig(path,config.detector,"detector");if(!status.ok()) return status;
        status=LoadGRAEKFTrackerConfig(path,config.tracker,"tracker");if(!status.ok()) return status;
        config.tracker.object_classes=config.detector.model.public_classes;
        if(config.detector.device_id!=config.tracker.device_id || config.detector.ego_frame_id!=config.tracker.ego_frame_id)
            return {ErrorCode::InvalidConfig,"Detector/tracker device_id and ego_frame_id must match"};
        status=LoadCVPredictorConfig(path,config.predictor,"predictor");if(!status.ok()) return status;
        output=std::move(config);return {};
    } catch(const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"Composite config allocation failed"};}
      catch(const std::exception& e) {return {ErrorCode::InvalidConfig,path+": "+e.what()};}
#else
    (void)path;(void)output;
    return {ErrorCode::NotSupported,"Required composition backends are disabled"};
#endif
}
Status LoadBEVFusionDetGRAETrackerConfig(const std::string& path,BEVFusionDetGRAETrackerConfig& output) {
#if defined(PERCEPTION_HAS_BEVFUSION_DET) && defined(PERCEPTION_HAS_GRAE_3DMOT)
    try {
        const auto root=config_yaml::Read(path,{},"bevfusion_det_grae");
        config_yaml::Keys(root,{"schema_version","kind","detector","tracker","tools"});
        BEVFusionDetGRAETrackerConfig config;
        auto status=LoadBEVFusionDetConfig(path,config.detector,"detector");if(!status.ok()) return status;
        status=LoadGRAETrackerConfig(path,config.tracker,"tracker");if(!status.ok()) return status;
        config.tracker.object_classes=config.detector.model.classes;
        if(config.detector.device_id!=config.tracker.device_id || config.detector.ego_frame_id!=config.tracker.ego_frame_id)
            return {ErrorCode::InvalidConfig,"Detector/tracker device_id and ego_frame_id must match"};
        output=std::move(config);return {};
    } catch(const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"Composite config allocation failed"};}
      catch(const std::exception& e) {return {ErrorCode::InvalidConfig,path+": "+e.what()};}
#else
    (void)path;(void)output;
    return {ErrorCode::NotSupported,"Required composition backends are disabled"};
#endif
}
Status LoadBEVFusionDetGRAETrackerCVPredictorConfig(const std::string& path,BEVFusionDetGRAETrackerCVPredictorConfig& output) {
#if defined(PERCEPTION_HAS_BEVFUSION_DET) && defined(PERCEPTION_HAS_GRAE_3DMOT) && defined(PERCEPTION_HAS_CV_PREDICTOR)
    try {
        const auto root=config_yaml::Read(path,{},"bevfusion_det_grae_cv_predictor");
        config_yaml::Keys(root,{"schema_version","kind","detector","tracker","tools","predictor"});
        BEVFusionDetGRAETrackerCVPredictorConfig config;
        auto status=LoadBEVFusionDetConfig(path,config.detector,"detector");if(!status.ok()) return status;
        status=LoadGRAETrackerConfig(path,config.tracker,"tracker");if(!status.ok()) return status;
        config.tracker.object_classes=config.detector.model.classes;
        if(config.detector.device_id!=config.tracker.device_id || config.detector.ego_frame_id!=config.tracker.ego_frame_id)
            return {ErrorCode::InvalidConfig,"Detector/tracker device_id and ego_frame_id must match"};
        status=LoadCVPredictorConfig(path,config.predictor,"predictor");if(!status.ok()) return status;
        output=std::move(config);return {};
    } catch(const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"Composite config allocation failed"};}
      catch(const std::exception& e) {return {ErrorCode::InvalidConfig,path+": "+e.what()};}
#else
    (void)path;(void)output;
    return {ErrorCode::NotSupported,"Required composition backends are disabled"};
#endif
}
Status LoadBEVFusionDetGRAEKFTrackerConfig(const std::string& path,BEVFusionDetGRAEKFTrackerConfig& output) {
#if defined(PERCEPTION_HAS_BEVFUSION_DET) && defined(PERCEPTION_HAS_GRAE_KF)
    try {
        const auto root=config_yaml::Read(path,{},"bevfusion_det_grae_kf");
        config_yaml::Keys(root,{"schema_version","kind","detector","tracker","tools"});
        BEVFusionDetGRAEKFTrackerConfig config;
        auto status=LoadBEVFusionDetConfig(path,config.detector,"detector");if(!status.ok()) return status;
        status=LoadGRAEKFTrackerConfig(path,config.tracker,"tracker");if(!status.ok()) return status;
        config.tracker.object_classes=config.detector.model.classes;
        if(config.detector.device_id!=config.tracker.device_id || config.detector.ego_frame_id!=config.tracker.ego_frame_id)
            return {ErrorCode::InvalidConfig,"Detector/tracker device_id and ego_frame_id must match"};
        output=std::move(config);return {};
    } catch(const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"Composite config allocation failed"};}
      catch(const std::exception& e) {return {ErrorCode::InvalidConfig,path+": "+e.what()};}
#else
    (void)path;(void)output;
    return {ErrorCode::NotSupported,"Required composition backends are disabled"};
#endif
}
Status LoadBEVFusionDetGRAEKFTrackerCVPredictorConfig(const std::string& path,BEVFusionDetGRAEKFTrackerCVPredictorConfig& output) {
#if defined(PERCEPTION_HAS_BEVFUSION_DET) && defined(PERCEPTION_HAS_GRAE_KF) && defined(PERCEPTION_HAS_CV_PREDICTOR)
    try {
        const auto root=config_yaml::Read(path,{},"bevfusion_det_grae_kf_cv_predictor");
        config_yaml::Keys(root,{"schema_version","kind","detector","tracker","tools","predictor"});
        BEVFusionDetGRAEKFTrackerCVPredictorConfig config;
        auto status=LoadBEVFusionDetConfig(path,config.detector,"detector");if(!status.ok()) return status;
        status=LoadGRAEKFTrackerConfig(path,config.tracker,"tracker");if(!status.ok()) return status;
        config.tracker.object_classes=config.detector.model.classes;
        if(config.detector.device_id!=config.tracker.device_id || config.detector.ego_frame_id!=config.tracker.ego_frame_id)
            return {ErrorCode::InvalidConfig,"Detector/tracker device_id and ego_frame_id must match"};
        status=LoadCVPredictorConfig(path,config.predictor,"predictor");if(!status.ok()) return status;
        output=std::move(config);return {};
    } catch(const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"Composite config allocation failed"};}
      catch(const std::exception& e) {return {ErrorCode::InvalidConfig,path+": "+e.what()};}
#else
    (void)path;(void)output;
    return {ErrorCode::NotSupported,"Required composition backends are disabled"};
#endif
}
} // namespace perception
