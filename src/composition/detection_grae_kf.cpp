#include <perception/centerpoint_grae_kf_tracker.hpp>
#include <perception/bevfusion_det_grae_kf_tracker.hpp>
#include "profiling.hpp"
#include <exception>
#include <new>
#include <type_traits>
#include <utility>

namespace perception {
#if defined(PERCEPTION_HAS_GRAE_KF) && \
    (defined(PERCEPTION_HAS_CENTERPOINT_VOXEL) || defined(PERCEPTION_HAS_BEVFUSION_DET))
namespace {
bool SameHeader(const FrameHeader& a,const FrameHeader& b) noexcept {
    return a.timestamp_ns==b.timestamp_ns && a.sequence_id==b.sequence_id && a.frame_id==b.frame_id;
}
Status AtStage(Status status,const char* stage) {
    if (!status.ok()) {
        // Preserve the original error code even if diagnostic enrichment cannot allocate.
        try {status.message=std::string(stage)+": "+status.message;} catch (const std::bad_alloc&) {}
    }
    return status;
}

// Only the two fixed detector + GRAEKF compositions use this implementation.
// All algorithm operations cross public SDK interfaces; no backend internals.
template<class Detector> class DetectionGRAEKF {
public:
    DetectionGRAEKF(std::unique_ptr<Detector> detector,std::unique_ptr<ITracker> tracker)
        : detector_(std::move(detector)),tracker_(std::move(tracker)) {}

    template<class Infer> Status Run(const char* algorithm,const FrameContext& context,
                                     const FrameHeader* cloud_header,DetectionTrackingResult& output,
                                     Infer&& infer) {
        profiling::CompositionScope profile(algorithm);
        try {
            if (fatal_!=ErrorCode::Ok) return Unhealthy();
            if (cloud_header && !SameHeader(*cloud_header,context.header))
                return {ErrorCode::InvalidArgument,"CenterPoint cloud/context headers differ"};
            DetectionTrackingResult candidate;
            auto start=profile.BeginComponent();
            auto status=infer(*detector_,candidate.detection);
            profile.Capture("detector.",start);
            if (!status.ok()) {
                if (status.code==ErrorCode::InvalidState || status.code==ErrorCode::DeviceLost) fatal_=status.code;
                return AtStage(std::move(status),"detector.Infer");
            }
            if (!SameHeader(candidate.detection.header,context.header)) {
                fatal_=ErrorCode::InvalidState;
                return {fatal_,"detector.Infer: output header violates the detector contract; recreate composition"};
            }
            start=profile.BeginComponent();
            status=tracker_->Update(candidate.detection,context,candidate.tracking);
            profile.Capture("tracker.",start);
            if (!status.ok()) {
                if (status.code==ErrorCode::DeviceLost) fatal_=status.code;
                return AtStage(std::move(status),"tracker.Update");
            }
            // Tracker has committed. Everything after this point must be noexcept.
            static_assert(std::is_nothrow_move_assignable_v<DetectionTrackingResult>);
            output=std::move(candidate);
            profile.Success();
            return {};
        } catch (const std::bad_alloc&) {
            profile.Incomplete();
            return {ErrorCode::OutOfMemory,"Detection/GRAEKF composition allocation failed"};
        } catch (const std::exception& e) {
            profile.Incomplete();
            return {ErrorCode::InternalError,e.what()};
        }
    }
    Status Reset() {
        try {
            if (fatal_!=ErrorCode::Ok) return Unhealthy();
            auto status=tracker_->Reset();
            if (status.code==ErrorCode::DeviceLost) fatal_=status.code;
            return AtStage(std::move(status),"tracker.Reset");
        } catch (const std::bad_alloc&) {
            return {ErrorCode::OutOfMemory,"Detection/GRAEKF Reset allocation failed"};
        } catch (const std::exception& e) {
            return {ErrorCode::InternalError,e.what()};
        }
    }
    const ClassTable& object_classes() const noexcept {return detector_->object_classes();}
    const std::vector<std::int32_t>& supported_class_ids() const noexcept {return tracker_->supported_class_ids();}
    const Detector& detector() const noexcept {return *detector_;}
private:
    Status Unhealthy() const {return {fatal_,"Detection/GRAEKF composition is unhealthy; recreate it (DeviceLost requires host recovery)"};}
    std::unique_ptr<Detector> detector_;
    std::unique_ptr<ITracker> tracker_;
    ErrorCode fatal_{ErrorCode::Ok};
};

template<class Implementation,class Detector,class Config,class Interface,class Factory>
Status CreateComposition(const Config& config,std::unique_ptr<Interface>& output,Factory&& create_detector) {
    try {
        if (config.detector.device_id!=config.tracker.device_id ||
            config.detector.ego_frame_id!=config.tracker.ego_frame_id)
            return {ErrorCode::InvalidConfig,"Detector/GRAEKF device_id and ego_frame_id must match"};
        std::unique_ptr<Detector> detector;
        auto status=create_detector(config.detector,detector);
        if (!status.ok()) return AtStage(std::move(status),"Create detector");
        auto tracker_config=config.tracker;
        tracker_config.object_classes=detector->object_classes();
        std::unique_ptr<IGRAEKFTracker> tracker;
        status=CreateGRAEKFTracker(tracker_config,tracker);
        if (!status.ok()) return AtStage(std::move(status),"Create GRAEKF tracker");
        auto candidate=std::make_unique<Implementation>(std::move(detector),std::move(tracker));
        output=std::move(candidate);
        return {};
    } catch (const std::bad_alloc&) {
        return {ErrorCode::OutOfMemory,"Detection/GRAEKF composition creation allocation failed"};
    } catch (const std::exception& e) {
        return {ErrorCode::InternalError,e.what()};
    }
}

#ifdef PERCEPTION_HAS_CENTERPOINT_VOXEL
class CenterPointGRAEKFTracker final : public ICenterPointGRAEKFTracker {
public:
    CenterPointGRAEKFTracker(std::unique_ptr<ILidarDetector> detector,std::unique_ptr<ITracker> tracker)
        : composition_(std::move(detector),std::move(tracker)) {}
    Status Infer(const PointCloudView& cloud,const FrameContext& context,DetectionTrackingResult& result) override {
        return composition_.Run("CenterPointGRAEKFTracker",context,&cloud.header,result,
            [&](ILidarDetector& detector,DetectionResult& detection) {return detector.Infer(cloud,detection);});
    }
    Status Reset() override {return composition_.Reset();}
    const ClassTable& object_classes() const noexcept override {return composition_.object_classes();}
    const std::vector<std::int32_t>& supported_class_ids() const noexcept override {return composition_.supported_class_ids();}
private:
    DetectionGRAEKF<ILidarDetector> composition_;
};
#endif

#ifdef PERCEPTION_HAS_BEVFUSION_DET
class BEVFusionDetGRAEKFTracker final : public IBEVFusionDetGRAEKFTracker {
public:
    BEVFusionDetGRAEKFTracker(std::unique_ptr<IBEVFusionDet> detector,std::unique_ptr<ITracker> tracker)
        : composition_(std::move(detector),std::move(tracker)) {}
    Status Infer(const FrameBundle& frame,DetectionTrackingResult& result) override {
        return composition_.Run("BEVFusionDetGRAEKFTracker",frame.context,nullptr,result,
            [&](IBEVFusionDet& detector,DetectionResult& detection) {return detector.Infer(frame,detection);});
    }
    Status Reset() override {return composition_.Reset();}
    const ClassTable& object_classes() const noexcept override {return composition_.object_classes();}
    const std::vector<std::int32_t>& supported_class_ids() const noexcept override {return composition_.supported_class_ids();}
    const std::vector<std::string>& required_camera_ids() const noexcept override {return composition_.detector().required_camera_ids();}
private:
    DetectionGRAEKF<IBEVFusionDet> composition_;
};
#endif
} // namespace
#endif

Status CreateCenterPointGRAEKFTracker(const CenterPointGRAEKFTrackerConfig& config,
                                   std::unique_ptr<ICenterPointGRAEKFTracker>& output) {
#if defined(PERCEPTION_HAS_CENTERPOINT_VOXEL) && defined(PERCEPTION_HAS_GRAE_KF)
    return CreateComposition<CenterPointGRAEKFTracker,ILidarDetector>(config,output,CreateCenterPointVoxel);
#else
    (void)config;(void)output;
    return {ErrorCode::NotSupported,"CenterPointGRAEKFTracker requires real CenterPointVoxel and GRAEKFTracker backends"};
#endif
}
Status CreateBEVFusionDetGRAEKFTracker(const BEVFusionDetGRAEKFTrackerConfig& config,
                                   std::unique_ptr<IBEVFusionDetGRAEKFTracker>& output) {
#if defined(PERCEPTION_HAS_BEVFUSION_DET) && defined(PERCEPTION_HAS_GRAE_KF)
    return CreateComposition<BEVFusionDetGRAEKFTracker,IBEVFusionDet>(config,output,CreateBEVFusionDet);
#else
    (void)config;(void)output;
    return {ErrorCode::NotSupported,"BEVFusionDetGRAEKFTracker requires real BEVFusionDet and GRAEKFTracker backends"};
#endif
}
} // namespace perception
