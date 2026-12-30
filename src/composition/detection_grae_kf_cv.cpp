#include <perception/centerpoint_grae_kf_cv_predictor.hpp>
#include <perception/bevfusion_det_grae_kf_cv_predictor.hpp>
#include "profiling.hpp"
#include <type_traits>
#include <new>
#include <utility>

namespace perception {
#if defined(PERCEPTION_HAS_CV_PREDICTOR) && defined(PERCEPTION_HAS_GRAE_KF) && \
    (defined(PERCEPTION_HAS_CENTERPOINT_VOXEL) || defined(PERCEPTION_HAS_BEVFUSION_DET))
namespace {
// Fixed compositions only. The child algorithms are accessed through public APIs.
template<class Tracker> class TrackingCV {
public:
    TrackingCV(std::unique_ptr<Tracker> tracker,std::unique_ptr<ICVPredictor> predictor,std::size_t capacity)
        : tracker_(std::move(tracker)),predictor_(std::move(predictor)),capacity_(capacity) {}
    template<class Infer> Status Run(const char* name,const FrameHeader& header,
                                    DetectionTrackingPredictionResult& output,Infer&& infer) {
        profiling::CompositionScope profile(name);
        bool committed=false;
        try {
            if (invalid_) return {ErrorCode::InvalidState,"Prediction composition requires Reset/recreation"};
            DetectionTrackingPredictionResult candidate;
            auto status=predictor_->PrepareOutput(header,capacity_,candidate.prediction);
            if (!status.ok()) return status;
            DetectionTrackingResult tracking;
            auto start=profile.BeginComponent();
            status=infer(*tracker_,tracking);
            profile.Capture("",start); // preserve the child's detector./tracker. ownership
            if (!status.ok()) return status;
            committed=true;
            const auto& h=tracking.tracking.header;
            if (h.timestamp_ns!=header.timestamp_ns || h.sequence_id!=header.sequence_id || h.frame_id!=header.frame_id ||
                tracking.tracking.objects.size()>capacity_) {
                invalid_=true;
                return {ErrorCode::InvalidState,"Tracking output violates prepared prediction bounds; Reset/recreate"};
            }
            start=profile.BeginComponent();
            status=predictor_->Predict(tracking.tracking,candidate.prediction);
            profile.Capture("predictor.",start);
            if (!status.ok()) {
                invalid_=true;
                return {ErrorCode::InvalidState,"CV child contract failed after tracking commit; Reset/recreate"};
            }
            static_assert(std::is_nothrow_move_assignable_v<DetectionTrackingPredictionResult>);
            candidate.detection=std::move(tracking.detection);
            candidate.tracking=std::move(tracking.tracking);
            output=std::move(candidate);profile.Success();return {};
        } catch (const std::bad_alloc&) {
            if (committed) {invalid_=true;return {ErrorCode::InvalidState,"Unexpected allocation after tracking commit; Reset/recreate"};}
            return {ErrorCode::OutOfMemory,"Prediction composition allocation failed"};
        } catch (const std::exception& e) {
            if (committed) {invalid_=true;return {ErrorCode::InvalidState,"Unexpected exception after tracking commit; Reset/recreate"};}
            return {ErrorCode::InternalError,e.what()};
        }
    }
    Status Reset() {auto status=tracker_->Reset();if (status.ok()) invalid_=false;return status;}
    const Tracker& tracker() const noexcept {return *tracker_;}
private:
    std::unique_ptr<Tracker> tracker_;
    std::unique_ptr<ICVPredictor> predictor_;
    std::size_t capacity_;
    bool invalid_{false};
};
#ifdef PERCEPTION_HAS_CENTERPOINT_VOXEL
class CenterPointGRAEKFTrackerCVPredictor final : public ICenterPointGRAEKFTrackerCVPredictor {
public:
    CenterPointGRAEKFTrackerCVPredictor(std::unique_ptr<ICenterPointGRAEKFTracker> tracker,std::unique_ptr<ICVPredictor> predictor,std::size_t capacity)
        : composition_(std::move(tracker),std::move(predictor),capacity) {}
    Status Infer(const PointCloudView& cloud,const FrameContext& context,DetectionTrackingPredictionResult& result) override {
        return composition_.Run("CenterPointGRAEKFTrackerCVPredictor",context.header,result,
            [&](ICenterPointGRAEKFTracker& tracker,DetectionTrackingResult& output) {return tracker.Infer(cloud,context,output);});
    }
    Status Reset() override {return composition_.Reset();}
    const ClassTable& object_classes() const noexcept override {return composition_.tracker().object_classes();}
    const std::vector<std::int32_t>& supported_class_ids() const noexcept override {return composition_.tracker().supported_class_ids();}
private:
    TrackingCV<ICenterPointGRAEKFTracker> composition_;
};
#endif
#ifdef PERCEPTION_HAS_BEVFUSION_DET
class BEVFusionDetGRAEKFTrackerCVPredictor final : public IBEVFusionDetGRAEKFTrackerCVPredictor {
public:
    BEVFusionDetGRAEKFTrackerCVPredictor(std::unique_ptr<IBEVFusionDetGRAEKFTracker> tracker,std::unique_ptr<ICVPredictor> predictor,std::size_t capacity)
        : composition_(std::move(tracker),std::move(predictor),capacity) {}
    Status Infer(const FrameBundle& frame,DetectionTrackingPredictionResult& result) override {
        return composition_.Run("BEVFusionDetGRAEKFTrackerCVPredictor",frame.context.header,result,
            [&](IBEVFusionDetGRAEKFTracker& tracker,DetectionTrackingResult& output) {return tracker.Infer(frame,output);});
    }
    Status Reset() override {return composition_.Reset();}
    const ClassTable& object_classes() const noexcept override {return composition_.tracker().object_classes();}
    const std::vector<std::int32_t>& supported_class_ids() const noexcept override {return composition_.tracker().supported_class_ids();}
    const std::vector<std::string>& required_camera_ids() const noexcept override {return composition_.tracker().required_camera_ids();}
private:
    TrackingCV<IBEVFusionDetGRAEKFTracker> composition_;
};
#endif
} // namespace
#endif
Status CreateCenterPointGRAEKFTrackerCVPredictor(const CenterPointGRAEKFTrackerCVPredictorConfig& config,std::unique_ptr<ICenterPointGRAEKFTrackerCVPredictor>& output) {
#if defined(PERCEPTION_HAS_CENTERPOINT_VOXEL) && defined(PERCEPTION_HAS_GRAE_KF) && defined(PERCEPTION_HAS_CV_PREDICTOR)
    try {
        std::unique_ptr<ICVPredictor> predictor;
        auto status=CreateCVPredictor(config.predictor,predictor);if (!status.ok()) return status;
        std::unique_ptr<ICenterPointGRAEKFTracker> tracker;
        status=CreateCenterPointGRAEKFTracker({config.detector,config.tracker},tracker);
        if (!status.ok()) return status;
        auto candidate=std::make_unique<CenterPointGRAEKFTrackerCVPredictor>(std::move(tracker),std::move(predictor),
            static_cast<std::size_t>(config.tracker.model.m.max));
        output=std::move(candidate);return {};
    } catch (const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"Prediction composition creation failed"};}
      catch (const std::exception& e) {return {ErrorCode::InternalError,e.what()};}
#else
    (void)config;(void)output;
    return {ErrorCode::NotSupported,"CenterPointGRAEKFTrackerCVPredictor requires its real detector, GRAEKFTracker and CVPredictor"};
#endif
}
Status CreateBEVFusionDetGRAEKFTrackerCVPredictor(const BEVFusionDetGRAEKFTrackerCVPredictorConfig& config,std::unique_ptr<IBEVFusionDetGRAEKFTrackerCVPredictor>& output) {
#if defined(PERCEPTION_HAS_BEVFUSION_DET) && defined(PERCEPTION_HAS_GRAE_KF) && defined(PERCEPTION_HAS_CV_PREDICTOR)
    try {
        std::unique_ptr<ICVPredictor> predictor;
        auto status=CreateCVPredictor(config.predictor,predictor);if (!status.ok()) return status;
        std::unique_ptr<IBEVFusionDetGRAEKFTracker> tracker;
        status=CreateBEVFusionDetGRAEKFTracker({config.detector,config.tracker},tracker);
        if (!status.ok()) return status;
        auto candidate=std::make_unique<BEVFusionDetGRAEKFTrackerCVPredictor>(std::move(tracker),std::move(predictor),
            static_cast<std::size_t>(config.tracker.model.m.max));
        output=std::move(candidate);return {};
    } catch (const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"Prediction composition creation failed"};}
      catch (const std::exception& e) {return {ErrorCode::InternalError,e.what()};}
#else
    (void)config;(void)output;
    return {ErrorCode::NotSupported,"BEVFusionDetGRAEKFTrackerCVPredictor requires its real detector, GRAEKFTracker and CVPredictor"};
#endif
}
} // namespace perception
