#pragma once

#include <perception/bevfusion_det_grae_kf_tracker.hpp>
#include <perception/cv_predictor.hpp>
#include <perception/grae_kf.hpp>

namespace perception {

struct BEVFusionDetGRAEKFTrackerCVPredictorConfig {
    BEVFusionDetConfig detector;
    // object_classes is bound from the detector; class_mapping is preserved.
    // device_id and ego_frame_id must match detector configuration.
    GRAEKFTrackerConfig tracker;
    CVPredictorConfig predictor;
};

// Stateful BEVFusionDet detection followed by GRAEKF tracking and CV prediction. Serial use only.
class PERCEPTION_API IBEVFusionDetGRAEKFTrackerCVPredictor {
public:
    virtual ~IBEVFusionDetGRAEKFTrackerCVPredictor() = default;
    // Context requires a valid EgoPose. Inputs are borrowed until synchronous
    // return; both outputs are owned and failure preserves the entire result.
    [[nodiscard]] virtual Status Infer(const FrameBundle&, DetectionTrackingPredictionResult&) = 0;
    // Starts a new tracking lifetime; does not repair an invalid detector/runtime.
    [[nodiscard]] virtual Status Reset() = 0;
    [[nodiscard]] virtual const ClassTable& object_classes() const noexcept = 0;
    [[nodiscard]] virtual const std::vector<std::int32_t>& supported_class_ids() const noexcept = 0;
    [[nodiscard]] virtual const std::vector<std::string>& required_camera_ids() const noexcept = 0;
protected:
    IBEVFusionDetGRAEKFTrackerCVPredictor() = default;
    IBEVFusionDetGRAEKFTrackerCVPredictor(const IBEVFusionDetGRAEKFTrackerCVPredictor&) = delete;
    IBEVFusionDetGRAEKFTrackerCVPredictor& operator=(const IBEVFusionDetGRAEKFTrackerCVPredictor&) = delete;
};

// Success replaces instance; failure preserves it. No fallback for missing backends.
[[nodiscard]] PERCEPTION_API Status CreateBEVFusionDetGRAEKFTrackerCVPredictor(
    const BEVFusionDetGRAEKFTrackerCVPredictorConfig&, std::unique_ptr<IBEVFusionDetGRAEKFTrackerCVPredictor>&);

// Single-file configuration; no model/tracker/predictor config references.
[[nodiscard]] PERCEPTION_API Status LoadBEVFusionDetGRAEKFTrackerCVPredictorConfig(const std::string&, BEVFusionDetGRAEKFTrackerCVPredictorConfig&);

} // namespace perception
