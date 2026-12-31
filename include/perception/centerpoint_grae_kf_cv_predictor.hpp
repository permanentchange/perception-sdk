#pragma once

#include <perception/centerpoint_grae_kf_tracker.hpp>
#include <perception/cv_predictor.hpp>
#include <perception/grae_kf.hpp>

namespace perception {

struct CenterPointGRAEKFTrackerCVPredictorConfig {
    CenterPointVoxelConfig detector;
    // object_classes is bound from the detector; class_mapping is preserved.
    // device_id and ego_frame_id must match detector configuration.
    GRAEKFTrackerConfig tracker;
    CVPredictorConfig predictor;
};

// Stateful CenterPointVoxel detection followed by GRAEKF tracking and CV prediction. Serial use only.
class PERCEPTION_API ICenterPointGRAEKFTrackerCVPredictor {
public:
    virtual ~ICenterPointGRAEKFTrackerCVPredictor() = default;
    // Cloud/context headers must match. Context requires a valid EgoPose.
    // Inputs are borrowed until synchronous return. Failure preserves result.
    [[nodiscard]] virtual Status Infer(const PointCloudView&, const FrameContext&,
                                       DetectionTrackingPredictionResult&) = 0;
    // Starts a new tracking lifetime; does not repair an invalid detector/runtime.
    [[nodiscard]] virtual Status Reset() = 0;
    [[nodiscard]] virtual const ClassTable& object_classes() const noexcept = 0;
    [[nodiscard]] virtual const std::vector<std::int32_t>& supported_class_ids() const noexcept = 0;
protected:
    ICenterPointGRAEKFTrackerCVPredictor() = default;
    ICenterPointGRAEKFTrackerCVPredictor(const ICenterPointGRAEKFTrackerCVPredictor&) = delete;
    ICenterPointGRAEKFTrackerCVPredictor& operator=(const ICenterPointGRAEKFTrackerCVPredictor&) = delete;
};

// Success replaces instance; failure preserves it. No fallback for missing backends.
[[nodiscard]] PERCEPTION_API Status CreateCenterPointGRAEKFTrackerCVPredictor(
    const CenterPointGRAEKFTrackerCVPredictorConfig&, std::unique_ptr<ICenterPointGRAEKFTrackerCVPredictor>&);

// Single-file configuration; no model/tracker/predictor config references.
[[nodiscard]] PERCEPTION_API Status LoadCenterPointGRAEKFTrackerCVPredictorConfig(const std::string&, CenterPointGRAEKFTrackerCVPredictorConfig&);

} // namespace perception
