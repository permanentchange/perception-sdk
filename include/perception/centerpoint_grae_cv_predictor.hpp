#pragma once

#include <perception/centerpoint_grae_tracker.hpp>
#include <perception/cv_predictor.hpp>
#include <perception/grae_3dmot.hpp>

namespace perception {

struct CenterPointGRAETrackerCVPredictorConfig {
    CenterPointVoxelConfig detector;
    // object_classes is bound from the detector; class_mapping is preserved.
    // device_id and ego_frame_id must match detector configuration.
    GRAETrackerConfig tracker;
    CVPredictorConfig predictor;
};

// Stateful CenterPointVoxel detection followed by GRAE tracking and CV prediction. Serial use only.
class PERCEPTION_API ICenterPointGRAETrackerCVPredictor {
public:
    virtual ~ICenterPointGRAETrackerCVPredictor() = default;
    // Cloud/context headers must match. Context requires a valid EgoPose.
    // Inputs are borrowed until synchronous return. Failure preserves result.
    [[nodiscard]] virtual Status Infer(const PointCloudView&, const FrameContext&,
                                       DetectionTrackingPredictionResult&) = 0;
    // Starts a new tracking lifetime; does not repair an invalid detector/runtime.
    [[nodiscard]] virtual Status Reset() = 0;
    [[nodiscard]] virtual const ClassTable& object_classes() const noexcept = 0;
    [[nodiscard]] virtual const std::vector<std::int32_t>& supported_class_ids() const noexcept = 0;
protected:
    ICenterPointGRAETrackerCVPredictor() = default;
    ICenterPointGRAETrackerCVPredictor(const ICenterPointGRAETrackerCVPredictor&) = delete;
    ICenterPointGRAETrackerCVPredictor& operator=(const ICenterPointGRAETrackerCVPredictor&) = delete;
};

// Success replaces instance; failure preserves it. No fallback for missing backends.
[[nodiscard]] PERCEPTION_API Status CreateCenterPointGRAETrackerCVPredictor(
    const CenterPointGRAETrackerCVPredictorConfig&, std::unique_ptr<ICenterPointGRAETrackerCVPredictor>&);

// Single-file configuration; no model/tracker/predictor config references.
[[nodiscard]] PERCEPTION_API Status LoadCenterPointGRAETrackerCVPredictorConfig(const std::string&, CenterPointGRAETrackerCVPredictorConfig&);

} // namespace perception
