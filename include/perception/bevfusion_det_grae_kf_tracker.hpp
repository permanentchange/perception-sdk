#pragma once

#include <perception/bevfusion_det.hpp>
#include <perception/grae_kf.hpp>

namespace perception {

struct BEVFusionDetGRAEKFTrackerConfig {
    BEVFusionDetConfig detector;
    // object_classes is bound from the detector; class_mapping is preserved.
    // device_id and ego_frame_id must match detector configuration.
    GRAEKFTrackerConfig tracker;
};

// Stateful BEVFusionDet detection followed by GRAEKF tracking. Serial use only.
class PERCEPTION_API IBEVFusionDetGRAEKFTracker {
public:
    virtual ~IBEVFusionDetGRAEKFTracker() = default;
    // Context requires a valid EgoPose. Inputs are borrowed until synchronous
    // return; both outputs are owned and failure preserves the entire result.
    [[nodiscard]] virtual Status Infer(const FrameBundle&, DetectionTrackingResult&) = 0;
    // Starts a new tracking lifetime; does not repair an invalid detector/runtime.
    [[nodiscard]] virtual Status Reset() = 0;
    [[nodiscard]] virtual const ClassTable& object_classes() const noexcept = 0;
    [[nodiscard]] virtual const std::vector<std::int32_t>& supported_class_ids() const noexcept = 0;
    [[nodiscard]] virtual const std::vector<std::string>& required_camera_ids() const noexcept = 0;
protected:
    IBEVFusionDetGRAEKFTracker() = default;
    IBEVFusionDetGRAEKFTracker(const IBEVFusionDetGRAEKFTracker&) = delete;
    IBEVFusionDetGRAEKFTracker& operator=(const IBEVFusionDetGRAEKFTracker&) = delete;
};

// Success replaces instance; failure preserves it. No fallback for missing backends.
[[nodiscard]] PERCEPTION_API Status CreateBEVFusionDetGRAEKFTracker(
    const BEVFusionDetGRAEKFTrackerConfig&, std::unique_ptr<IBEVFusionDetGRAEKFTracker>&);

// Single-file configuration; no model/tracker/predictor config references.
[[nodiscard]] PERCEPTION_API Status LoadBEVFusionDetGRAEKFTrackerConfig(const std::string&, BEVFusionDetGRAEKFTrackerConfig&);

} // namespace perception
