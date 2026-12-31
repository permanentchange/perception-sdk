#pragma once

#include <perception/centerpoint_voxel.hpp>
#include <perception/grae_3dmot.hpp>

namespace perception {

struct CenterPointGRAETrackerConfig {
    CenterPointVoxelConfig detector;
    // object_classes is bound from the detector; class_mapping is preserved.
    // device_id and ego_frame_id must match detector configuration.
    GRAETrackerConfig tracker;
};

// Stateful CenterPointVoxel detection followed by GRAE tracking. Serial use only.
class PERCEPTION_API ICenterPointGRAETracker {
public:
    virtual ~ICenterPointGRAETracker() = default;
    // Cloud/context headers must match. Context requires a valid EgoPose.
    // Inputs are borrowed until synchronous return. Failure preserves result.
    [[nodiscard]] virtual Status Infer(const PointCloudView&, const FrameContext&,
                                       DetectionTrackingResult&) = 0;
    // Starts a new tracking lifetime; does not repair an invalid detector/runtime.
    [[nodiscard]] virtual Status Reset() = 0;
    [[nodiscard]] virtual const ClassTable& object_classes() const noexcept = 0;
    [[nodiscard]] virtual const std::vector<std::int32_t>& supported_class_ids() const noexcept = 0;
protected:
    ICenterPointGRAETracker() = default;
    ICenterPointGRAETracker(const ICenterPointGRAETracker&) = delete;
    ICenterPointGRAETracker& operator=(const ICenterPointGRAETracker&) = delete;
};

// Success replaces instance; failure preserves it. No fallback for missing backends.
[[nodiscard]] PERCEPTION_API Status CreateCenterPointGRAETracker(
    const CenterPointGRAETrackerConfig&, std::unique_ptr<ICenterPointGRAETracker>&);

// Single-file configuration; no model/tracker/predictor config references.
[[nodiscard]] PERCEPTION_API Status LoadCenterPointGRAETrackerConfig(const std::string&, CenterPointGRAETrackerConfig&);

} // namespace perception
