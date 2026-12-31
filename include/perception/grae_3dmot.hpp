#pragma once

#include <perception/export.hpp>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <perception/tracker.hpp>

namespace perception {

// Keys are input class names; null values explicitly exclude a class.
using GRAEClassMapping = std::map<std::string, std::optional<std::string>>;

struct GRAEOptimizationProfile {
    std::int32_t min{1}, opt{1}, max{1};
};

struct GRAEModelConfig {
    // YAML loader resolves these against the deployment directory. Typed C++
    // configurations resolve relative paths against the process working directory.
    std::string spatial_engine_path, temporal_engine_path;
    // N: filtered detections; M: retained history. Must match actual Engine profiles.
    GRAEOptimizationProfile n{1, 64, 128}, m{1, 48, 256};
    // Fixed model contract, not algorithm tuning parameters.
    std::int32_t feature_dimension{128};
    std::vector<std::string> classes{
        "car", "pedestrian", "bicycle", "bus", "motorcycle", "trailer", "truck"};
};

struct GRAEHistoryConfig {
    // Output snapshots in [current time - duration, current time). Zero disables.
    // Independent of association state and track deletion rules.
    double duration_sec{6.0};
};

struct GRAEAssociationConfig {
    // Scores strictly above the threshold are associated first. All ratios and
    // cost limits are finite in [0,1]; larger cost limits are more permissive.
    float high_score_threshold{0.24f};
    double high_score_cost_limit{0.9}, low_score_cost_limit{0.8};
    // Affinity = weight*sigmoid(logit) + (1-weight)*exp(-distance/scale).
    // The distance scale is finite, positive, and measured in metres.
    double neural_affinity_weight{0.5}, distance_scale_m{1.0};
};

struct GRAELifecycleConfig {
    // Only unmatched detections strictly above this score create a new track.
    float new_track_score_threshold{0.12f};
    // Retain this many consecutive misses; the following miss deletes the track.
    // 0 <= prediction_output_frames <= max_missed_frames <= INT32_MAX-1.
    // Predicted objects are output only when supported detections are nonempty.
    std::int32_t max_missed_frames{11}, prediction_output_frames{1};
    float predicted_score_scale{0.1f};
};

struct GRAETrackerConfig {
    GRAEModelConfig model;
    std::int32_t device_id{0};
    std::string ego_frame_id{"ego"};
    ClassTable object_classes;
    // Absent: exact-name matching. Present: cover every input class exactly once.
    std::optional<GRAEClassMapping> class_mapping{};
    GRAEHistoryConfig history;
    GRAEAssociationConfig association;
    GRAELifecycleConfig lifecycle;
};

[[nodiscard]] PERCEPTION_API Status LoadGRAETrackerConfig(const std::string& yaml_path,
                                           GRAETrackerConfig& config);
[[nodiscard]] PERCEPTION_API Status CreateGRAETracker(const GRAETrackerConfig& config,
                                       std::unique_ptr<ITracker>& instance);

[[nodiscard]] PERCEPTION_API Status LoadGRAETrackerConfig(const std::string&, GRAETrackerConfig&, const std::string& section);
}  // namespace perception
