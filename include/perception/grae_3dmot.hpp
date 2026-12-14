#pragma once

#include <perception/export.hpp>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>

#include <perception/tracker.hpp>

namespace perception {

// Keys are input class names; null values explicitly exclude a class.
using GRAEClassMapping = std::map<std::string, std::optional<std::string>>;

struct GRAETrackerConfig {
    std::string model_config_path;
    std::int32_t device_id{0};
    std::string ego_frame_id{"ego"};
    ClassTable object_classes;
    // Absent: exact-name matching. Present: cover every input class exactly once.
    std::optional<GRAEClassMapping> class_mapping{};
};

[[nodiscard]] PERCEPTION_API Status LoadGRAETrackerConfig(const std::string& yaml_path,
                                           GRAETrackerConfig& config);
[[nodiscard]] PERCEPTION_API Status CreateGRAETracker(const GRAETrackerConfig& config,
                                       std::unique_ptr<ITracker>& instance);

}  // namespace perception
