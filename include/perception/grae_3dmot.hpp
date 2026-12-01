#pragma once

#include <perception/export.hpp>

#include <cstdint>
#include <memory>
#include <string>

#include <perception/tracker.hpp>

namespace perception {

struct GRAETrackerConfig {
    std::string model_config_path;
    std::int32_t device_id{0};
    std::string ego_frame_id{"ego"};
    ClassTable object_classes;
};

[[nodiscard]] PERCEPTION_API Status LoadGRAETrackerConfig(const std::string& yaml_path,
                                           GRAETrackerConfig& config);
[[nodiscard]] PERCEPTION_API Status CreateGRAETracker(const GRAETrackerConfig& config,
                                       std::unique_ptr<ITracker>& instance);

}  // namespace perception
