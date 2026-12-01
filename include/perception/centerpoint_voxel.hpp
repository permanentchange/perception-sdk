#pragma once

#include <perception/export.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <perception/lidar_detector.hpp>

namespace perception {

struct CenterPointVoxelConfig {
    std::string model_config_path;
    std::int32_t device_id{0};
    std::string ego_frame_id{"ego"};
    // Optional final output score override, after NMS; model geometry is immutable.
    std::optional<float> score_threshold;
};

// Reads deployment YAML; paths are resolved relative to its location.
[[nodiscard]] PERCEPTION_API Status LoadCenterPointVoxelConfig(const std::string& yaml_path,
                                               CenterPointVoxelConfig& config);
// Success replaces instance; failures leave the old instance unchanged.
[[nodiscard]] PERCEPTION_API Status CreateCenterPointVoxel(const CenterPointVoxelConfig& config,
                                           std::unique_ptr<ILidarDetector>& instance);

}  // namespace perception
