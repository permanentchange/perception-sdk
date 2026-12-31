#pragma once

#include <perception/export.hpp>

#include <array>
#include <vector>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <perception/lidar_detector.hpp>

namespace perception {

// Owning, algorithm-specific model and decoding contract. No vendor dependencies.
enum class CenterPointVoxelTopKPolicy { HeatmapThenFilter, FilterThenTopK };
enum class CenterPointVoxelNmsMetric { IoU, IntersectionOverMin, Circle };
struct CenterPointVoxelFeature {
    std::string name;
    std::optional<float> fill;
};
struct CenterPointVoxelNmsGroup {
    std::vector<int> labels; // model-global, not public class IDs
    float threshold{0.2f}; // IoU/IoMin ratio, or squared metres for Circle
    int pre_max{1000}, post_max{83};
};
struct CenterPointVoxelTask {
    std::vector<int> labels;
    // reg, height, dim, rot, vel, hm. vel is empty only without velocity channels.
    std::array<std::string,6> tensors;
};
struct CenterPointVoxelModelConfig {
    std::string sparse_onnx, head_engine, head_input;
    std::vector<std::int64_t> head_input_shape; // only required for dynamic head input
    std::vector<CenterPointVoxelFeature> features;
    std::array<float,6> range{}, post_range{};
    std::array<float,3> voxel{};
    std::array<int,3> sparse_shape{}; // Z,Y,X
    // p_ego = Rz(yaw) * p_model + translation. Tilt is NOT approximated here.
    std::array<float,4> model_to_ego{}; // x,y,z,yaw
    int max_points{300000}, max_voxels{80000}, max_points_per_voxel{20};
    int stride{8}, topk{500};
    float decode_threshold{0.1f}, final_threshold{0.3f};
    bool log_dimensions{true}, has_velocity{false}, physical_velocity{false};
    CenterPointVoxelTopKPolicy topk_policy{CenterPointVoxelTopKPolicy::HeatmapThenFilter};
    CenterPointVoxelNmsMetric nms{CenterPointVoxelNmsMetric::IoU};
    std::vector<std::string> model_labels;
    ClassTable public_classes;
    std::vector<std::optional<std::int32_t>> label_mapping;
    std::vector<float> class_thresholds;
    std::vector<CenterPointVoxelTask> tasks;
    std::vector<CenterPointVoxelNmsGroup> groups;
    std::optional<Box3D> self_box; // model frame
    float self_threshold{0};
};

struct CenterPointVoxelConfig {
    CenterPointVoxelModelConfig model;
    std::int32_t device_id{0};
    std::string ego_frame_id{"ego"};
    // Optional final output score override, after NMS; model geometry is immutable.
    std::optional<float> score_threshold;
};

// Reads schema-2 single-file configuration; assets resolve against its directory.
[[nodiscard]] PERCEPTION_API Status LoadCenterPointVoxelConfig(const std::string& yaml_path,
                                               CenterPointVoxelConfig& config);
[[nodiscard]] PERCEPTION_API Status LoadCenterPointVoxelConfig(const std::string& yaml_path,
                                               CenterPointVoxelConfig& config, const std::string& section);
// Success replaces instance; failures leave the old instance unchanged.
[[nodiscard]] PERCEPTION_API Status CreateCenterPointVoxel(const CenterPointVoxelConfig& config,
                                           std::unique_ptr<ILidarDetector>& instance);

}  // namespace perception
