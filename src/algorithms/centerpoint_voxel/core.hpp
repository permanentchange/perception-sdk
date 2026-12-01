#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include <perception/centerpoint_voxel.hpp>

namespace perception::centerpoint {

// Private, model-specific types. No old deployment ABI is retained.
enum class TopKPolicy { HeatmapThenFilter, FilterThenTopK };
enum class NmsMetric { IoU, IntersectionOverMin, Circle };
struct Feature {
    std::string name;
    std::optional<float> fill;
};
struct Group {
    std::vector<int> labels; // model-global, not public class IDs
    float threshold{0.2f}; // IoU/IoMin ratio, or squared metres for Circle
    int pre_max{1000}, post_max{83};
};
struct Task {
    std::vector<int> labels;
    // reg, height, dim, rot, vel, hm. vel is empty only without velocity channels.
    std::array<std::string,6> tensors;
};
struct Model {
    std::string sparse_onnx, head_engine, head_input;
    std::vector<std::int64_t> head_input_shape; // only required for dynamic head input
    std::vector<Feature> features;
    std::array<float,6> range{}, post_range{};
    std::array<float,3> voxel{};
    std::array<int,3> sparse_shape{}; // Z,Y,X
    // p_ego = Rz(yaw) * p_model + translation. Tilt is NOT approximated here.
    std::array<float,4> model_to_ego{}; // x,y,z,yaw
    int max_points{300000}, max_voxels{80000}, max_points_per_voxel{20};
    int stride{8}, topk{500};
    float decode_threshold{0.1f}, final_threshold{0.3f};
    bool log_dimensions{true}, has_velocity{false}, physical_velocity{false};
    TopKPolicy topk_policy{TopKPolicy::HeatmapThenFilter};
    NmsMetric nms{NmsMetric::IoU};
    std::vector<std::string> model_labels;
    ClassTable public_classes;
    std::vector<std::optional<std::int32_t>> label_mapping;
    std::vector<float> class_thresholds;
    std::vector<Task> tasks;
    std::vector<Group> groups;
    std::optional<Box3D> self_box; // model frame
    float self_threshold{0};
};
struct FieldBinding {
    std::size_t offset{0};
    ScalarType type{ScalarType::Float32};
    float fill{0};
    bool constant{false};
};
struct InputPlan {
    std::vector<FieldBinding> fields;
    bool packed_float{false};
};
// Plain old data so the GPU candidate and host candidate carry identical attributes.
struct Candidate {
    float box[7]{};
    float score{-1};
    float vx{0}, vy{0};
    std::uint64_t ordinal{0};
    int label{-1};
    bool valid{false}, velocity_valid{false};
};
struct Head {
    int width{0}, height{0};
    std::array<std::vector<float>,6> values;
};

bool CheckedMultiply(std::size_t a, std::size_t b, std::size_t& result) noexcept;
std::size_t ScalarBytes(ScalarType type) noexcept;
Status ValidateModel(const Model& model);
Status ValidateCloud(const PointCloudView& cloud, const CenterPointVoxelConfig& config,
                     const Model& model, InputPlan& plan);
Status PackHost(const PointCloudView& cloud, const InputPlan& plan,
                const Model& model, std::vector<float>& packed);
Status LoadModel(const std::string& path, Model& model);
Status DecodeReference(const Model& model, const std::vector<Head>& heads,
                       std::vector<Candidate>& output);
Status Postprocess(const Model& model, std::vector<Candidate> candidates,
                   const FrameHeader& header, DetectionResult& output);
float Overlap(const Candidate& a, const Candidate& b, NmsMetric metric);
std::array<int,3> GridSize(const Model& model);
Status NormalizeHeadShape(const std::vector<std::int64_t>& expected,
                          const std::vector<std::int64_t>& sparse,
                          std::vector<std::int64_t>& normalized);

} // namespace perception::centerpoint
