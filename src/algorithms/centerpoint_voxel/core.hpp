#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include <perception/centerpoint_voxel.hpp>

namespace perception::centerpoint {

using TopKPolicy = ::perception::CenterPointVoxelTopKPolicy;
using NmsMetric = ::perception::CenterPointVoxelNmsMetric;
using Feature = ::perception::CenterPointVoxelFeature;
using Group = ::perception::CenterPointVoxelNmsGroup;
using Task = ::perception::CenterPointVoxelTask;
using Model = ::perception::CenterPointVoxelModelConfig;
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
