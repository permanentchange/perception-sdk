#pragma once
// Internal synchronous runtime. Same-instance calls must be serial.
#include <perception/status.hpp>
#include "contract.hpp"
#include <perception/grae_3dmot.hpp>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace perception::grae {
struct Tensor {
    std::vector<std::int64_t> shape;
    std::vector<float> values; // contiguous row-major FP32
};
struct SpatialInput {
    int n{0};
    Tensor coordinate_info, spatial_info, spatial_dist;
};
struct HistoryInput {
    int m{0};
    Tensor temporal_info, temporal_dist, tracked_feature;
};
struct TemporalInput {
    int n{0};
    Tensor instance_feature;
    HistoryInput history;
};
struct TemporalOutput { Tensor motion_feature, affinity_logits; };
struct Output {
    Tensor instance_feature, motion_feature, affinity_logits;
};
class Runtime {
public:
    static Status Create(const GRAEModelConfig& model, int device, std::unique_ptr<Runtime>& output);
    ~Runtime();
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;
    Limits limits() const noexcept;
    Status CheckHealth() const;
    Status Spatial(const SpatialInput&, Tensor& output);
    Status Temporal(const TemporalInput&, TemporalOutput& output);
    Status Cascade(const SpatialInput&, const HistoryInput&, Output& output);
private:
    Runtime();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace perception::grae
