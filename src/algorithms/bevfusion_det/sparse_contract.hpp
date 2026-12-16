#pragma once
#include "model_spec.hpp"
#include <array>
#include <cstddef>
#include <string>
#include <vector>
namespace perception::bevfusion_det {
struct SparseStage {
    std::string name;
    int input{},output{},bound{};
    bool subm{};
    std::array<int,3> input_shape{},output_shape{},kernel{},stride{},padding{},dilation{};
};
struct SparseContract {
    std::string input_name,output_name;
    std::array<int,3> input_shape{};
    std::vector<SparseStage> stages;
};
// Valid output positions for one input coordinate, in increasing kernel order.
struct SparseAxisSpan { int first{},count{}; };
struct SparseAxisLookup {
    std::array<int,6> parameters{};
    int step{1};
    bool initialized{false};
    std::vector<SparseAxisSpan> spans;
};
struct SparseCapacityWorkspace {
    std::vector<std::vector<std::array<int,3>>> coordinates;
    std::vector<std::uint64_t> occupied;
    // Immutable geometry cached per stage; no point-dependent state survives a call.
    std::vector<std::array<SparseAxisLookup,3>> axes;
};
// Model-load proof for VFE-produced (unique, in-grid, batch-zero) coordinates.
struct SparseCapacityCheck {
    std::string name;
    int bound{},safe_inputs{};
    std::array<int,3> output_shape{},steps{},offsets{};
    std::vector<SparseAxisSpan> spans;
    std::size_t bitmap_words{}; // Zero for a root SubM count-only check.
};
struct SparseCapacityPlan {
    bool cpu_fallback{false};
    std::vector<SparseCapacityCheck> checks; // In original ONNX order.
    std::size_t bitmap_words{};
};
SparseCapacityPlan BuildSparseCapacityPlan(const SparseContract&,int max_voxels);
SparseContract LoadSparseContract(const std::string&,const ModelSpec&);
void CheckSparseCapacity(const std::vector<std::int32_t>&,const SparseContract&,SparseCapacityWorkspace&);
} // namespace perception::bevfusion_det
