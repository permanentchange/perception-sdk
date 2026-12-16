#pragma once
#include "model_spec.hpp"
#include <array>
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
SparseContract LoadSparseContract(const std::string&,const ModelSpec&);
void CheckSparseCapacity(const std::vector<std::int32_t>&,const SparseContract&,SparseCapacityWorkspace&);
} // namespace perception::bevfusion_det
