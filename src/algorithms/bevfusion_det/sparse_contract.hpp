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
struct SparseCapacityWorkspace {
    std::vector<std::vector<std::array<int,3>>> coordinates;
    std::vector<std::uint64_t> occupied;
};
SparseContract LoadSparseContract(const std::string&,const ModelSpec&);
void CheckSparseCapacity(const std::vector<std::int32_t>&,const SparseContract&,SparseCapacityWorkspace&);
} // namespace perception::bevfusion_det
