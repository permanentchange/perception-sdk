#pragma once
#include "ops.hpp"
#include "sparse_contract.hpp"
namespace perception::bevfusion_det {
struct Model {
    ModelSpec spec;
    SparseContract sparse_contract;
    std::map<std::string,BEVFusionDetGraphConfig> graphs;
    ClassTable classes;
    std::vector<std::string> slots;
    std::map<std::string,std::string> files;
    std::map<std::string,std::string> query_inputs;
};
Model LoadModel(const std::string&);
Model LoadModel(const BEVFusionDetModelConfig&);
BEVFusionDetConfig ReadConfig(const std::string&,const std::string& section={});
void ValidateConfig(const BEVFusionDetConfig&,const Model&);
}
