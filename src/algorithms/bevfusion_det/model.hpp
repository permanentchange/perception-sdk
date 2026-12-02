#pragma once
#include "ops.hpp"
#include <yaml-cpp/yaml.h>
namespace perception::bevfusion_det {
struct Model {
    YAML::Node manifest;
    std::filesystem::path root;
    ClassTable classes;
    std::vector<std::string> slots;
    std::map<std::string,std::string> files;
    std::map<std::string,std::string> query_inputs;
};
Model LoadModel(const std::string&);
BEVFusionDetConfig ReadConfig(const std::string&);
void ValidateConfig(const BEVFusionDetConfig&,const Model&);
}
