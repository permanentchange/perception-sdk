#pragma once
#include "ops.hpp"
#include <yaml-cpp/yaml.h>
namespace perception::bf1111 {
struct Model {
    YAML::Node manifest;
    std::filesystem::path root;
    ClassTable classes;
    std::vector<std::string> slots;
    std::map<std::string,std::string> files;
};
Model LoadModel(const std::string&);
BEVFusionDetConfig ReadConfig(const std::string&);
void ValidateConfig(const BEVFusionDetConfig&,const Model&);
}
