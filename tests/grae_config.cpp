#include "algorithms/grae_3dmot/config.hpp"
#include "algorithms/grae_3dmot/geometry.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>

namespace {
namespace fs = std::filesystem;
void Expect(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void Write(const fs::path& path, const std::string& value) { std::ofstream f(path); f << value; Expect(bool(f),"write failed"); }
struct Temp {
    fs::path path;
    Temp() {
        path = fs::temp_directory_path() / ("perception-grae-config-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        Expect(fs::create_directory(path),"cannot create temp directory");
    }
    ~Temp() { std::error_code ec; fs::remove_all(path,ec); }
};
std::string Changed(std::string text, const std::string& before, const std::string& after) {
    const auto pos = text.find(before); Expect(pos != std::string::npos,"fixture replacement missing");
    text.replace(pos,before.size(),after); return text;
}
} // namespace
int main(int argc, char** argv) {
    using namespace perception;
    try {
        Expect(argc == 2,"expected model example path");
        Temp temp;
        fs::create_directory(temp.path / "assets");
        // Nonempty dummy files only test config validation, never engine inference.
        Write(temp.path/"assets/grae_spatial.engine","config-only");
        Write(temp.path/"assets/grae_temporal.engine","config-only");
        std::ifstream in(argv[1]); std::ostringstream contents; contents << in.rdbuf();
        const auto model_text = contents.str();
        const auto model_file = temp.path/"model.yaml", deploy_file = temp.path/"deployment.yaml";
        Write(model_file,model_text);
        grae::Model model;
        Expect(grae::LoadModel(model_file.string(),model).ok(),"model load failed");
        Expect(model.spatial_engine == (temp.path/"assets/grae_spatial.engine").string() && model.n.max == 128 && model.m.opt == 48,"relative model path/profile wrong");
        const std::string deployment = "model_config: model.yaml\ndevice_id: 1\nego_frame_id: ego\nobject_classes:\n  - {id: -2147483648, name: car}\n  - {id: 12, name: pedestrian}\n";
        Write(deploy_file,deployment);
        GRAETrackerConfig config;
        Expect(LoadGRAETrackerConfig(deploy_file.string(),config).ok(),"deployment load failed");
        Expect(config.model_config_path == model_file.string() && config.device_id == 1 && config.object_classes[0].id == std::numeric_limits<std::int32_t>::min(),"deployment mismatch");
        Expect(!config.class_mapping.has_value(),"omitted mapping must preserve exact-name mode");
        const auto aliases = Changed(deployment,"name: pedestrian","name: ped");
        const std::string explicit_deployment = aliases + "class_mapping:\n  car: null\n  ped: pedestrian\n";
        Write(deploy_file,explicit_deployment);
        Expect(LoadGRAETrackerConfig(deploy_file.string(),config).ok(),"explicit mapping load failed");
        Expect(config.class_mapping && config.class_mapping->size()==2 &&
               !config.class_mapping->at("car") && config.class_mapping->at("ped")==std::string("pedestrian"),
               "mapping/null lost during YAML load");
        const auto saved_mapping=config.class_mapping;
        grae::ClassMapping resolved;
        Expect(grae::BuildClassMapping(config.object_classes,resolved,config.class_mapping).ok() &&
               resolved.at(std::numeric_limits<std::int32_t>::min())==-1 && resolved.at(12)==1,
               "parsed mapping must resolve to model indices");
        for (const auto& bad_mapping : {
                std::string("class_mapping: {}\n"), std::string("class_mapping: null\n"),
                std::string("class_mapping: [car, ped]\n"),
                std::string("class_mapping:\n  car: car\n"),
                std::string("class_mapping:\n  car: car\n  other: pedestrian\n"),
                std::string("class_mapping:\n  car: car\n  ped: pedestrian\n  other: null\n"),
                std::string("class_mapping:\n  car: car\n  ped: Pedestrian\n"),
                std::string("class_mapping:\n  car: car\n  ped: ''\n"),
                std::string("class_mapping:\n  car: car\n  ped: [pedestrian]\n"),
                std::string("class_mapping:\n  car: car\n  ped: pedestrian\n  ped: null\n")}) {
            Write(deploy_file,aliases+bad_mapping);
            Expect(LoadGRAETrackerConfig(deploy_file.string(),config).code==ErrorCode::InvalidConfig,
                   "invalid explicit mapping accepted");
            Expect(config.class_mapping==saved_mapping && config.object_classes.at(1).name=="ped" &&
                   config.device_id==1 && config.model_config_path==model_file.string(),
                   "invalid explicit mapping modified config");
        }
        Write(deploy_file,deployment);
        Expect(LoadGRAETrackerConfig(deploy_file.string(),config).ok() && !config.class_mapping,
               "reloading legacy configuration must clear explicit mapping");
        for (const auto& bad : {
                Changed(deployment,"device_id: 1","device_id: -1"),
                Changed(deployment,"ego_frame_id: ego","ego_frame_id: ''"),
                Changed(deployment,"id: 12","id: -2147483648"),
                Changed(deployment,"name: pedestrian","name: car"),
                Changed(deployment,"model_config: model.yaml","model_config: ''"),
                deployment + "device_id: 2\n", deployment + "unknown: true\n",
                std::string("model_config: model.yaml\ndevice_id: 0\nego_frame_id: ego\nobject_classes: []\n"),
                std::string("[invalid YAML")}) {
            Write(deploy_file,bad);
            Expect(LoadGRAETrackerConfig(deploy_file.string(),config).code == ErrorCode::InvalidConfig,"bad deployment accepted");
            Expect(config.device_id == 1 && config.object_classes.size() == 2 && config.model_config_path == model_file.string(),"failed load modified config");
        }
        for (const auto& bad : {
                Changed(model_text,"schema_version: 1","schema_version: 2"),
                Changed(model_text,"feature_dimension: 128","feature_dimension: 64"),
                Changed(model_text,"max: 128","max: 129"),
                Changed(model_text,"opt: 48","opt: 257"),
                Changed(model_text,"min: 1","min: 0"),
                Changed(model_text,"car, pedestrian","pedestrian, car"),
                model_text + "schema_version: 1\n"}) {
            Write(model_file,bad);
            Expect(grae::LoadModel(model_file.string(),model).code == ErrorCode::InvalidConfig,"bad model accepted");
            Expect(model.feature_dimension == 128 && model.n.max == 128,"failed load modified model");
        }
        auto smaller=Changed(Changed(Changed(Changed(model_text,"opt: 64","opt: 4"),"max: 128","max: 8"),"opt: 48","opt: 8"),"max: 256","max: 64");
        Write(model_file,smaller);
        Expect(grae::LoadModel(model_file.string(),model).ok() && model.n.max==8 && model.m.max==64,"smaller profiles remain supported");
        Write(model_file,model_text); Write(deploy_file,deployment);
        fs::remove(temp.path/"assets/grae_temporal.engine");
        Expect(LoadGRAETrackerConfig(deploy_file.string(),config).code == ErrorCode::ModelLoadFailed,"missing engine not rejected");
        Expect(config.device_id == 1,"missing engine modified config");
        Write(temp.path/"assets/grae_temporal.engine","");
        Expect(grae::LoadModel(model_file.string(),model).code == ErrorCode::ModelLoadFailed,"empty engine not rejected");
        std::cout << "PASS GRAE model/deployment validation and transactional loading\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
