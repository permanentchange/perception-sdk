#include "algorithms/grae_kf/config.hpp"
#include "models/grae/geometry.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>

namespace {
namespace fs = std::filesystem;
void Expect(bool ok,const char* message) {if (!ok) throw std::runtime_error(message);}
void Write(const fs::path& path,const std::string& text) {std::ofstream f(path);f<<text;Expect(bool(f),"write failed");}
struct Temp {
    fs::path path=fs::temp_directory_path()/("perception-grae-config-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Temp() {Expect(fs::create_directory(path),"create temporary directory");}
    ~Temp() {std::error_code ec;fs::remove_all(path,ec);}
};
std::string Changed(std::string text,const std::string& before,const std::string& after) {
    const auto pos=text.find(before);Expect(pos!=std::string::npos,"fixture replacement missing");
    text.replace(pos,before.size(),after);return text;
}
} // namespace
int main(int argc,char** argv) {
    using namespace perception;
    try {
        Expect(argc==2,"expected deployment template path");
        Temp temp;fs::create_directory(temp.path/"assets");
        Write(temp.path/"assets/grae_spatial.engine","configuration fixture only");
        Write(temp.path/"assets/grae_temporal.engine","configuration fixture only");
        const auto file=temp.path/"deployment.yaml";
        std::ifstream in(argv[1]);std::ostringstream contents;contents<<in.rdbuf();
        Write(file,contents.str());GRAEKFTrackerConfig config;
        Expect(LoadGRAEKFTrackerConfig(file.string(),config).ok(),"single-file template load failed");
        Expect(config.model.spatial_engine_path==(temp.path/"assets/grae_spatial.engine").string() &&
               config.model.n.max==128 && config.model.m.opt==48,"relative engine path/profile");
        const std::string deployment=R"(schema_version: 2
kind: grae_kf
model:
  spatial_engine: assets/grae_spatial.engine
  temporal_engine: assets/grae_temporal.engine
  profiles:
    N: {min: 1, opt: 64, max: 128}
    M: {min: 1, opt: 48, max: 256}
  feature_dimension: 128
  classes: [car, pedestrian, bicycle, bus, motorcycle, trailer, truck]
runtime:
  device_id: 1
  ego_frame_id: ego
object_classes:
  - {id: -2147483648, name: car}
  - {id: 12, name: pedestrian}
)";
        Write(file,deployment);
        Expect(LoadGRAEKFTrackerConfig(file.string(),config).ok(),"minimal single-file load");
        Expect(!config.class_mapping && config.history.duration_sec==6 &&
               config.association.high_score_threshold==0.24f && config.association.high_score_cost_limit==0.9 &&
               config.association.low_score_cost_limit==0.8 && config.association.neural_affinity_weight==0.5 &&
               config.association.distance_scale_m==1 && config.lifecycle.max_missed_frames==11 &&
               config.lifecycle.prediction_output_frames==1 && config.lifecycle.new_track_score_threshold==0.12f &&
               config.lifecycle.predicted_score_scale==0.1f,"omitted tuning must preserve algorithm defaults");
        const auto aliases=Changed(deployment,"name: pedestrian","name: ped");
        const auto mapped=aliases+"class_mapping:\n  car: null\n  ped: pedestrian\n";
        const std::string tuning=R"(history:
  duration_sec: 0.3
association:
  high_score_threshold: 0.4
  high_score_cost_limit: 0.7
  low_score_cost_limit: 0.6
  neural_affinity_weight: 0.8
  distance_scale_m: 2
lifecycle:
  new_track_score_threshold: 0.2
  max_missed_frames: 4
  prediction_output_frames: 2
  predicted_score_scale: 0.3
)";
        Write(file,mapped+tuning);
        Expect(LoadGRAEKFTrackerConfig(file.string(),config).ok(),"explicit parameters/mapping load");
        Expect(config.class_mapping && !config.class_mapping->at("car") &&
               config.class_mapping->at("ped")==std::string("pedestrian") &&
               config.history.duration_sec==0.3 &&
               config.association.high_score_threshold==0.4f && config.association.high_score_cost_limit==0.7 &&
               config.association.low_score_cost_limit==0.6 && config.association.neural_affinity_weight==0.8 &&
               config.association.distance_scale_m==2 && config.lifecycle.new_track_score_threshold==0.2f &&
               config.lifecycle.max_missed_frames==4 && config.lifecycle.prediction_output_frames==2 &&
               config.lifecycle.predicted_score_scale==0.3f,"explicit parameters lost");
        const auto saved=config;
        auto unchanged=[&] {
            Expect(config.class_mapping==saved.class_mapping && config.model.spatial_engine_path==saved.model.spatial_engine_path &&
                   config.device_id==1 && config.object_classes.at(1).name=="ped" &&
                   config.history.duration_sec==0.3 && config.lifecycle.max_missed_frames==4,
                   "failed loading modified caller config");
        };
        for (const auto& invalid : {
            deployment+"model_config: model.yaml\n", // mixed and legacy formats are rejected
            std::string("model_config: model.yaml\ndevice_id: 0\n"),
            Changed(deployment,"schema_version: 2","schema_version: 1"),
            Changed(deployment,"device_id: 1","device_id: -1"),
            Changed(deployment,"ego_frame_id: ego","ego_frame_id: ''"),
            Changed(deployment,"id: 12","id: -2147483648"),
            Changed(deployment,"name: pedestrian","name: car"),
            Changed(deployment,"feature_dimension: 128","feature_dimension: 64"),
            Changed(deployment,"car, pedestrian","pedestrian, car"),
            Changed(deployment,"max: 128","max: 129"),
            Changed(deployment,"min: 1","min: 0"),
            deployment+"device_id: 2\n",deployment+"unknown: true\n",
            deployment+"kalman: {unknown: 1}\n",
            deployment+"kalman: {position_measurement_std_m: 0}\n",
            deployment+"kalman: {acceleration_std_mps2: .nan}\n",
            deployment+"kalman: {initial_velocity_std_mps: -1}\n",
            deployment+"kalman: {use_detection_velocity: [true]}\n",
            deployment+"kalman: {acceleration_std_mps2: 1, acceleration_std_mps2: 2}\n",
            deployment+"history: null\n",deployment+"history: {unknown: 1}\n",
            deployment+"history: {duration_sec: 1, duration_sec: 2}\n",
            deployment+"history: {duration_sec: -1}\n",
            deployment+"history: {duration_sec: .nan}\n",
            deployment+"association: {high_score_threshold: 1.1}\n",
            deployment+"association: {high_score_cost_limit: -0.1}\n",
            deployment+"association: {low_score_cost_limit: .inf}\n",
            deployment+"association: {neural_affinity_weight: 2}\n",
            deployment+"association: {distance_scale_m: 0}\n",
            deployment+"association: {distance_scale_m: 1, distance_scale_m: 2}\n",
            deployment+"lifecycle: {new_track_score_threshold: -1}\n",
            deployment+"lifecycle: {max_missed_frames: 2147483647}\n",
            deployment+"lifecycle: {max_missed_frames: -1}\n",
            deployment+"lifecycle: {max_missed_frames: 0}\n", // default prediction=1 is inconsistent
            deployment+"lifecycle: {prediction_output_frames: 12}\n",
            deployment+"lifecycle: {predicted_score_scale: 2}\n",
            deployment+"lifecycle: {unknown: 1}\n",
            aliases+"class_mapping: {}\n",aliases+"class_mapping: null\n",
            aliases+"class_mapping:\n  car: car\n",
            aliases+"class_mapping:\n  car: car\n  ped: Pedestrian\n",
            aliases+"class_mapping:\n  car: null\n  ped: null\n",
            aliases+"class_mapping:\n  car: car\n  ped: pedestrian\n  extra: null\n",
            aliases+"class_mapping:\n  car: car\n  ped: pedestrian\n  ped: null\n",
            std::string("[invalid YAML")}) {
            Write(file,invalid);
            Expect(LoadGRAEKFTrackerConfig(file.string(),config).code==ErrorCode::InvalidConfig,"invalid configuration accepted");
            unchanged();
        }
        auto smaller=Changed(Changed(Changed(Changed(deployment,"opt: 64","opt: 4"),"max: 128","max: 8"),"opt: 48","opt: 8"),"max: 256","max: 64");
        Write(file,smaller+"lifecycle: {max_missed_frames: 0, prediction_output_frames: 0}\n");
        Expect(LoadGRAEKFTrackerConfig(file.string(),config).ok() && config.model.n.max==8 && config.model.m.max==64,
               "smaller profiles/zero missed frames");
        Write(file,deployment+"history: {}\nassociation: {}\nlifecycle: {}\n");
        Expect(LoadGRAEKFTrackerConfig(file.string(),config).ok() && !config.class_mapping &&
               config.history.duration_sec==6,"reload resets defaults");
        auto absolute=Changed(deployment,"assets/grae_spatial.engine",(temp.path/"assets/grae_spatial.engine").string());
        Write(file,absolute);Expect(LoadGRAEKFTrackerConfig(file.string(),config).ok(),"absolute engine path");
        auto invalid_model=config.model;invalid_model.n.max=129;
        Expect(grae::ValidateModel(invalid_model).code==ErrorCode::InvalidConfig,"invalid typed model profile");
        fs::remove(temp.path/"assets/grae_temporal.engine");
        Expect(LoadGRAEKFTrackerConfig(file.string(),config).code==ErrorCode::ModelLoadFailed,"missing engine not rejected");
        Write(temp.path/"assets/grae_temporal.engine","");
        Expect(LoadGRAEKFTrackerConfig(file.string(),config).code==ErrorCode::ModelLoadFailed,"empty engine not rejected");
        Expect(!fs::exists(temp.path/"model.yaml"),"single-file loader must not create a manifest");
        std::cout<<"PASS single-file GRAE config, parameters, class mapping, engine contracts and transactional loading\n";
        return 0;
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
