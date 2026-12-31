#include "config.hpp"
#include "models/grae/geometry.hpp"
#include "common/tracking_history.hpp"
#include <yaml-cpp/yaml.h>
#include "common/config_yaml.hpp"
#include <filesystem>
#include <set>
#include <utility>

namespace perception::grae_kf {
using namespace ::perception::grae;
namespace {
namespace fs = std::filesystem;
void Keys(const YAML::Node& node, std::initializer_list<const char*> allowed) {
    Require(node.IsMap(), "Expected YAML map", ErrorCode::InvalidConfig);
    std::set<std::string> seen;
    for (const auto& item : node) {
        const auto key = item.first.as<std::string>();
        bool known = false;
        for (const auto* name : allowed) known = known || key == name;
        Require(known && seen.insert(key).second, "Unknown/duplicate key: " + key, ErrorCode::InvalidConfig);
    }
}
std::string Resolve(const fs::path& base, const std::string& value) {
    Require(!value.empty(), "Empty asset/config path", ErrorCode::InvalidConfig);
    const fs::path p(value);
    return (p.is_absolute() ? p : base / p).lexically_normal().string();
}
Profile ReadProfile(const YAML::Node& node, int capacity) {
    Keys(node, {"min", "opt", "max"});
    Profile p{node["min"].as<int>(), node["opt"].as<int>(), node["max"].as<int>()};
    Require(p.min == 1 && p.min <= p.opt && p.opt <= p.max && p.max <= capacity,
            "Invalid GRAE profile (min must be 1)", ErrorCode::InvalidConfig);
    return p;
}
} // namespace
} // namespace perception::grae_kf

namespace perception {
Status LoadGRAEKFTrackerConfig(const std::string& path, GRAEKFTrackerConfig& output) {
    return LoadGRAEKFTrackerConfig(path,output,{});
}
Status LoadGRAEKFTrackerConfig(const std::string& path, GRAEKFTrackerConfig& output,const std::string& section) {
    try {
        const auto root = config_yaml::Read(path,section,"grae_kf");
        grae_kf::Require(!root["model_config"].IsDefined(),
                      "model_config is no longer supported; inline model in the GRAE deployment YAML",ErrorCode::InvalidConfig);
        grae_kf::Keys(root, {"schema_version", "kind", "model", "runtime", "tools", "object_classes", "class_mapping",
                          "history", "association", "lifecycle", "kalman"});
        grae_kf::Require(root["schema_version"].as<int>()==2 && root["kind"].as<std::string>()=="grae_kf",
                      "Expected single-file grae_kf schema_version 2",ErrorCode::InvalidConfig);
        GRAEKFTrackerConfig config;
        const auto base=std::filesystem::absolute(path).parent_path();
        const auto model=root["model"];
        grae_kf::Keys(model,{"spatial_engine","temporal_engine","profiles","feature_dimension","classes"});
        config.model.spatial_engine_path=grae_kf::Resolve(base,model["spatial_engine"].as<std::string>());
        config.model.temporal_engine_path=grae_kf::Resolve(base,model["temporal_engine"].as<std::string>());
        grae_kf::Keys(model["profiles"],{"N","M"});
        config.model.n=grae_kf::ReadProfile(model["profiles"]["N"],grae_kf::kMaxDetections);
        config.model.m=grae_kf::ReadProfile(model["profiles"]["M"],grae_kf::kMaxTracks);
        config.model.feature_dimension=model["feature_dimension"].as<std::int32_t>();
        config.model.classes=model["classes"].as<std::vector<std::string>>();
        const auto history=root["history"];
        if (history.IsDefined()) {
            grae_kf::Keys(history,{"duration_sec"});
            if (history["duration_sec"]) config.history.duration_sec=history["duration_sec"].as<double>();
        }
        grae_kf::Require(detail::ValidHistoryDuration(config.history.duration_sec),
                      "Invalid history.duration_sec",ErrorCode::InvalidConfig);
        const auto association=root["association"];
        if (association.IsDefined()) {
            grae_kf::Keys(association,{"high_score_threshold","high_score_cost_limit","low_score_cost_limit",
                                    "neural_affinity_weight","distance_scale_m"});
            auto& a=config.association;
            if (association["high_score_threshold"]) a.high_score_threshold=association["high_score_threshold"].as<float>();
            if (association["high_score_cost_limit"]) a.high_score_cost_limit=association["high_score_cost_limit"].as<double>();
            if (association["low_score_cost_limit"]) a.low_score_cost_limit=association["low_score_cost_limit"].as<double>();
            if (association["neural_affinity_weight"]) a.neural_affinity_weight=association["neural_affinity_weight"].as<double>();
            if (association["distance_scale_m"]) a.distance_scale_m=association["distance_scale_m"].as<double>();
        }
        const auto lifecycle=root["lifecycle"];
        if (lifecycle.IsDefined()) {
            grae_kf::Keys(lifecycle,{"new_track_score_threshold","max_missed_frames","prediction_output_frames","predicted_score_scale"});
            auto& l=config.lifecycle;
            if (lifecycle["new_track_score_threshold"]) l.new_track_score_threshold=lifecycle["new_track_score_threshold"].as<float>();
            if (lifecycle["max_missed_frames"]) l.max_missed_frames=lifecycle["max_missed_frames"].as<std::int32_t>();
            if (lifecycle["prediction_output_frames"]) l.prediction_output_frames=lifecycle["prediction_output_frames"].as<std::int32_t>();
            if (lifecycle["predicted_score_scale"]) l.predicted_score_scale=lifecycle["predicted_score_scale"].as<float>();
        }
        const auto kalman=root["kalman"];
        if (kalman.IsDefined()) {
            grae_kf::Keys(kalman,{"acceleration_std_mps2","position_measurement_std_m","velocity_measurement_std_mps",
                                  "initial_position_std_m","initial_velocity_std_mps","use_detection_velocity"});
            auto& k=config.kalman;
            if (kalman["acceleration_std_mps2"]) k.acceleration_std_mps2=kalman["acceleration_std_mps2"].as<double>();
            if (kalman["position_measurement_std_m"]) k.position_measurement_std_m=kalman["position_measurement_std_m"].as<double>();
            if (kalman["velocity_measurement_std_mps"]) k.velocity_measurement_std_mps=kalman["velocity_measurement_std_mps"].as<double>();
            if (kalman["initial_position_std_m"]) k.initial_position_std_m=kalman["initial_position_std_m"].as<double>();
            if (kalman["initial_velocity_std_mps"]) k.initial_velocity_std_mps=kalman["initial_velocity_std_mps"].as<double>();
            if (kalman["use_detection_velocity"]) k.use_detection_velocity=kalman["use_detection_velocity"].as<bool>();
        }
        grae_kf::Require(grae_kf::ValidKalmanConfig(config.kalman),"Invalid kalman parameters",ErrorCode::InvalidConfig);
        grae_kf::CheckParameters(config.association,config.lifecycle);
        config_yaml::Keys(root["runtime"],{"device_id","ego_frame_id"});
        config.device_id = root["runtime"]["device_id"].as<std::int32_t>();
        config.ego_frame_id = root["runtime"]["ego_frame_id"].as<std::string>();
        grae_kf::Require(config.device_id >= 0 && !config.ego_frame_id.empty(), "Invalid device/frame", ErrorCode::InvalidConfig);
        grae_kf::Require((!section.empty() && !root["object_classes"]) || (root["object_classes"].IsSequence() && root["object_classes"].size() > 0),
                      "object_classes must be a nonempty sequence", ErrorCode::InvalidConfig);
        for (const auto& item : root["object_classes"]) {
            grae_kf::Keys(item, {"id", "name"});
            config.object_classes.push_back({item["id"].as<std::int32_t>(), item["name"].as<std::string>()});
        }
        const auto bindings = root["class_mapping"];
        if (bindings.IsDefined()) {
            grae_kf::Require(bindings.IsMap(), "class_mapping must be a map", ErrorCode::InvalidConfig);
            auto& mapping = config.class_mapping.emplace();
            for (const auto& item : bindings) {
                grae_kf::Require(item.first.IsScalar() && (item.second.IsScalar() || item.second.IsNull()),
                              "Expected input class name and model class name or null", ErrorCode::InvalidConfig);
                const auto name = item.first.as<std::string>();
                std::optional<std::string> target;
                if (!item.second.IsNull()) target = item.second.as<std::string>();
                grae_kf::Require(mapping.emplace(name,std::move(target)).second,
                              "Duplicate class_mapping key: " + name, ErrorCode::InvalidConfig);
            }
        }
        if (!config.object_classes.empty()) {
            grae_kf::ClassMapping mapping;
            const auto checked = grae_kf::BuildClassMapping(config.object_classes,mapping,config.class_mapping);
            if (!checked.ok()) return {checked.code,path + ": " + checked.message};
        }
        const auto status = grae_kf::ValidateModel(config.model);
        if (!status.ok()) return {status.code,path + ": " + status.message};
        output = std::move(config);
        return {};
    } catch (const grae_kf::Failure& e) { return {e.code, path + ": " + e.what()}; }
      catch (const std::bad_alloc&) { return {ErrorCode::OutOfMemory, "GRAE deployment allocation failed"}; }
      catch (const std::exception& e) { return {ErrorCode::InvalidConfig, path + ": " + e.what()}; }
}
} // namespace perception
