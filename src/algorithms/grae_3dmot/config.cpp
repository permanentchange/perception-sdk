#include "config.hpp"
#include "geometry.hpp"
#include "common/tracking_history.hpp"
#include <yaml-cpp/yaml.h>
#include <filesystem>
#include <set>
#include <utility>

namespace perception::grae {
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
Status ValidateModel(const Model& model) {
    try {
        for (const auto& entry : {std::pair<Profile,int>{model.n,kMaxDetections}, {model.m,kMaxTracks}}) {
            const auto& p=entry.first;
            Require(p.min==1 && p.min<=p.opt && p.opt<=p.max && p.max<=entry.second,
                    "Invalid GRAE profile (min must be 1)",ErrorCode::InvalidConfig);
        }
        Require(model.feature_dimension==kFeatureDimension,"GRAE feature dimension must be 128",ErrorCode::InvalidConfig);
        const std::vector<std::string> expected(kClasses.begin(),kClasses.end());
        Require(model.classes==expected,"GRAE class order mismatch",ErrorCode::InvalidConfig);
        for (const auto& file : {model.spatial_engine_path,model.temporal_engine_path}) {
            Require(!file.empty(),"Empty GRAE engine path",ErrorCode::InvalidConfig);
            Require(fs::is_regular_file(file) && fs::file_size(file)>0,
                    "Missing/empty GRAE engine: "+file,ErrorCode::ModelLoadFailed);
        }
        return {};
    } catch (const Failure& e) {return {e.code,e.what()};}
      catch (const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"GRAE configuration allocation failed"};}
      catch (const std::exception& e) {return {ErrorCode::ModelLoadFailed,e.what()};}
}
} // namespace perception::grae

namespace perception {
Status LoadGRAETrackerConfig(const std::string& path, GRAETrackerConfig& output) {
    try {
        const auto root = YAML::LoadFile(path);
        grae::Require(!root["model_config"].IsDefined(),
                      "model_config is no longer supported; inline model in the GRAE deployment YAML",ErrorCode::InvalidConfig);
        grae::Keys(root, {"schema_version", "kind", "model", "device_id", "ego_frame_id", "object_classes", "class_mapping",
                          "history", "association", "lifecycle"});
        grae::Require(root["schema_version"].as<int>()==1 && root["kind"].as<std::string>()=="grae_3dmot",
                      "Expected single-file grae_3dmot schema_version 1",ErrorCode::InvalidConfig);
        GRAETrackerConfig config;
        const auto base=std::filesystem::absolute(path).parent_path();
        const auto model=root["model"];
        grae::Keys(model,{"spatial_engine","temporal_engine","profiles","feature_dimension","classes"});
        config.model.spatial_engine_path=grae::Resolve(base,model["spatial_engine"].as<std::string>());
        config.model.temporal_engine_path=grae::Resolve(base,model["temporal_engine"].as<std::string>());
        grae::Keys(model["profiles"],{"N","M"});
        config.model.n=grae::ReadProfile(model["profiles"]["N"],grae::kMaxDetections);
        config.model.m=grae::ReadProfile(model["profiles"]["M"],grae::kMaxTracks);
        config.model.feature_dimension=model["feature_dimension"].as<std::int32_t>();
        config.model.classes=model["classes"].as<std::vector<std::string>>();
        const auto history=root["history"];
        if (history.IsDefined()) {
            grae::Keys(history,{"duration_sec"});
            if (history["duration_sec"]) config.history.duration_sec=history["duration_sec"].as<double>();
        }
        grae::Require(detail::ValidHistoryDuration(config.history.duration_sec),
                      "Invalid history.duration_sec",ErrorCode::InvalidConfig);
        const auto association=root["association"];
        if (association.IsDefined()) {
            grae::Keys(association,{"high_score_threshold","high_score_cost_limit","low_score_cost_limit",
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
            grae::Keys(lifecycle,{"new_track_score_threshold","max_missed_frames","prediction_output_frames","predicted_score_scale"});
            auto& l=config.lifecycle;
            if (lifecycle["new_track_score_threshold"]) l.new_track_score_threshold=lifecycle["new_track_score_threshold"].as<float>();
            if (lifecycle["max_missed_frames"]) l.max_missed_frames=lifecycle["max_missed_frames"].as<std::int32_t>();
            if (lifecycle["prediction_output_frames"]) l.prediction_output_frames=lifecycle["prediction_output_frames"].as<std::int32_t>();
            if (lifecycle["predicted_score_scale"]) l.predicted_score_scale=lifecycle["predicted_score_scale"].as<float>();
        }
        grae::CheckParameters(config.association,config.lifecycle);
        config.device_id = root["device_id"].as<std::int32_t>();
        config.ego_frame_id = root["ego_frame_id"].as<std::string>();
        grae::Require(config.device_id >= 0 && !config.ego_frame_id.empty(), "Invalid device/frame", ErrorCode::InvalidConfig);
        grae::Require(root["object_classes"].IsSequence() && root["object_classes"].size() > 0,
                      "object_classes must be a nonempty sequence", ErrorCode::InvalidConfig);
        for (const auto& item : root["object_classes"]) {
            grae::Keys(item, {"id", "name"});
            config.object_classes.push_back({item["id"].as<std::int32_t>(), item["name"].as<std::string>()});
        }
        const auto bindings = root["class_mapping"];
        if (bindings.IsDefined()) {
            grae::Require(bindings.IsMap(), "class_mapping must be a map", ErrorCode::InvalidConfig);
            auto& mapping = config.class_mapping.emplace();
            for (const auto& item : bindings) {
                grae::Require(item.first.IsScalar() && (item.second.IsScalar() || item.second.IsNull()),
                              "Expected input class name and model class name or null", ErrorCode::InvalidConfig);
                const auto name = item.first.as<std::string>();
                std::optional<std::string> target;
                if (!item.second.IsNull()) target = item.second.as<std::string>();
                grae::Require(mapping.emplace(name,std::move(target)).second,
                              "Duplicate class_mapping key: " + name, ErrorCode::InvalidConfig);
            }
        }
        grae::ClassMapping mapping;
        const auto checked = grae::BuildClassMapping(config.object_classes,mapping,config.class_mapping);
        if (!checked.ok()) return {checked.code,path + ": " + checked.message};
        const auto status = grae::ValidateModel(config.model);
        if (!status.ok()) return {status.code,path + ": " + status.message};
        output = std::move(config);
        return {};
    } catch (const grae::Failure& e) { return {e.code, path + ": " + e.what()}; }
      catch (const std::bad_alloc&) { return {ErrorCode::OutOfMemory, "GRAE deployment allocation failed"}; }
      catch (const std::exception& e) { return {ErrorCode::InvalidConfig, path + ": " + e.what()}; }
}
} // namespace perception
