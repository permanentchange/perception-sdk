#include "config.hpp"
#include "geometry.hpp"
#include <yaml-cpp/yaml.h>
#include <filesystem>
#include <set>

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
Status LoadModel(const std::string& path, Model& output) {
    try {
        const auto base = fs::absolute(path).parent_path();
        const auto root = YAML::LoadFile(path);
        Keys(root, {"schema_version", "kind", "spatial_engine", "temporal_engine", "profiles", "feature_dimension", "classes"});
        Require(root["schema_version"].as<int>() == 1 && root["kind"].as<std::string>() == "grae_3dmot",
                "Expected grae_3dmot schema_version 1", ErrorCode::InvalidConfig);
        Model model;
        model.spatial_engine = Resolve(base, root["spatial_engine"].as<std::string>());
        model.temporal_engine = Resolve(base, root["temporal_engine"].as<std::string>());
        Keys(root["profiles"], {"N", "M"});
        model.n = ReadProfile(root["profiles"]["N"], kMaxDetections);
        model.m = ReadProfile(root["profiles"]["M"], kMaxTracks);
        model.feature_dimension = root["feature_dimension"].as<int>();
        Require(model.feature_dimension == kFeatureDimension, "GRAE feature dimension must be 128", ErrorCode::InvalidConfig);
        model.classes = root["classes"].as<std::vector<std::string>>();
        const std::vector<std::string> expected(kClasses.begin(), kClasses.end());
        Require(model.classes == expected, "GRAE class order mismatch", ErrorCode::InvalidConfig);
        for (const auto& file : {model.spatial_engine, model.temporal_engine}) {
            Require(fs::is_regular_file(file) && fs::file_size(file) > 0,
                    "Missing/empty GRAE engine: " + file, ErrorCode::ModelLoadFailed);
        }
        output = std::move(model);
        return {};
    } catch (const Failure& e) { return {e.code, path + ": " + e.what()}; }
      catch (const std::bad_alloc&) { return {ErrorCode::OutOfMemory, "GRAE configuration allocation failed"}; }
      catch (const std::exception& e) { return {ErrorCode::InvalidConfig, path + ": " + e.what()}; }
}
} // namespace perception::grae

namespace perception {
Status LoadGRAETrackerConfig(const std::string& path, GRAETrackerConfig& output) {
    try {
        const auto root = YAML::LoadFile(path);
        grae::Keys(root, {"model_config", "device_id", "ego_frame_id", "object_classes", "class_mapping"});
        GRAETrackerConfig config;
        config.model_config_path = grae::Resolve(std::filesystem::absolute(path).parent_path(), root["model_config"].as<std::string>());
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
        grae::Model model;
        const auto status = grae::LoadModel(config.model_config_path, model);
        if (!status.ok()) return status;
        output = std::move(config);
        return {};
    } catch (const grae::Failure& e) { return {e.code, path + ": " + e.what()}; }
      catch (const std::bad_alloc&) { return {ErrorCode::OutOfMemory, "GRAE deployment allocation failed"}; }
      catch (const std::exception& e) { return {ErrorCode::InvalidConfig, path + ": " + e.what()}; }
}
} // namespace perception
