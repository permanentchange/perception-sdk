#pragma once
#include <yaml-cpp/yaml.h>
#include <filesystem>
#include <initializer_list>
#include <set>
#include <stdexcept>
#include <string>

namespace perception::config_yaml {
inline void Unique(const YAML::Node& node,unsigned depth=0) {
    if (depth>64) throw std::invalid_argument("Config nesting is too deep or contains a cyclic alias");
    if (node.IsMap()) {
        std::set<std::string> seen;
        for (const auto& item:node) {
            if (!item.first.IsScalar() || !seen.insert(item.first.as<std::string>()).second)
                throw std::invalid_argument("Duplicate/non-scalar YAML key");
            Unique(item.second,depth+1);
        }
    } else if (node.IsSequence()) for (const auto& item:node) Unique(item,depth+1);
}
inline void Keys(const YAML::Node& node,std::initializer_list<const char*> allowed) {
    if (!node.IsMap()) throw std::invalid_argument("Expected YAML map");
    for (const auto& item:node) {
        const auto key=item.first.as<std::string>();bool known=false;
        for (const auto* name:allowed) known=known || key==name;
        if (!known) throw std::invalid_argument("Unknown config key: "+key);
    }
}
inline YAML::Node Read(const std::string& path,const std::string& section,const char* kind) {
    auto document=YAML::LoadFile(path);Unique(document);
    if (!document.IsMap() || !document["schema_version"] || document["schema_version"].as<int>()!=2)
        throw std::invalid_argument("Expected single-file schema_version 2; migrate explicitly with tools/migrate_config.py");
    auto root=section.empty()?document:document[section];
    if (!root.IsMap() || !root["schema_version"] || root["schema_version"].as<int>()!=2 ||
        !root["kind"] || root["kind"].as<std::string>()!=kind)
        throw std::invalid_argument(std::string("Expected schema-2 ")+kind+" config at "+(section.empty()?"root":section));
    return root;
}
inline std::string Resolve(const std::filesystem::path& base,const std::string& value) {
    if (value.empty()) throw std::invalid_argument("Empty asset path");
    const std::filesystem::path path(value);
    return (path.is_absolute()?path:base/path).lexically_normal().string();
}
} // namespace perception::config_yaml
