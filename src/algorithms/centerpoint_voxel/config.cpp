#include "core.hpp"
#include <yaml-cpp/yaml.h>
#include <filesystem>
#include <set>
#include <stdexcept>

namespace perception::centerpoint {
namespace {
void keys(const YAML::Node& n,std::initializer_list<const char*> allowed) {
    if(!n.IsMap()) throw std::invalid_argument("expected a YAML map");
    std::set<std::string> seen;
    for(const auto& entry:n) {
        const auto key=entry.first.as<std::string>();
        bool known=false; for(const auto* a:allowed) known=known || key==a;
        if(!known || !seen.insert(key).second) throw std::invalid_argument("unknown/duplicate key: "+key);
    }
}
template<class T> T required(const YAML::Node& n,const char* key) {
    if(!n[key]) throw std::invalid_argument(std::string("missing key: ")+key);
    return n[key].as<T>();
}
template<class T,std::size_t N> std::array<T,N> array(const YAML::Node& n) {
    if(!n.IsSequence() || n.size()!=N) throw std::invalid_argument("wrong array length");
    std::array<T,N> a{}; for(std::size_t i=0;i<N;++i) a[i]=n[i].as<T>(); return a;
}
std::string resolve(const std::filesystem::path& base,const std::string& value) {
    if(value.empty()) throw std::invalid_argument("empty file path");
    const std::filesystem::path p(value);
    return (p.is_absolute()?p:base/p).lexically_normal().string();
}
} // namespace
Status LoadModel(const std::string& path,Model& output) {
    try {
        const auto absolute=std::filesystem::absolute(path);
        const auto root=YAML::LoadFile(absolute.string());
        keys(root,{"schema_version","kind","model","runtime","postprocess"});
        if(required<int>(root,"schema_version")!=1 || required<std::string>(root,"kind")!="centerpoint_voxel")
            throw std::invalid_argument("expected CenterPoint-Voxel schema 1; legacy manifests require explicit conversion");
        Model m;
        const auto n=root["model"];
        keys(n,{"sparse_onnx","head_engine","head_input","head_input_shape","features","range","post_range","voxel_size", "sparse_shape",
                "model_to_ego","stride","log_dimensions","has_velocity","velocity_semantics","model_labels","public_classes","label_mapping","tasks"});
        m.sparse_onnx=resolve(absolute.parent_path(),required<std::string>(n,"sparse_onnx"));
        m.head_engine=resolve(absolute.parent_path(),required<std::string>(n,"head_engine"));
        m.head_input=required<std::string>(n,"head_input");
        if(n["head_input_shape"]) m.head_input_shape=n["head_input_shape"].as<std::vector<std::int64_t>>();
        if(!n["features"].IsSequence()) throw std::invalid_argument("features must be a sequence");
        for(const auto& f:n["features"]) {
            keys(f,{"name","default"}); Feature feature{required<std::string>(f,"name"),{}};
            if(f["default"]) feature.fill=f["default"].as<float>();
            m.features.push_back(feature);
        }
        m.range=array<float,6>(n["range"]);m.post_range=array<float,6>(n["post_range"]);
        m.voxel=array<float,3>(n["voxel_size"]);m.sparse_shape=array<int,3>(n["sparse_shape"]);
        m.model_to_ego=array<float,4>(n["model_to_ego"]);m.stride=required<int>(n,"stride");
        m.log_dimensions=required<bool>(n,"log_dimensions");m.has_velocity=required<bool>(n,"has_velocity");
        const auto semantics=required<std::string>(n,"velocity_semantics");
        if(semantics!="unavailable" && semantics!="physical_model_xy") throw std::invalid_argument("unsupported velocity semantics");
        m.physical_velocity=semantics=="physical_model_xy";
        m.model_labels=required<std::vector<std::string>>(n,"model_labels");
        if(!n["public_classes"].IsSequence() || !n["label_mapping"].IsSequence() || !n["tasks"].IsSequence())
            throw std::invalid_argument("class/mapping/task sequences required");
        for(const auto& c:n["public_classes"]) {keys(c,{"id","name"});m.public_classes.push_back({required<std::int32_t>(c,"id"),required<std::string>(c,"name")});}
        for(const auto& v:n["label_mapping"]) m.label_mapping.push_back(v.IsNull()?std::optional<std::int32_t>{}:std::optional<std::int32_t>{v.as<std::int32_t>()});
        for(const auto& t:n["tasks"]) {
            keys(t,{"labels","tensors"});Task task;
            task.labels=required<std::vector<int>>(t,"labels"); task.tensors=array<std::string,6>(t["tensors"]);m.tasks.push_back(std::move(task));
        }
        const auto r=root["runtime"];
        keys(r,{"max_points","max_voxels","max_points_per_voxel","topk","topk_policy","decode_threshold"});
        m.max_points=required<int>(r,"max_points");m.max_voxels=required<int>(r,"max_voxels");
        m.max_points_per_voxel=required<int>(r,"max_points_per_voxel");m.topk=required<int>(r,"topk");
        m.decode_threshold=required<float>(r,"decode_threshold");
        const auto policy=required<std::string>(r,"topk_policy");
        if(policy=="heatmap_then_filter") m.topk_policy=TopKPolicy::HeatmapThenFilter;
        else if(policy=="filter_then_topk") m.topk_policy=TopKPolicy::FilterThenTopK;
        else throw std::invalid_argument("unknown Top-K policy");
        const auto p=root["postprocess"];
        keys(p,{"nms","groups","class_thresholds","final_threshold","self_box","self_threshold"});
        const auto metric=required<std::string>(p,"nms");
        if(metric=="iou_bev")m.nms=NmsMetric::IoU;
        else if(metric=="iou_min_bev")m.nms=NmsMetric::IntersectionOverMin;
        else if(metric=="circle")m.nms=NmsMetric::Circle;
        else throw std::invalid_argument("unknown NMS metric");
        m.class_thresholds=required<std::vector<float>>(p,"class_thresholds");m.final_threshold=required<float>(p,"final_threshold");
        if(!p["groups"].IsSequence()) throw std::invalid_argument("NMS groups required");
        for(const auto& g:p["groups"]) {
            keys(g,{"labels","threshold","pre_max","post_max"});
            m.groups.push_back({required<std::vector<int>>(g,"labels"),required<float>(g,"threshold"),required<int>(g,"pre_max"),required<int>(g,"post_max")});
        }
        if(bool(p["self_box"])!=bool(p["self_threshold"])) throw std::invalid_argument("self_box and self_threshold must be supplied together");
        if(p["self_box"]) {
            const auto b=array<float,7>(p["self_box"]);
            m.self_box=Box3D{{b[0],b[1],b[2]},b[3],b[4],b[5],b[6]};m.self_threshold=required<float>(p,"self_threshold");
        }
        const auto s=ValidateModel(m);if(!s.ok())return s;
        output=std::move(m);return {};
    } catch(const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"model configuration allocation failed"};}
      catch(const std::exception& e) {return {ErrorCode::InvalidConfig,path+": "+e.what()};}
}
} // namespace perception::centerpoint

namespace perception {
Status LoadCenterPointVoxelConfig(const std::string& path,CenterPointVoxelConfig& output) {
    try {
        const auto absolute=std::filesystem::absolute(path);
        const auto n=YAML::LoadFile(absolute.string());
        centerpoint::keys(n,{"model_config_path","device_id","ego_frame_id","score_threshold"});
        CenterPointVoxelConfig c;
        c.model_config_path=centerpoint::resolve(absolute.parent_path(),centerpoint::required<std::string>(n,"model_config_path"));
        if(n["device_id"])c.device_id=n["device_id"].as<std::int32_t>();
        if(n["ego_frame_id"])c.ego_frame_id=n["ego_frame_id"].as<std::string>();
        if(n["score_threshold"])c.score_threshold=n["score_threshold"].as<float>();
        if(c.device_id<0 || c.ego_frame_id.empty() || (c.score_threshold && !(*c.score_threshold>=0 && *c.score_threshold<=1)))
            return {ErrorCode::InvalidConfig,"invalid deployment device/frame/threshold"};
        output=std::move(c);return {};
    } catch(const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"configuration allocation failed"};}
      catch(const std::exception& e) {return {ErrorCode::InvalidConfig,path+": "+e.what()};}
}
} // namespace perception
