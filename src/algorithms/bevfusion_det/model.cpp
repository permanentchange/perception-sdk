#include "model.hpp"
#include <algorithm>
#include <cmath>
#include <set>
namespace perception::bevfusion_det {
namespace fs=std::filesystem;
namespace {
void Unique(const YAML::Node& n) {
    if(n.IsMap()) {std::set<std::string> seen;for(auto it:n){Require(it.first.IsScalar()&&seen.insert(it.first.as<std::string>()).second,"Duplicate manifest key",ErrorCode::InvalidConfig);Unique(it.second);}}
    else if(n.IsSequence()) for(auto v:n)Unique(v);
}
YAML::Node Read(const std::string& path) {auto n=YAML::LoadFile(path);Unique(n);return n;}
RigidTransform Pose(const YAML::Node& n) {
    auto a=n.as<std::vector<double>>();Require(a.size()==7,"Transform needs tx ty tz qw qx qy qz",ErrorCode::InvalidConfig);
    RigidTransform t;t.translation={a[0],a[1],a[2]};t.rotation={a[3],a[4],a[5],a[6]};(void)Transform(t);return t;
}
}
Model LoadModel(const std::string& path) {
    Model m;m.root=fs::absolute(fs::path(path)).parent_path();m.manifest=Read(path);const auto& n=m.manifest;
    // The runtime consumes a model configuration, not a sealed release package.
    // Optional export provenance, checksums and validation reports are not used.
    Require(n["kind"].as<std::string>()=="bevfusion_det" && n["deployment_format_version"].as<int>()==1,
            "Unsupported BEVFusionDet model format",ErrorCode::InvalidConfig);
    for(const std::string id:{"camera","bev_features","query_decoder","lidar_sparse"}) {
        auto g=n["graphs"][id];const bool sparse=id=="lidar_sparse";
        Require(g.IsMap() && g["format"].as<std::string>()==(sparse?"libspconv":"tensorrt"),
                "Missing or unsupported graph: "+id,ErrorCode::InvalidConfig);
        auto file=fs::path(g["file"].as<std::string>());
        Require(!file.empty(),"Empty model asset path: "+id,ErrorCode::InvalidConfig);
        if(file.is_relative())file=m.root/file;
        Require(fs::is_regular_file(file),"Missing model asset: "+file.string(),ErrorCode::ModelLoadFailed);
        m.files[id]=file.lexically_normal().string();
        if(!sparse)Require(g["inputs"].IsMap()&&g["outputs"].IsMap(),
                          "Missing tensor ports: "+id,ErrorCode::InvalidConfig);
    }
    // New runtime configs specify only the BEV outputs feeding the query decoder.
    // Existing full export manifests can supply the same mapping via execution_plan.
    if(n["query_inputs"]) {
        m.query_inputs=n["query_inputs"].as<std::map<std::string,std::string>>();
    } else {
        for(auto stage:n["execution_plan"])if(stage["id"].as<std::string>()=="query_decoder") {
            for(auto port:stage["inputs"]) {
                auto target=port.first.as<std::string>(),source=port.second.as<std::string>();
                if(target=="query_ids")continue;
                Require(source.rfind("bev_features.",0)==0,"Unsupported query connection: "+target,ErrorCode::InvalidConfig);
                Require(m.query_inputs.emplace(target,source.substr(13)).second,"Duplicate query input: "+target,ErrorCode::InvalidConfig);
            }
        }
    }
    auto query=n["graphs"]["query_decoder"]["inputs"];
    auto bev=n["graphs"]["bev_features"]["outputs"];
    Require(bool(query["query_ids"])&&m.query_inputs.size()+1==query.size(),
            "Incomplete query decoder inputs",ErrorCode::InvalidConfig);
    for(auto& connection:m.query_inputs)
        Require(connection.first!="query_ids"&&bool(query[connection.first])&&bool(bev[connection.second]),
                "Unknown query connection: "+connection.first,ErrorCode::InvalidConfig);
    std::set<int> class_ids;
    for(auto c:n["classes"]) {
        int id=c["id"].as<int>();auto name=c["name"].as<std::string>();
        Require(id>=0&&id<9&&!name.empty()&&class_ids.insert(id).second,"Invalid class table",ErrorCode::InvalidConfig);
        m.classes.push_back({id,name});
    }
    Require(m.classes.size()==9,"Expected nine detection classes",ErrorCode::InvalidConfig);
    m.slots=n["cameras"]["slots"].as<std::vector<std::string>>();
    Require(m.slots.size()==5&&std::set<std::string>(m.slots.begin(),m.slots.end()).size()==5&&
            std::none_of(m.slots.begin(),m.slots.end(),[](const auto& id){return id.empty();}),
            "Expected five unique camera slots",ErrorCode::InvalidConfig);
    return m;
}
BEVFusionDetConfig ReadConfig(const std::string& path) {
    auto n=Read(path);BEVFusionDetConfig c;
    auto base=fs::absolute(fs::path(path)).parent_path();auto p=fs::path(n["model_config"].as<std::string>());c.model_config_path=(p.is_absolute()?p:base/p).lexically_normal().string();
    if(n["device_id"])c.device_id=n["device_id"].as<int>();
    c.model_frame_id=n["model_frame_id"].as<std::string>();c.ego_frame_id=n["ego_frame_id"].as<std::string>();
    c.T_ego_from_lidar=Pose(n["T_ego_from_lidar"]);
    if(n["disabled_camera_ids"])c.disabled_camera_ids=n["disabled_camera_ids"].as<std::vector<std::string>>();
    if(n["max_time_delta_ns"])c.max_time_delta_ns=n["max_time_delta_ns"].as<std::int64_t>();
    if(n["score_threshold"])c.score_threshold=n["score_threshold"].as<float>();
    Require(std::isfinite(c.score_threshold)&&c.score_threshold>=0.0f&&c.score_threshold<=1.0f,
            "score_threshold must be finite and in [0,1]",ErrorCode::InvalidConfig);
    if(n["diagnostic_directory"] && !n["diagnostic_directory"].as<std::string>().empty()) {auto d=fs::path(n["diagnostic_directory"].as<std::string>());c.diagnostic_directory=(d.is_absolute()?d:base/d).string();}
    for(auto item:n["cameras"]) {
        CameraCalibration a;a.camera_id=item["id"].as<std::string>();
        if(std::find(c.disabled_camera_ids.begin(),c.disabled_camera_ids.end(),a.camera_id)!=c.disabled_camera_ids.end()){c.cameras.push_back(a);continue;}
        a.image_width=item["width"].as<unsigned>();a.image_height=item["height"].as<unsigned>();
        auto k=item["intrinsic"].as<std::vector<double>>();Require(k.size()==4,"Intrinsic needs fx fy cx cy",ErrorCode::InvalidConfig);
        a.fx=k[0];a.fy=k[1];a.cx=k[2];a.cy=k[3];a.T_ego_from_camera=Pose(item["T_ego_from_camera"]);c.cameras.push_back(a);
    }
    for(auto item:n["model_calibrations"]) {
        BEVFusionDetCameraCalibration a;a.camera_id=item["id"].as<std::string>();
        if(std::find(c.disabled_camera_ids.begin(),c.disabled_camera_ids.end(),a.camera_id)!=c.disabled_camera_ids.end()){c.model_calibrations.push_back(a);continue;}
        a.image_width=item["width"].as<unsigned>();a.image_height=item["height"].as<unsigned>();
        for(auto field:{"cam2img","cam2lidar","lidar2img"}) {
            auto values=item[field].as<std::vector<float>>();Require(values.size()==16,"Expected row-major 4x4 calibration",ErrorCode::InvalidConfig);
            auto& dest=std::string(field)=="cam2img"?a.cam2img:std::string(field)=="cam2lidar"?a.cam2lidar:a.lidar2img;
            std::copy(values.begin(),values.end(),dest.begin());
        }c.model_calibrations.push_back(a);
    }return c;
}
void ValidateConfig(const BEVFusionDetConfig& c,const Model& m) {
    Require(c.device_id>=0 && !c.model_frame_id.empty()&&!c.ego_frame_id.empty()&&c.max_time_delta_ns>=0,"Invalid device/frame/time config",ErrorCode::InvalidConfig);
    Require(std::isfinite(c.score_threshold)&&c.score_threshold>=0.0f&&c.score_threshold<=1.0f,
            "score_threshold must be finite and in [0,1]",ErrorCode::InvalidConfig);
    Mat4 t=Transform(c.T_ego_from_lidar);
    Require(std::abs(t(2,0))<1e-5 && std::abs(t(2,1))<1e-5 && std::abs(t(0,2))<1e-5 && std::abs(t(1,2))<1e-5 && t(2,2)>.99999,"LiDAR to ego must preserve upright boxes",ErrorCode::InvalidConfig);
    std::set<std::string> disabled,cal;
    for(auto id:c.disabled_camera_ids) Require(std::find(m.slots.begin(),m.slots.end(),id)!=m.slots.end() && disabled.insert(id).second,"Unknown/duplicate disabled camera",ErrorCode::InvalidConfig);
    Require(disabled.size()<5,"At least one camera required",ErrorCode::InvalidConfig);
    Require(c.cameras.empty() || c.model_calibrations.empty(),"Choose one calibration representation",ErrorCode::InvalidConfig);
    for(const auto& a:c.model_calibrations) {
        Require(std::find(m.slots.begin(),m.slots.end(),a.camera_id)!=m.slots.end() && cal.insert(a.camera_id).second,"Unknown/duplicate model calibration",ErrorCode::InvalidConfig);
        if(disabled.count(a.camera_id))continue;
        using RowMat=Eigen::Matrix<float,4,4,Eigen::RowMajor>;
        Mat4 k=Eigen::Map<const RowMat>(a.cam2img.data()),cl=Eigen::Map<const RowMat>(a.cam2lidar.data()),li=Eigen::Map<const RowMat>(a.lidar2img.data());
        Require(a.image_width>0&&a.image_height>0&&k.allFinite()&&cl.allFinite()&&li.allFinite()&&k(0,0)>0&&k(1,1)>0,"Invalid model calibration",ErrorCode::InvalidConfig);
        Require(k(0,1)==0&&k(1,0)==0&&k(2,0)==0&&k(2,1)==0&&k(2,2)==1&&k(0,3)==0&&k(1,3)==0&&k(2,3)==0,"Only zero-skew pinhole intrinsics supported",ErrorCode::InvalidConfig);
        Require((k.row(3)-Eigen::RowVector4f(0,0,0,1)).norm()<1e-6 && (cl.row(3)-Eigen::RowVector4f(0,0,0,1)).norm()<1e-6 && (li.row(3)-Eigen::RowVector4f(0,0,0,1)).norm()<1e-6,"Calibration must be homogeneous",ErrorCode::InvalidConfig);
        Require(std::abs(cl.block<3,3>(0,0).determinant()-1)<1e-4 && (cl.block<3,3>(0,0).transpose()*cl.block<3,3>(0,0)-Eigen::Matrix3f::Identity()).norm()<1e-4,"Model extrinsic must be rigid",ErrorCode::InvalidConfig);
        Require((k*cl.inverse()-li).cwiseAbs().maxCoeff()<.002,"Inconsistent projection matrices",ErrorCode::InvalidConfig);
    }
    for(auto a:c.cameras) {
        Require(std::find(m.slots.begin(),m.slots.end(),a.camera_id)!=m.slots.end() && cal.insert(a.camera_id).second,"Unknown/duplicate calibration",ErrorCode::InvalidConfig);
        if(disabled.count(a.camera_id))continue;
        Require(a.image_width>0&&a.image_height>0&&std::isfinite(a.fx)&&std::isfinite(a.fy)&&std::isfinite(a.cx)&&std::isfinite(a.cy)&&a.fx>0&&a.fy>0,"Invalid pinhole calibration",ErrorCode::InvalidConfig);(void)Transform(a.T_ego_from_camera);
    }
    for(auto id:m.slots) Require(disabled.count(id)||cal.count(id),"Missing camera calibration: "+id,ErrorCode::InvalidConfig);
}
}
