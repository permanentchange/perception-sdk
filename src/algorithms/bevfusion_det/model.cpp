#include "model.hpp"
#include <openssl/evp.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
namespace perception::bf1111 {
namespace fs=std::filesystem;
namespace {
void Unique(const YAML::Node& n) {
    if(n.IsMap()) {std::set<std::string> seen;for(auto it:n){Require(it.first.IsScalar()&&seen.insert(it.first.as<std::string>()).second,"Duplicate manifest key",ErrorCode::InvalidConfig);Unique(it.second);}}
    else if(n.IsSequence()) for(auto v:n)Unique(v);
}
YAML::Node Read(const std::string& path) {auto n=YAML::LoadFile(path);Unique(n);return n;}
std::string Hash(const fs::path& p) {
    std::ifstream f(p,std::ios::binary);Require(bool(f),"Missing asset: "+p.string(),ErrorCode::ModelLoadFailed);
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(),EVP_MD_CTX_free);
    Require(bool(ctx)&&EVP_DigestInit_ex(ctx.get(),EVP_sha256(),nullptr)==1,"SHA256 initialization failed",ErrorCode::InternalError);
    char buffer[65536];while(f){f.read(buffer,sizeof(buffer));Require(EVP_DigestUpdate(ctx.get(),buffer,f.gcount())==1,"SHA256 update failed",ErrorCode::InternalError);}
    Require(f.eof(),"Asset read failed",ErrorCode::ModelLoadFailed);
    unsigned char bytes[32];unsigned int count=0;EVP_DigestFinal_ex(ctx.get(),bytes,&count);
    std::ostringstream h;for(unsigned char c:bytes)h<<std::hex<<std::setw(2)<<std::setfill('0')<<int(c);return h.str();
}
fs::path Inside(const fs::path& root,const std::string& name) {
    fs::path rel(name);Require(!rel.is_absolute()&&!rel.empty(),"Asset path must be relative",ErrorCode::InvalidConfig);
    for(auto x:rel)Require(x!="..","Asset path traversal",ErrorCode::InvalidConfig);
    auto p=fs::canonical(root/rel);auto mismatch=std::mismatch(root.begin(),root.end(),p.begin(),p.end());
    Require(mismatch.first==root.end(),"Asset escapes model directory",ErrorCode::InvalidConfig);return p;
}
RigidTransform Pose(const YAML::Node& n) {
    auto a=n.as<std::vector<double>>();Require(a.size()==7,"Transform needs tx ty tz qw qx qy qz",ErrorCode::InvalidConfig);
    RigidTransform t;t.translation={a[0],a[1],a[2]};t.rotation={a[3],a[4],a[5],a[6]};(void)Transform(t);return t;
}
}
Model LoadModel(const std::string& path) {
    Model m;m.root=fs::canonical(fs::absolute(fs::path(path)).parent_path());m.manifest=Read(path);const auto& n=m.manifest;
    Require(n["kind"].as<std::string>()=="bevfusion_det" && n["architecture"].as<std::string>()=="bf1111_det" && n["deployment_format_version"].as<int>()==1,"Unsupported model architecture",ErrorCode::InvalidConfig);
    // Pin the audited v1 contract, not a machine path. A new contract requires explicit runtime review.
    auto contract=Inside(m.root,n["source_contract"].as<std::string>());
    Require(Hash(contract)=="edda98867bf6cdf15fc22a17199075acb70b0e0850308a53a023e9caf1eb2ca8","Unsupported BF1111 source contract revision",ErrorCode::InvalidConfig);
    auto source=Read(contract.string());
    for(const std::string section:{"points","voxelization","cameras","calibration","sparse_depth","geometry","pooling","fusion","queries","detection","classes"})
        Require(YAML::Dump(n[section])==YAML::Dump(source[section]),"Modified model semantic section: "+section,ErrorCode::InvalidConfig);
    auto plan=n["execution_plan"],expected=source["execution_plan"];
    Require(plan.size()==expected.size(),"Invalid execution plan",ErrorCode::InvalidConfig);
    std::set<std::string> graphs;
    const std::map<std::string,std::string> frozen_assets={
        {"camera","32bcb17ebd502473703f8305c5f3da82be039c3fa0273d6bcb31a7b93af6e893"},
        {"bev_features","0c8e0f81cd5e3e14bc99dec797a39bd849ad1e9f9b250ee398e843885437906e"},
        {"query_decoder","8e59323315d61984fd29f1c5107012d31cb68ff453aeae46f8a8ef80fcf6a496"},
        {"lidar_sparse","d357bd2176f754a007ad0f9212a86e46fae59c5071a5538763e2a5de7e564015"}};
    for(std::size_t i=0;i<plan.size();++i) {
        auto stage=YAML::Clone(plan[i]);std::string backend=stage["backend"].as<std::string>();
        if(backend=="tensorrt")stage["backend"]="onnx";
        Require(YAML::Dump(stage)==YAML::Dump(expected[i]),"Unsupported execution connection at stage "+std::to_string(i),ErrorCode::InvalidConfig);
        if(plan[i]["graph"]) graphs.insert(plan[i]["graph"].as<std::string>());
    }
    Require(graphs.size()==4 && n["graphs"].size()==4,"Expected four network stages",ErrorCode::InvalidConfig);
    for(const auto& id:graphs) {
        auto g=n["graphs"][id],s=source["graphs"][id];
        Require(YAML::Dump(g["inputs"])==YAML::Dump(s["inputs"]) && YAML::Dump(g["outputs"])==YAML::Dump(s["outputs"]),"Modified graph ports",ErrorCode::InvalidConfig);
        auto file=Inside(m.root,g["file"].as<std::string>());m.files[id]=file.string();
        const bool sparse=id=="lidar_sparse";
        if(sparse)Require(YAML::Dump(g["implicit_inputs"])==YAML::Dump(s["implicit_inputs"]),"Modified sparse implicit contract",ErrorCode::InvalidConfig);
        Require(g["format"].as<std::string>()==(sparse?"libspconv":"tensorrt"),"Wrong backend",ErrorCode::InvalidConfig);
        const auto digest=Hash(file);
        Require(digest==g[sparse?"sha256":"engine_sha256"].as<std::string>() && digest==frozen_assets.at(id),"Asset SHA256 mismatch/unsupported BF1111 release: "+id,ErrorCode::ModelLoadFailed);
        if(!sparse) Require(g["precision"].as<std::string>()=="fp32" && !g["tf32"].as<bool>() && g["status"]["numerically_validated"].as<bool>(),"Only selected validated FP32 engines supported",ErrorCode::InvalidConfig);
    }
    for(auto c:n["classes"])m.classes.push_back({c["id"].as<int>(),c["name"].as<std::string>()});
    m.slots=n["cameras"]["slots"].as<std::vector<std::string>>();return m;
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
        Require(k(0,1)==0&&k(1,0)==0&&k(2,0)==0&&k(2,1)==0&&k(2,2)==1&&k(0,3)==0&&k(1,3)==0&&k(2,3)==0,"Only BF1111 zero-skew pinhole intrinsics supported",ErrorCode::InvalidConfig);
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
