#include "model.hpp"
#include "common/config_yaml.hpp"
#include <algorithm>
#include <cmath>
#include <set>
namespace perception::bevfusion_det {
namespace fs=std::filesystem;
namespace {
RigidTransform Pose(const YAML::Node& n) {
    auto a=n.as<std::vector<double>>();Require(a.size()==7,"Transform needs tx ty tz qw qx qy qz",ErrorCode::InvalidConfig);
    RigidTransform t;t.translation={a[0],a[1],a[2]};t.rotation={a[3],a[4],a[5],a[6]};(void)Transform(t);return t;
}
}
namespace {
template<class T,std::size_t N> void ReadArray(const YAML::Node& n,std::array<T,N>& out){
    Require(n && n.IsSequence()&&n.size()==N,"Missing/invalid model_spec array",ErrorCode::InvalidConfig);
    for(std::size_t i=0;i<N;++i)out[i]=n[i].as<T>();
}
ModelSpec ReadSpec(const YAML::Node& n){
    Require(n && n.IsMap(),"Missing V2 model_spec",ErrorCode::InvalidConfig);ModelSpec s;
    ReadArray(n["point_cloud_range"],s.point_range);
    ReadArray(n["post_center_range"],s.post_range);
    ReadArray(n["voxel_size"],s.voxel);
    ReadArray(n["dbound"],s.dbound);
    ReadArray(n["pc_range"],s.pc_range);
    ReadArray(n["grid_size"],s.grid);
    ReadArray(n["sparse_shape"],s.sparse_shape);
    ReadArray(n["image_size"],s.image);
    ReadArray(n["feature_size"],s.feature);
    ReadArray(n["bev_shape"],s.bev);
    ReadArray(n["max_voxels"],s.max_voxels);
    ReadArray(n["sparse_dense_shape"],s.sparse_dense);
    s.views=n["num_views"].as<int>();
    s.camera_channels=n["camera_channels"].as<int>();
    s.classes=n["num_classes"].as<int>();
    s.queries=n["num_queries"].as<int>();
    s.hidden=n["hidden_channels"].as<int>();
    s.lidar_channels=n["lidar_channels"].as<int>();
    s.max_points=n["max_points"].as<int>();
    s.stride=n["out_size_factor"].as<int>();
    s.nms_kernel=n["nms_kernel_size"].as<int>();

    Require(n["point_features"].as<int>()==5,"Expected five point fields",ErrorCode::InvalidConfig);
    Require(n["pool_bounds"] && n["pool_bounds"].IsSequence() && n["pool_bounds"].size()==3,"Invalid model pool_bounds",ErrorCode::InvalidConfig);
    for(int a=0;a<3;++a)ReadArray(n["pool_bounds"][a],s.pool_bounds[a]);
    Require(bool(n["score_threshold"]),"Missing model score threshold",ErrorCode::InvalidConfig);
    s.score_threshold=n["score_threshold"].IsNull()?0:n["score_threshold"].as<float>();
    auto axes=n["frustum_axes"];Require(axes && axes.IsMap(),"Missing frustum_axes; re-export V2 model",ErrorCode::InvalidConfig);
    s.frustum_x=axes["x"].as<std::vector<float>>();s.frustum_y=axes["y"].as<std::vector<float>>();s.frustum_depth=axes["depth"].as<std::vector<float>>();
    s.class_names=n["classes"].as<std::vector<std::string>>();s.slots=n["camera_slots"].as<std::vector<std::string>>();
    ValidateSpec(s);return s;
}
}

namespace {
Model Contract(const BEVFusionDetModelConfig& config) {
    Model m;static_cast<BEVFusionDetModelSpec&>(m.spec)=config.spec;ValidateSpec(m.spec);
    m.graphs=config.graphs;m.classes=config.classes;m.slots=config.slots;m.query_inputs=config.query_inputs;
    Require(m.graphs.size()==4,"Expected four V2 graphs",ErrorCode::InvalidConfig);
    for(const std::string id:{"camera","bev_features","query_decoder","lidar_sparse"}) {
        const auto it=m.graphs.find(id);const bool sparse=id=="lidar_sparse";
        Require(it!=m.graphs.end(),"Missing graph: "+id,ErrorCode::InvalidConfig);
        Require(!it->second.file.empty() && it->second.format==(sparse?"libspconv":"tensorrt"),
                "Missing asset/unsupported graph format: "+id,ErrorCode::InvalidConfig);
        m.files[id]=it->second.file;
    }
    const auto expected=ExpectedGraphs(m.spec);
    for(const auto& graph:expected)for(bool input:{true,false}) {
        const auto& actual=input?m.graphs.at(graph.first).inputs:m.graphs.at(graph.first).outputs;
        const auto& ports=input?graph.second.inputs:graph.second.outputs;
        Require(actual.size()==ports.size(),"Unexpected graph ports: "+graph.first,ErrorCode::InvalidConfig);
        for(const auto& port:ports) {
            const auto it=actual.find(port.first);
            Require(it!=actual.end() && it->second.dtype==port.second.dtype && it->second.shape==port.second.shape,
                    "Port/spec mismatch: "+graph.first+"."+port.first,ErrorCode::InvalidConfig);
        }
    }
    Require(m.query_inputs==std::map<std::string,std::string>{{"features","features"},{"local_scores","local_scores"}},
            "Unsupported query connection mapping",ErrorCode::InvalidConfig);
    Require(m.classes.size()==std::size_t(m.spec.classes),"Class count/spec mismatch",ErrorCode::InvalidConfig);
    for(int i=0;i<m.spec.classes;++i)Require(m.classes[i].id==i && m.classes[i].name==m.spec.class_names[i],
            "Class table/spec mismatch",ErrorCode::InvalidConfig);
    Require(m.slots==m.spec.slots,"Camera table/spec mismatch",ErrorCode::InvalidConfig);
    return m;
}
BEVFusionDetModelConfig ReadModel(const YAML::Node& n,const fs::path& base) {
    config_yaml::Keys(n,{"deployment_format_version","graphs","model_spec","query_inputs","classes","cameras","source_provenance"});
    Require(n["deployment_format_version"].as<int>()==2,"Expected model deployment format 2",ErrorCode::InvalidConfig);
    BEVFusionDetModelConfig model;
    model.spec=ReadSpec(n["model_spec"]);
    for(const auto& entry:n["graphs"]) {
        const auto id=entry.first.as<std::string>();const auto node=entry.second;
        config_yaml::Keys(node,{"file","format","inputs","outputs"});
        BEVFusionDetGraphConfig graph;
        graph.file=config_yaml::Resolve(base,node["file"].as<std::string>());
        graph.format=node["format"].as<std::string>();
        for(bool input:{true,false}) {
            auto& ports=input?graph.inputs:graph.outputs;
            for(const auto& port:node[input?"inputs":"outputs"]) {
                config_yaml::Keys(port.second,{"dtype","shape"});
                ports.emplace(port.first.as<std::string>(),BEVFusionDetTensorConfig{
                    port.second["dtype"].as<std::string>(),port.second["shape"].as<std::vector<std::int64_t>>()});
            }
        }
        model.graphs.emplace(id,std::move(graph));
    }
    model.query_inputs=n["query_inputs"].as<std::map<std::string,std::string>>();
    for(const auto& entry:n["classes"]) {
        config_yaml::Keys(entry,{"id","name"});
        model.classes.push_back({entry["id"].as<std::int32_t>(),entry["name"].as<std::string>()});
    }
    config_yaml::Keys(n["cameras"],{"slots"});
    model.slots=n["cameras"]["slots"].as<std::vector<std::string>>();
    (void)Contract(model);
    return model;
}
} // namespace
Model LoadModel(const BEVFusionDetModelConfig& config) {
    auto model=Contract(config);
    for(const auto& file:model.files)Require(fs::is_regular_file(file.second),"Missing model asset: "+file.second,ErrorCode::ModelLoadFailed);
    model.sparse_contract=LoadSparseContract(model.files.at("lidar_sparse"),model.spec);
    return model;
}
Model LoadModel(const std::string& path) {return LoadModel(ReadConfig(path).model);}
BEVFusionDetConfig ReadConfig(const std::string& path,const std::string& section) {
    const auto root=config_yaml::Read(path,section,"bevfusion_det");
    config_yaml::Keys(root,{"schema_version","kind","model","runtime","tools"});
    const auto base=fs::absolute(path).parent_path();
    BEVFusionDetConfig c;c.model=ReadModel(root["model"],base);
    const auto n=root["runtime"];
    config_yaml::Keys(n,{"device_id","point_cloud_frame_id","ego_frame_id","T_ego_from_point_cloud","cameras",
                         "disabled_camera_ids","max_time_delta_ns","score_threshold","diagnostic_directory"});
    Require(n["point_cloud_frame_id"]&&n["ego_frame_id"]&&n["T_ego_from_point_cloud"],
            "Required runtime frame fields: point_cloud_frame_id, ego_frame_id, T_ego_from_point_cloud",ErrorCode::InvalidConfig);
    if(n["device_id"])c.device_id=n["device_id"].as<int>();
    c.point_cloud_frame_id=n["point_cloud_frame_id"].as<std::string>();c.ego_frame_id=n["ego_frame_id"].as<std::string>();
    Require(!c.point_cloud_frame_id.empty()&&!c.ego_frame_id.empty(),"Frame IDs must be nonempty",ErrorCode::InvalidConfig);
    c.T_ego_from_point_cloud=Pose(n["T_ego_from_point_cloud"]);
    if(n["disabled_camera_ids"])c.disabled_camera_ids=n["disabled_camera_ids"].as<std::vector<std::string>>();
    if(n["max_time_delta_ns"])c.max_time_delta_ns=n["max_time_delta_ns"].as<std::int64_t>();
    if(n["score_threshold"])c.score_threshold=n["score_threshold"].as<float>();
    Require(std::isfinite(c.score_threshold)&&c.score_threshold>=0.0f&&c.score_threshold<=1.0f,
            "score_threshold must be finite and in [0,1]",ErrorCode::InvalidConfig);
    if(n["diagnostic_directory"] && !n["diagnostic_directory"].as<std::string>().empty()) {auto d=fs::path(n["diagnostic_directory"].as<std::string>());c.diagnostic_directory=(d.is_absolute()?d:base/d).string();}
    Require(!n["camera_undistortions"]&&!n["model_calibrations"],"Legacy camera configuration; migrate runtime.yaml",ErrorCode::InvalidConfig);
    for(auto item:n["cameras"]) {
        BEVFusionDetCameraConfig a;a.camera_id=item["id"].as<std::string>();
        if(std::find(c.disabled_camera_ids.begin(),c.disabled_camera_ids.end(),a.camera_id)!=c.disabled_camera_ids.end()){c.cameras.push_back(a);continue;}
        config_yaml::Keys(item,{"id","T_ego_from_camera","source","preprocessing","native_calibration"});
        auto src=item["source"];auto pre=item["preprocessing"];
        config_yaml::Keys(src,{"model","width","height","intrinsic","distortion"});
        config_yaml::Keys(pre,{"undistort","crop","resize","normalize"});
        a.source.width=src["width"].as<unsigned>();a.source.height=src["height"].as<unsigned>();
        auto model=src["model"].as<std::string>();
        Require(model=="pinhole"||model=="opencv_fisheye","Unsupported source camera model",ErrorCode::InvalidConfig);
        a.source.model=model=="pinhole"?BEVFusionDetCameraModel::Pinhole:BEVFusionDetCameraModel::OpenCVFisheye;
        if(item["native_calibration"]) {
            Require(!item["T_ego_from_camera"]&&!src["intrinsic"]&&model=="pinhole","Native calibration requires pinhole source and no duplicate intrinsic/pose",ErrorCode::InvalidConfig);
            BEVFusionDetCameraCalibration native;auto v=item["native_calibration"];
            config_yaml::Keys(v,{"cam2img","cam2lidar","lidar2img"});
            ReadArray(v["cam2img"],native.cam2img);ReadArray(v["cam2lidar"],native.cam2lidar);ReadArray(v["lidar2img"],native.lidar2img);
            a.native_calibration=native;
            a.source.intrinsic={native.cam2img[0],native.cam2img[5],native.cam2img[2],native.cam2img[6]};
        } else {
            a.T_ego_from_camera=Pose(item["T_ego_from_camera"]);ReadArray(src["intrinsic"],a.source.intrinsic);
        }
        if(model=="opencv_fisheye")ReadArray(src["distortion"],a.source.distortion);
        else Require(!src["distortion"],"Pinhole source cannot specify distortion",ErrorCode::InvalidConfig);
        if(auto v=pre["undistort"]) {
            config_yaml::Keys(v,{"width","height","intrinsic","balance","fov_scale","border_rgb"});
            BEVFusionDetUndistort u;u.width=v["width"].as<unsigned>();u.height=v["height"].as<unsigned>();
            if(v["intrinsic"]){std::array<double,4> k;ReadArray(v["intrinsic"],k);u.intrinsic=k;}
            if(v["balance"])u.balance=v["balance"].as<double>();
            if(v["fov_scale"])u.fov_scale=v["fov_scale"].as<double>();
            if(v["border_rgb"]){std::array<int,3> rgb;ReadArray(v["border_rgb"],rgb);
                for(int i=0;i<3;++i){Require(rgb[i]>=0&&rgb[i]<=255,"Invalid border_rgb",ErrorCode::InvalidConfig);u.border_rgb[i]=static_cast<std::uint8_t>(rgb[i]);}}
            a.preprocessing.undistort=u;
        }
        if(auto v=pre["crop"]) {config_yaml::Keys(v,{"left","top","width","height"});a.preprocessing.crop=BEVFusionDetCrop{v["left"].as<unsigned>(),v["top"].as<unsigned>(),v["width"].as<unsigned>(),v["height"].as<unsigned>()};}
        config_yaml::Keys(pre["resize"],{"width","height","interpolation","antialias"});
        config_yaml::Keys(pre["normalize"],{"mean","std"});
        auto resize=pre["resize"];a.preprocessing.resize.width=resize["width"].as<unsigned>();a.preprocessing.resize.height=resize["height"].as<unsigned>();
        Require(resize["interpolation"].as<std::string>()=="bilinear","Only fused bilinear sampling supported",ErrorCode::InvalidConfig);
        if(resize["antialias"])a.preprocessing.resize.antialias=resize["antialias"].as<bool>();
        ReadArray(pre["normalize"]["mean"],a.preprocessing.normalize.mean);
        ReadArray(pre["normalize"]["std"],a.preprocessing.normalize.stddev);
        c.cameras.push_back(a);
    }
    ValidateConfig(c,Contract(c.model));
    return c;
}
void ValidateConfig(const BEVFusionDetConfig& c,const Model& m) {
    Require(c.device_id>=0 && !c.point_cloud_frame_id.empty()&&!c.ego_frame_id.empty()&&c.max_time_delta_ns>=0,"Invalid device/frame/time config",ErrorCode::InvalidConfig);
    Require(std::isfinite(c.score_threshold)&&c.score_threshold>=0.0f&&c.score_threshold<=1.0f,
            "score_threshold must be finite and in [0,1]",ErrorCode::InvalidConfig);
    Mat4 t=Transform(c.T_ego_from_point_cloud);
    Require(std::abs(t(2,0))<1e-5 && std::abs(t(2,1))<1e-5 && std::abs(t(0,2))<1e-5 && std::abs(t(1,2))<1e-5 && t(2,2)>.99999,"T_ego_from_point_cloud must preserve upright boxes",ErrorCode::InvalidConfig);
    std::set<std::string> disabled,cal;
    for(auto id:c.disabled_camera_ids) Require(std::find(m.slots.begin(),m.slots.end(),id)!=m.slots.end() && disabled.insert(id).second,"Unknown/duplicate disabled camera",ErrorCode::InvalidConfig);
    Require(disabled.size()<m.slots.size(),"At least one camera required",ErrorCode::InvalidConfig);
    for(const auto& a:c.cameras) {
        Require(std::find(m.slots.begin(),m.slots.end(),a.camera_id)!=m.slots.end() && cal.insert(a.camera_id).second,"Unknown/duplicate calibration: "+a.camera_id,ErrorCode::InvalidConfig);
        if(disabled.count(a.camera_id))continue;
        if(a.native_calibration) {
            const auto& native=*a.native_calibration;
            using RowMat=Eigen::Matrix<float,4,4,Eigen::RowMajor>;
            Mat4 k=Eigen::Map<const RowMat>(native.cam2img.data()),cl=Eigen::Map<const RowMat>(native.cam2lidar.data()),li=Eigen::Map<const RowMat>(native.lidar2img.data());
            Require(a.source.model==BEVFusionDetCameraModel::Pinhole&&k.allFinite()&&cl.allFinite()&&li.allFinite()&&k(0,0)>0&&k(1,1)>0,"Invalid native calibration",ErrorCode::InvalidConfig);
            Require(k(0,1)==0&&k(1,0)==0&&k(2,0)==0&&k(2,1)==0&&k(2,2)==1&&k(0,3)==0&&k(1,3)==0&&k(2,3)==0,"Only zero-skew pinhole intrinsic supported",ErrorCode::InvalidConfig);
            Require((k.row(3)-Eigen::RowVector4f(0,0,0,1)).norm()<1e-6 && (cl.row(3)-Eigen::RowVector4f(0,0,0,1)).norm()<1e-6 && (li.row(3)-Eigen::RowVector4f(0,0,0,1)).norm()<1e-6,"Calibration must be homogeneous",ErrorCode::InvalidConfig);
            Require(std::abs(cl.block<3,3>(0,0).determinant()-1)<1e-4 && (cl.block<3,3>(0,0).transpose()*cl.block<3,3>(0,0)-Eigen::Matrix3f::Identity()).norm()<1e-4,"Model extrinsic must be rigid",ErrorCode::InvalidConfig);
            Require((k*cl.inverse()-li).cwiseAbs().maxCoeff()<.002,"Inconsistent projection matrices",ErrorCode::InvalidConfig);
            Require(a.source.intrinsic==std::array<double,4>{k(0,0),k(1,1),k(0,2),k(1,2)},"Native source intrinsic mismatch",ErrorCode::InvalidConfig);
        }else (void)Transform(a.T_ego_from_camera);
        Require(a.preprocessing.resize.width==static_cast<unsigned>(m.spec.image[1])&&a.preprocessing.resize.height==static_cast<unsigned>(m.spec.image[0]),"Resize/Engine shape mismatch: "+a.camera_id,ErrorCode::InvalidConfig);
    }
    for(auto id:m.slots) Require(disabled.count(id)||cal.count(id),"Missing camera calibration: "+id,ErrorCode::InvalidConfig);
}
}

namespace perception {
Status LoadBEVFusionDetConfig(const std::string& path,BEVFusionDetConfig& result) {
    return LoadBEVFusionDetConfig(path,result,{});
}
Status LoadBEVFusionDetConfig(const std::string& path,BEVFusionDetConfig& result,const std::string& section) {
    try {auto next=bevfusion_det::ReadConfig(path,section);result=std::move(next);return {};}
    catch(const bevfusion_det::Failure& e){return {e.code,e.what()};}
    catch(const std::bad_alloc&){return {ErrorCode::OutOfMemory,"BEVFusionDet config allocation failed"};}
    catch(const std::exception& e){return {ErrorCode::InvalidConfig,e.what()};}
}
} // namespace perception
