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

Model LoadModel(const std::string& path) {
    Model m;m.root=fs::absolute(fs::path(path)).parent_path();m.manifest=Read(path);const auto& n=m.manifest;
    // The runtime consumes a model configuration, not a sealed release package.
    // Optional export provenance, checksums and validation reports are not used.
    Require(n["kind"].as<std::string>()=="bevfusion_det" && n["deployment_format_version"].as<int>()==2,
            "Expected BEVFusionDet deployment format 2; V1 is unsupported",ErrorCode::InvalidConfig);
    m.spec=ReadSpec(n["model_spec"]);
    Require(n["graphs"] && n["graphs"].IsMap() && n["graphs"].size()==4,"Expected four V2 graphs",ErrorCode::InvalidConfig);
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

    const auto expected=ExpectedGraphs(m.spec);
    for(const auto& graph:expected)for(bool input:{true,false}) {
        auto actual=n["graphs"][graph.first][input?"inputs":"outputs"];
        const auto& ports=input?graph.second.inputs:graph.second.outputs;
        Require(actual.size()==ports.size(),"Unexpected graph ports: "+graph.first,ErrorCode::InvalidConfig);
        for(const auto& port:ports){auto p=actual[port.first];
            Require(p&&p["dtype"].as<std::string>()==port.second.dtype&&p["shape"].as<std::vector<std::int64_t>>()==port.second.shape,"Port/spec mismatch: "+graph.first+"."+port.first,ErrorCode::InvalidConfig);
        }
    }
    Require(m.query_inputs==std::map<std::string,std::string>{{"features","features"},{"local_scores","local_scores"}},"Unsupported query connection mapping",ErrorCode::InvalidConfig);
    Require(n["classes"].size()==std::size_t(m.spec.classes),"Class count/spec mismatch",ErrorCode::InvalidConfig);
    for(int i=0;i<m.spec.classes;++i){auto c=n["classes"][i];Require(c["id"].as<int>()==i&&c["name"].as<std::string>()==m.spec.class_names[i],"Class table/spec mismatch",ErrorCode::InvalidConfig);m.classes.push_back({i,m.spec.class_names[i]});}
    m.slots=n["cameras"]["slots"].as<std::vector<std::string>>();
    Require(m.slots==m.spec.slots,"Camera table/spec mismatch",ErrorCode::InvalidConfig);
    m.sparse_contract=LoadSparseContract(m.files.at("lidar_sparse"),m.spec);
    return m;
}
BEVFusionDetConfig ReadConfig(const std::string& path) {
    auto n=Read(path);BEVFusionDetConfig c;
    Require(!n["model_frame_id"]&&!n["T_ego_from_lidar"],
            "Legacy frame fields: model_frame_id -> point_cloud_frame_id, T_ego_from_lidar -> T_ego_from_point_cloud; "
            "migrate explicitly: python3 tools/bevfusion_det/migrate_bevfusion_det_runtime.py --runtime OLD --output NEW",
            ErrorCode::InvalidConfig);
    Require(n["point_cloud_frame_id"]&&n["ego_frame_id"]&&n["T_ego_from_point_cloud"],
            "Required frame fields: point_cloud_frame_id, ego_frame_id, T_ego_from_point_cloud",ErrorCode::InvalidConfig);
    auto base=fs::absolute(fs::path(path)).parent_path();auto p=fs::path(n["model_config"].as<std::string>());c.model_config_path=(p.is_absolute()?p:base/p).lexically_normal().string();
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
        auto src=item["source"];auto pre=item["preprocessing"];
        a.source.width=src["width"].as<unsigned>();a.source.height=src["height"].as<unsigned>();
        auto model=src["model"].as<std::string>();
        Require(model=="pinhole"||model=="opencv_fisheye","Unsupported source camera model",ErrorCode::InvalidConfig);
        a.source.model=model=="pinhole"?BEVFusionDetCameraModel::Pinhole:BEVFusionDetCameraModel::OpenCVFisheye;
        if(item["native_calibration"]) {
            Require(!item["T_ego_from_camera"]&&!src["intrinsic"]&&model=="pinhole","Native calibration requires pinhole source and no duplicate intrinsic/pose",ErrorCode::InvalidConfig);
            BEVFusionDetCameraCalibration native;auto v=item["native_calibration"];
            ReadArray(v["cam2img"],native.cam2img);ReadArray(v["cam2lidar"],native.cam2lidar);ReadArray(v["lidar2img"],native.lidar2img);
            a.native_calibration=native;
            a.source.intrinsic={native.cam2img[0],native.cam2img[5],native.cam2img[2],native.cam2img[6]};
        } else {
            a.T_ego_from_camera=Pose(item["T_ego_from_camera"]);ReadArray(src["intrinsic"],a.source.intrinsic);
        }
        if(model=="opencv_fisheye")ReadArray(src["distortion"],a.source.distortion);
        else Require(!src["distortion"],"Pinhole source cannot specify distortion",ErrorCode::InvalidConfig);
        if(auto v=pre["undistort"]) {
            BEVFusionDetUndistort u;u.width=v["width"].as<unsigned>();u.height=v["height"].as<unsigned>();
            if(v["intrinsic"]){std::array<double,4> k;ReadArray(v["intrinsic"],k);u.intrinsic=k;}
            if(v["balance"])u.balance=v["balance"].as<double>();
            if(v["fov_scale"])u.fov_scale=v["fov_scale"].as<double>();
            if(v["border_rgb"]){std::array<int,3> rgb;ReadArray(v["border_rgb"],rgb);
                for(int i=0;i<3;++i){Require(rgb[i]>=0&&rgb[i]<=255,"Invalid border_rgb",ErrorCode::InvalidConfig);u.border_rgb[i]=static_cast<std::uint8_t>(rgb[i]);}}
            a.preprocessing.undistort=u;
        }
        if(auto v=pre["crop"])a.preprocessing.crop=BEVFusionDetCrop{v["left"].as<unsigned>(),v["top"].as<unsigned>(),v["width"].as<unsigned>(),v["height"].as<unsigned>()};
        auto resize=pre["resize"];a.preprocessing.resize.width=resize["width"].as<unsigned>();a.preprocessing.resize.height=resize["height"].as<unsigned>();
        Require(resize["interpolation"].as<std::string>()=="bilinear","Only fused bilinear sampling supported",ErrorCode::InvalidConfig);
        if(resize["antialias"])a.preprocessing.resize.antialias=resize["antialias"].as<bool>();
        ReadArray(pre["normalize"]["mean"],a.preprocessing.normalize.mean);
        ReadArray(pre["normalize"]["std"],a.preprocessing.normalize.stddev);
        c.cameras.push_back(a);
    }return c;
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
