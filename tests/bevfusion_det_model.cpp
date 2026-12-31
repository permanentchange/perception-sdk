#include "bevfusion_det_fixture.hpp"
#include "algorithms/bevfusion_det/model.hpp"
#include <onnx/onnx-ml.pb.h>
#include <fstream>
#include <yaml-cpp/yaml.h>
#include <chrono>
#include <iostream>
#include <limits>
#define CHECK(x) do{if(!(x))throw std::runtime_error(#x);}while(false)
using namespace perception;
using namespace perception::bevfusion_det;
namespace fs=std::filesystem;
template<class T>void Values(YAML::Node n,const std::string& key,const T& values){for(auto v:values)n[key].push_back(v);}
YAML::Node Spec(const ModelSpec& s){
    YAML::Node n(YAML::NodeType::Map);
    Values(n,"point_cloud_range",s.point_range);Values(n,"post_center_range",s.post_range);Values(n,"voxel_size",s.voxel);Values(n,"dbound",s.dbound);Values(n,"pc_range",s.pc_range);
    Values(n,"grid_size",s.grid);Values(n,"sparse_shape",s.sparse_shape);Values(n,"image_size",s.image);Values(n,"feature_size",s.feature);Values(n,"bev_shape",s.bev);Values(n,"max_voxels",s.max_voxels);Values(n,"sparse_dense_shape",s.sparse_dense);
    for(const auto& b:s.pool_bounds){YAML::Node row;for(auto v:b)row.push_back(v);n["pool_bounds"].push_back(row);}
    n["point_features"]=5;n["num_views"]=s.views;n["camera_channels"]=s.camera_channels;n["num_classes"]=s.classes;n["num_queries"]=s.queries;n["hidden_channels"]=s.hidden;n["lidar_channels"]=s.lidar_channels;n["max_points"]=s.max_points;n["out_size_factor"]=s.stride;n["nms_kernel_size"]=s.nms_kernel;n["score_threshold"]=s.score_threshold;
    Values(n,"classes",s.class_names);Values(n,"camera_slots",s.slots);auto axes=n["frustum_axes"];Values(axes,"x",s.frustum_x);Values(axes,"y",s.frustum_y);Values(axes,"depth",s.frustum_depth);return n;
}
void Integer(onnx::NodeProto* n,const char* key,int v){auto* a=n->add_attribute();a->set_name(key);a->set_type(onnx::AttributeProto::INT);a->set_i(v);}
void String(onnx::NodeProto* n,const char* key,const char* v){auto* a=n->add_attribute();a->set_name(key);a->set_type(onnx::AttributeProto::STRING);a->set_s(v);}
void List(onnx::NodeProto* n,const char* key,std::initializer_list<int> values){auto* a=n->add_attribute();a->set_name(key);a->set_type(onnx::AttributeProto::INTS);for(auto v:values)a->add_ints(v);}
onnx::ModelProto Sparse(){
    onnx::ModelProto m;m.set_ir_version(8);auto* g=m.mutable_graph();g->set_name("nondefault");g->add_input()->set_name("input");g->add_output()->set_name("output");
    for(int i=0;i<2;++i){auto* n=g->add_node();n->set_name("conv"+std::to_string(i));n->set_op_type("SparseConvolution");n->add_input(i?"one":"input");n->add_input("weight");n->add_input("bias");n->add_output(i?"two":"one");
        Integer(n,"ndim",3);Integer(n,"groups",1);Integer(n,"inverse",0);Integer(n,"transposed",0);Integer(n,"in_channels",i?2:5);Integer(n,"out_channels",2);Integer(n,"subm",0);Integer(n,"output_bound",32);
        String(n,"precision","fp16");String(n,"output_precision","fp16");List(n,"output_padding",{0,0,0});List(n,"dilation",{1,1,1});List(n,"padding",{0,0,0});
        if(i){List(n,"input_spatial_shape",{3,12,20});List(n,"output_spatial_shape",{2,6,10});List(n,"kernel_size",{2,2,2});List(n,"stride",{1,2,2});}
        else {List(n,"input_spatial_shape",{5,12,20});List(n,"output_spatial_shape",{3,12,20});List(n,"kernel_size",{3,1,1});List(n,"stride",{1,1,1});}}
    auto* n=g->add_node();n->set_name("scatter");n->set_op_type("ScatterDense");n->add_input("two");n->add_output("dense");String(n,"format","zyx");String(n,"output_layout","NCHW");List(n,"input_spatial_shape",{2,6,10});List(n,"output_shape",{1,2,2,6,10});
    n=g->add_node();n->set_name("fold");n->set_op_type("Reshape");n->add_input("dense");n->add_output("output");List(n,"dims",{1,4,6,10});return m;
}
template<class F>void Reject(F f,ErrorCode code){try{f();}catch(const Failure& e){CHECK(e.code==code);return;}catch(const std::exception&){CHECK(code==ErrorCode::InvalidConfig);return;}throw std::runtime_error("invalid manifest/topology accepted");}
YAML::Node Runtime() {
    YAML::Node runtime;
    runtime["point_cloud_frame_id"]="sensor_points";runtime["ego_frame_id"]="vehicle";
    Values(runtime,"T_ego_from_point_cloud",std::array<double,7>{2,1,.5,std::sqrt(.5),0,0,std::sqrt(.5)});
    for(const auto* id:{"left","right"}) {
        YAML::Node camera;camera["id"]=id;
        Values(camera,"T_ego_from_camera",std::array<double,7>{0,0,0,1,0,0,0});
        camera["source"]["model"]="pinhole";camera["source"]["width"]=16;camera["source"]["height"]=9;
        Values(camera["source"],"intrinsic",std::array<double,4>{10,10,8,4});
        auto resize=camera["preprocessing"]["resize"];resize["width"]=12;resize["height"]=8;resize["interpolation"]="bilinear";
        Values(camera["preprocessing"]["normalize"],"mean",std::array<float,3>{1,2,3});
        Values(camera["preprocessing"]["normalize"],"std",std::array<float,3>{2,4,8});
        runtime["cameras"].push_back(camera);
    }
    return runtime;
}
void WriteConfig(const fs::path& path,const YAML::Node& model,const YAML::Node& runtime) {
    YAML::Node root;root["schema_version"]=2;root["kind"]="bevfusion_det";root["model"]=model;root["runtime"]=runtime;
    std::ofstream file(path);file<<root;
}
void FrameConfig(const fs::path& root,const YAML::Node& model) {
    const auto path=root/"config.yaml";auto runtime=Runtime();const auto original=YAML::Clone(runtime);
    auto write=[&]{WriteConfig(path,model,runtime);};write();
    BEVFusionDetConfig config;CHECK(LoadBEVFusionDetConfig(path.string(),config).ok());
    CHECK(config.point_cloud_frame_id=="sensor_points"&&config.ego_frame_id=="vehicle");
    CHECK(config.T_ego_from_point_cloud.translation.x==2&&config.T_ego_from_point_cloud.translation.z==.5);
    CHECK(config.model.graphs.at("camera").file==(root/"camera.engine").string());
    for(const auto* key:{"point_cloud_frame_id","ego_frame_id","T_ego_from_point_cloud"}) {
        runtime=YAML::Clone(original);runtime.remove(key);write();
        CHECK(!LoadBEVFusionDetConfig(path.string(),config).ok() && config.ego_frame_id=="vehicle");
    }
    for(const auto* legacy:{"model_frame_id","T_ego_from_lidar"}) {
        runtime=YAML::Clone(original);runtime[legacy]="legacy";write();
        CHECK(!LoadBEVFusionDetConfig(path.string(),config).ok() && config.ego_frame_id=="vehicle");
    }
    runtime=YAML::Clone(original);write();
    {std::ofstream file(path,std::ios::app);file<<"\nkind: duplicate\n";}
    CHECK(!LoadBEVFusionDetConfig(path.string(),config).ok() && config.ego_frame_id=="vehicle");
}

int main(){const auto root=fs::temp_directory_path()/("bev-v2-contract-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));try{
    fs::create_directory(root);const auto s=SmallSpec();YAML::Node m;m["deployment_format_version"]=2;m["model_spec"]=Spec(s);Values(m["cameras"],"slots",s.slots);
    for(int i=0;i<s.classes;++i){YAML::Node c;c["id"]=i;c["name"]=s.class_names[i];m["classes"].push_back(c);}
    m["query_inputs"]["features"]="features";m["query_inputs"]["local_scores"]="local_scores";
    for(const auto& graph:ExpectedGraphs(s)){auto g=m["graphs"][graph.first];g["file"]=graph.first+".engine";g["format"]="tensorrt";std::ofstream(root/(graph.first+".engine"))<<"not loaded in parser test";
        for(bool input:{true,false})for(const auto& p:input?graph.second.inputs:graph.second.outputs){auto port=g[input?"inputs":"outputs"][p.first];port["dtype"]=p.second.dtype;Values(port,"shape",p.second.shape);}}
    m["graphs"]["lidar_sparse"]["file"]="sparse.onnx";m["graphs"]["lidar_sparse"]["format"]="libspconv";
    auto sparse=Sparse();auto write_sparse=[&]{std::ofstream f(root/"sparse.onnx",std::ios::binary);CHECK(sparse.SerializeToOstream(&f));};write_sparse();
    FrameConfig(root,m);auto write=[&]{WriteConfig(root/"config.yaml",m,Runtime());};write();auto loaded=LoadModel((root/"config.yaml").string());CHECK(loaded.spec.views==2&&loaded.spec.classes==3&&loaded.spec.queries==7&&loaded.sparse_contract.stages.size()==2);
    auto load=[&]{write();(void)LoadModel((root/"config.yaml").string());};
    m["deployment_format_version"]=1;Reject(load,ErrorCode::InvalidConfig);m["deployment_format_version"]=2;
    auto axes=YAML::Clone(m["model_spec"]["frustum_axes"]);m["model_spec"].remove("frustum_axes");Reject(load,ErrorCode::InvalidConfig);m["model_spec"]["frustum_axes"]=axes;
    m["graphs"]["camera"]["inputs"]["images"]["shape"][2]=12;Reject(load,ErrorCode::InvalidConfig);m["graphs"]["camera"]["inputs"]["images"]["shape"][2]=8;
    m["model_spec"]["norm_mean"][0]=17;load(); // unused legacy metadata
    write();for(auto& a:*sparse.mutable_graph()->mutable_node(0)->mutable_attribute())if(a.name()=="output_bound")a.set_i(0);write_sparse();Reject(load,ErrorCode::ModelLoadFailed);
    sparse=Sparse();for(auto& a:*sparse.mutable_graph()->mutable_node(1)->mutable_attribute())if(a.name()=="transposed")a.set_i(1);write_sparse();Reject(load,ErrorCode::ModelLoadFailed);
    sparse=Sparse();sparse.mutable_graph()->mutable_node(3)->mutable_attribute(0)->set_ints(1,5);write_sparse();Reject(load,ErrorCode::ModelLoadFailed);
    sparse=Sparse();auto* residual=sparse.mutable_graph()->mutable_node(1);residual->set_op_type("Add");residual->clear_input();residual->add_input("one");residual->add_input("input");write_sparse();Reject(load,ErrorCode::ModelLoadFailed);
    sparse=Sparse();for(auto& a:*sparse.mutable_graph()->mutable_node(0)->mutable_attribute())if(a.name()=="output_bound")a.set_i(INT32_MAX);write_sparse();Reject(load,ErrorCode::ModelLoadFailed);
    sparse=Sparse();write_sparse();load();fs::remove_all(root);std::cout<<"PASS V2-only C++ manifest, ports, numerics and actual ONNX topology gates\n";return 0;
}catch(const std::exception& e){std::error_code ignored;fs::remove_all(root,ignored);std::cerr<<e.what()<<'\n';return 1;}}
