#include "algorithms/centerpoint_voxel/core.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <cstdlib>
#define CHECK(x) do {if(!(x)){std::cerr<<__LINE__<<": "<<#x<<'\n';return 1;}}while(false)
using namespace perception;
namespace {
struct Temp {
    std::filesystem::path dir;
    Temp() {char p[]="/tmp/perception-config-XXXXXX";const auto* d=mkdtemp(p);if(!d)throw std::runtime_error("mkdtemp failed");dir=d;}
    ~Temp(){std::error_code e;std::filesystem::remove_all(dir,e);}
    std::string write(const std::string& name,const std::string& text){auto p=dir/name;std::ofstream out(p);out<<text;if(!out)throw std::runtime_error("write failed");return p.string();}
};
}
int main(int argc,char** argv) {
    CHECK(argc==2);std::ifstream in(argv[1]);CHECK(bool(in));std::ostringstream text;text<<in.rdbuf();
    Temp tmp;auto path=tmp.write("model.yaml",text.str());centerpoint::Model model;
    CHECK(centerpoint::LoadModel(path,model).ok());
    CHECK(model.tasks.size()==6 && model.features[4].name=="has_intensity" && !model.physical_velocity);
    CHECK(model.sparse_onnx==(tmp.dir/"assets/centerpoint.scn.onnx").string());
    CHECK(model.tasks[0].tensors[0]=="out4" && model.tasks[0].labels[1]==2);
    const auto initial=model.sparse_onnx;
    for(const auto& suffix:{"\nunknown_key: 1\n","\nkind: centerpoint_voxel\n"}) {
        CHECK(centerpoint::LoadModel(tmp.write("bad.yaml",text.str()+suffix),model).code==ErrorCode::InvalidConfig);
        CHECK(model.sparse_onnx==initial);
    }
    auto malformed=text.str();auto offset=malformed.find("velocity_semantics: unavailable");CHECK(offset!=std::string::npos);
    malformed.replace(offset,std::string("velocity_semantics: unavailable").size(),"velocity_semantics: relative");
    CHECK(!centerpoint::LoadModel(tmp.write("bad.yaml",malformed),model).ok() && model.sparse_onnx==initial);
    CenterPointVoxelConfig c;
    CHECK(LoadCenterPointVoxelConfig(tmp.write("deploy.yaml","model_config_path: model.yaml\ndevice_id: 2\nscore_threshold: 0.7\n"),c).ok());
    CHECK(c.model_config_path==path && c.device_id==2 && *c.score_threshold==0.7f);
    CHECK(!LoadCenterPointVoxelConfig(tmp.write("deploy.yaml","model_config_path: model.yaml\ndevice_id: -1\n"),c).ok() && c.device_id==2);
    CHECK(!LoadCenterPointVoxelConfig(tmp.write("deploy.yaml","model_config_path: model.yaml\nscore_threshold: .nan\n"),c).ok());
    CHECK(!LoadCenterPointVoxelConfig(tmp.write("deploy.yaml","model_config_path: model.yaml\nmodel_config_path: other.yaml\n"),c).ok());
    CHECK(!LoadCenterPointVoxelConfig((tmp.dir/"missing.yaml").string(),c).ok() && c.model_config_path==path);
    CHECK(!centerpoint::LoadModel(tmp.write("legacy.yaml","model: {runtime_backend: centerpoint_voxel}\n"),model).ok());
    std::cout<<"strict YAML schema, resolution and failure atomicity passed\n";
}
