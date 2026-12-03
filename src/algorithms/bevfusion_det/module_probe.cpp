#include "model.hpp"
#include "engine.hpp"
#include "kernels.hpp"
#include "common/cuda.hpp"
#include <onnx-parser.hpp>
#include <spconv/engine.hpp>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace perception::bevfusion_det {
using gpu::DeviceScope;
using gpu::DeviceBytes;
namespace fs=std::filesystem;
// Private module diagnostic entry; hidden from the SDK public ABI;
// not declared in public headers and never used by Infer.
int ProbeModules(const std::string& package,const fs::path& reference,const fs::path& output,int device) {
    auto model=LoadModel(package);Require(!fs::exists(output),"Probe output exists");fs::create_directories(output);
    DeviceScope selected(device);cudaStream_t stream=nullptr;PERCEPTION_CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    auto read=[&](const std::string& name,std::size_t bytes){std::vector<char> v(bytes);std::ifstream f(reference/(name+".bin"),std::ios::binary|std::ios::ate);Require(bool(f)&&f.tellg()==std::streampos(bytes),"Invalid probe input: "+name);f.seekg(0);f.read(v.data(),v.size());Require(bool(f),"Truncated probe input");return v;};
    auto save=[&](const std::string& n,const std::vector<float>& a,const std::vector<std::int64_t>& shape){SaveNpy(output/(n+".npy"),a.data(),shape,"<f4");};
    try {
        EnsureTensorRTPlugins();
        auto sparse=spconv::load_engine_from_onnx(model.files.at("lidar_sparse"),spconv::Precision::Float16,false,false,false,10000,stream);Require(bool(sparse),"Sparse probe load failed");
        auto size=fs::file_size(reference/"voxel_features.bin")/20;Require(size>0&&size<=160000,"Invalid probe voxel count");
        auto means=read("voxel_features",size*20),coors=read("coors",size*16);std::vector<Eigen::half> half(size*5);
        for(std::size_t i=0;i<half.size();++i){float v;std::memcpy(&v,means.data()+4*i,4);half[i]=Eigen::half(v);}
        DeviceBytes input,indices,bev;input.Reserve(half.size()*2);indices.Reserve(coors.size());bev.Reserve(256*40*60*4);
        PERCEPTION_CUDA(cudaMemcpyAsync(input.data(),half.data(),half.size()*2,cudaMemcpyHostToDevice,stream));PERCEPTION_CUDA(cudaMemcpyAsync(indices.data(),coors.data(),coors.size(),cudaMemcpyHostToDevice,stream));
        sparse->input(0)->features().reference(input.data(),{static_cast<std::int64_t>(size),5},spconv::DataType::Float16,true);
        sparse->input(0)->indices().reference(indices.data(),{static_cast<std::int64_t>(size),4},spconv::DataType::Int32,true);sparse->input(0)->set_grid_size({41,320,480});sparse->forward(stream);
        auto& f=sparse->output(0)->features();Require(f.device()&&f.dtype()==spconv::DataType::Float16&&f.bytes()>=256*40*60*2,"Bad sparse probe output");
        HalfToFloat(f.ptr(),bev.as<float>(),256*40*60,stream);std::vector<float> host(256*40*60);PERCEPTION_CUDA(cudaMemcpyAsync(host.data(),bev.data(),host.size()*4,cudaMemcpyDeviceToHost,stream));PERCEPTION_CUDA(cudaStreamSynchronize(stream));save("lidar_bev",host,{1,256,40,60});
        for(const std::string id:{"camera","bev_features","query_decoder"}) {
            Engine e(model.files.at(id),model.manifest["graphs"][id]);std::vector<std::vector<char>> storage;
            for(auto& p:e.ports)if(p.second.input){storage.push_back(read(p.first,p.second.bytes));e.Upload(p.first,storage.back().data(),stream);}
            e.Run(stream);for(auto& p:e.ports)if(!p.second.input){auto a=e.Download(p.first,stream);save(id+"."+p.first,a,p.second.shape);}
        }
        // Pooling in isolation uses ORIGINAL geometry, features and probabilities.
        auto geo=read("geometry",5*58*28*48*3*4),mask=read("camera_mask",20);
        std::vector<float> g(geo.size()/4),m(5);std::memcpy(g.data(),geo.data(),geo.size());std::memcpy(m.data(),mask.data(),20);auto plan=MakePoolPlan(g,m);
        auto feature=read("camera_features",5*80*28*48*4),depth=read("depth_probabilities",5*58*28*48*4);
        DeviceBytes pf,pd,pi,ps,pr,po;pf.Reserve(feature.size());pd.Reserve(depth.size());pi.Reserve(plan.order.size()*4);ps.Reserve(plan.starts.size()*4);pr.Reserve(plan.ranks.size()*4);po.Reserve(80*80*120*4);
        PERCEPTION_CUDA(cudaMemcpyAsync(pf.data(),feature.data(),feature.size(),cudaMemcpyHostToDevice,stream));PERCEPTION_CUDA(cudaMemcpyAsync(pd.data(),depth.data(),depth.size(),cudaMemcpyHostToDevice,stream));
        PERCEPTION_CUDA(cudaMemcpyAsync(pi.data(),plan.order.data(),plan.order.size()*4,cudaMemcpyHostToDevice,stream));PERCEPTION_CUDA(cudaMemcpyAsync(ps.data(),plan.starts.data(),plan.starts.size()*4,cudaMemcpyHostToDevice,stream));PERCEPTION_CUDA(cudaMemcpyAsync(pr.data(),plan.ranks.data(),plan.ranks.size()*4,cudaMemcpyHostToDevice,stream));PERCEPTION_CUDA(cudaMemsetAsync(po.data(),0,80*80*120*4,stream));
        Pool(pf.as<float>(),pd.as<float>(),pi.as<int>(),ps.as<int>(),pr.as<int>(),plan.ranks.size(),po.as<float>(),stream);host.resize(80*80*120);PERCEPTION_CUDA(cudaMemcpyAsync(host.data(),po.data(),host.size()*4,cudaMemcpyDeviceToHost,stream));PERCEPTION_CUDA(cudaStreamSynchronize(stream));save("camera_bev",host,{1,80,80,120});
        sparse.reset();PERCEPTION_CUDA(cudaStreamSynchronize(stream));PERCEPTION_CUDA(cudaStreamDestroy(stream));return 0;
    }catch(...){(void)cudaStreamSynchronize(stream);(void)cudaStreamDestroy(stream);throw;}
}

} // namespace perception::bevfusion_det
