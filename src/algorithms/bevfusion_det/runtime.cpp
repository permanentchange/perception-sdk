#include "model.hpp"
#include "kernels.hpp"
#include "static_plan.hpp"
#include "workspace.hpp"
#include "image_preprocess.hpp"
#include "gpu_profiling.hpp"
#include "algorithms/centerpoint_voxel/gpu.hpp"
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <onnx-parser.hpp>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <mutex>
#include <numeric>
#include <set>

namespace perception::bevfusion_det {
using centerpoint::DeviceScope;
using centerpoint::DeviceBytes;
using centerpoint::CudaFailure;
namespace fs=std::filesystem;
namespace {
class Logger : public nvinfer1::ILogger {
public:
    void log(Severity s,const char* text) noexcept override {
        if(s<=Severity::kERROR) {try{std::lock_guard<std::mutex> guard(mutex);error=text;}catch(...) {}}
    }
    std::string Error(){std::lock_guard<std::mutex> guard(mutex);return error;}
private:
    std::mutex mutex;std::string error;
};
Logger& PluginLogger(){static Logger logger;return logger;}
void Plugins(){static std::once_flag flag;std::call_once(flag,[]{Require(initLibNvInferPlugins(&PluginLogger(),""),"TensorRT plugins failed",ErrorCode::ModelLoadFailed);});}
struct Port {DeviceBytes storage;std::vector<std::int64_t> shape;std::string dtype;bool input;std::size_t bytes;};
class Engine {
    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
public:
    std::map<std::string,Port> ports;
    Engine(const std::string& file,const YAML::Node& graph) {
        std::ifstream in(file,std::ios::binary|std::ios::ate);Require(bool(in),"Cannot read engine",ErrorCode::ModelLoadFailed);
        auto bytes=in.tellg();Require(bytes>0 && bytes<1024LL*1024*1024,"Invalid engine size",ErrorCode::ModelLoadFailed);
        std::vector<char> data(bytes);in.seekg(0);in.read(data.data(),bytes);Require(bool(in),"Truncated engine",ErrorCode::ModelLoadFailed);
        runtime.reset(nvinfer1::createInferRuntime(logger));Require(bool(runtime),"TensorRT runtime failed",ErrorCode::ModelLoadFailed);
        engine.reset(runtime->deserializeCudaEngine(data.data(),data.size()));Require(bool(engine),"Deserialize failed: "+logger.Error(),ErrorCode::ModelLoadFailed);
        context.reset(engine->createExecutionContext());Require(bool(context),"Context failed",ErrorCode::ModelLoadFailed);
        Require(engine->getNbOptimizationProfiles()==1 && engine->getNbIOTensors()==int(graph["inputs"].size()+graph["outputs"].size()),"Engine port/profile count mismatch",ErrorCode::ModelLoadFailed);
        for(int i=0;i<engine->getNbIOTensors();++i) {
            std::string name=engine->getIOTensorName(i);bool input=engine->getTensorIOMode(name.c_str())==nvinfer1::TensorIOMode::kINPUT;
            auto spec=graph[input?"inputs":"outputs"][name];Require(bool(spec),"Unexpected engine port: "+name,ErrorCode::ModelLoadFailed);
            const auto type=engine->getTensorDataType(name.c_str());std::string dtype=type==nvinfer1::DataType::kFLOAT?"float32":type==nvinfer1::DataType::kINT64?"int64":"unsupported";
            Require(spec["dtype"].as<std::string>()==dtype,"Engine dtype mismatch: "+name,ErrorCode::ModelLoadFailed);
            Require(dtype!="unsupported","Unsupported engine dtype: "+name,ErrorCode::ModelLoadFailed);
            auto dims=engine->getTensorShape(name.c_str());std::vector<std::int64_t> shape;std::size_t size=1;
            for(int k=0;k<dims.nbDims;++k){Require(dims.d[k]>0,"Dynamic engine unsupported for BEVFusionDet",ErrorCode::ModelLoadFailed);shape.push_back(dims.d[k]);size*=dims.d[k];}
            Require(shape==spec["shape"].as<std::vector<std::int64_t>>() && engine->getTensorFormat(name.c_str())==nvinfer1::TensorFormat::kLINEAR && engine->getTensorLocation(name.c_str())==nvinfer1::TensorLocation::kDEVICE,"Engine shape/format mismatch: "+name,ErrorCode::ModelLoadFailed);
            auto& p=ports[name];p.shape=shape;p.dtype=dtype;p.input=input;p.bytes=size*(dtype=="int64"?8:4);p.storage.Reserve(p.bytes);
            Require(context->setTensorAddress(name.c_str(),p.storage.data()),"Bind failed",ErrorCode::ModelLoadFailed);
        }
    }
    void Expect(const std::string& name,bool input,const std::string& dtype,std::size_t elements) const {
        auto it=ports.find(name);
        Require(it!=ports.end()&&it->second.input==input&&it->second.dtype==dtype&&
                it->second.bytes==elements*(dtype=="int64"?8:4),
                "Incompatible inference tensor: "+name,ErrorCode::ModelLoadFailed);
    }
    void Run(cudaStream_t stream){Require(context->enqueueV3(stream),"TensorRT execution failed: "+logger.Error(),ErrorCode::InferenceFailed);CP_CUDA(cudaPeekAtLastError());}
    void Upload(const std::string& n,const void* data,cudaStream_t s) {auto& p=ports.at(n);CP_CUDA(cudaMemcpyAsync(p.storage.data(),data,p.bytes,cudaMemcpyHostToDevice,s));}
    void Download(const std::string& n,std::vector<float>& out,cudaStream_t s,
                  profiling::GpuProfiler* profile=nullptr,const char* stage="predictions_d2h") {
        auto& p=ports.at(n);
        Require(p.dtype=="float32","Download dtype mismatch",ErrorCode::InternalError);
        out.resize(p.bytes/4);
        const int token=profile?profile->Start(stage,s):-1;
        CP_CUDA(cudaMemcpyAsync(out.data(),p.storage.data(),p.bytes,cudaMemcpyDeviceToHost,s));
        if(profile)profile->Stop(token,s);
        CP_CUDA(cudaStreamSynchronize(s));
    }
    std::vector<float> Download(const std::string& n,cudaStream_t s,
                                profiling::GpuProfiler* profile=nullptr,const char* stage="predictions_d2h") {
        std::vector<float> out;
        // Diagnostic/probe callers own local storage; drain before unwinding it.
        try {Download(n,out,s,profile,stage);}
        catch(...) {(void)cudaStreamSynchronize(s);throw;}
        return out;
    }
    void Connect(Engine& from,const std::string& source,const std::string& target,cudaStream_t s) {
        auto& a=from.ports.at(source);auto& b=ports.at(target);Require(a.shape==b.shape&&a.dtype==b.dtype,"Connection mismatch",ErrorCode::InvalidState);
        CP_CUDA(cudaMemcpyAsync(b.storage.data(),a.storage.data(),b.bytes,cudaMemcpyDeviceToDevice,s));
    }
};
class Detector final : public IBEVFusionDet {
    profiling::GpuProfiler profile;
    BEVFusionDetConfig config;
    Model model;
    StaticCameraPlan camera_plan;
    Workspace workspace;
    cudaStream_t stream{nullptr};
    std::unique_ptr<Engine> camera,bev,query;
    std::unique_ptr<CudaImagePreprocessor> image_preprocessor;
    std::shared_ptr<spconv::Engine> sparse;
    DeviceBytes voxel_features,indices,pixels,depths,pool_ids,pool_starts,pool_ranks;
    std::uint64_t calls{0};bool invalid{false},lost{false};
    fs::path diagnostic;
    void Drain() noexcept {
        try {DeviceScope selected(config.device_id);if(stream)(void)cudaStreamSynchronize(stream);}catch(...){}
    }
    void Save(const std::string& name,const std::vector<float>& v,const std::vector<std::int64_t>& shape) {if(!diagnostic.empty())SaveNpy(diagnostic/(name+".npy"),v.data(),shape,"<f4");}
    void SaveEngine(Engine& e) {if(diagnostic.empty())return;for(auto& item:e.ports)if(!item.second.input){auto v=e.Download(item.first,stream);Save(item.first,v,item.second.shape);}}
    void Clear() noexcept {
        try {DeviceScope d(config.device_id);if(stream)(void)cudaStreamSynchronize(stream);query.reset();bev.reset();image_preprocessor.reset();camera.reset();sparse.reset();if(stream)(void)cudaStreamDestroy(stream);stream=nullptr;}catch(...){}
    }
public:
    Detector(const BEVFusionDetConfig& c,Model m):config(c),model(std::move(m)) {
        ValidateConfig(config,model);
        camera_plan=BuildStaticCameraPlan(config,model.slots);
        workspace.local_scores.resize(21600);workspace.query_ids.reserve(21600);
        try {
            int device_count=0;CP_CUDA(cudaGetDeviceCount(&device_count));Require(config.device_id<device_count,"Configured CUDA device does not exist",ErrorCode::InvalidConfig);
            DeviceScope selected(config.device_id);CP_CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
            // The backend uses TensorRT 10.3+ APIs. Let CUDA, libspconv and
            // TensorRT deserialization determine device/Engine compatibility.
            Require(getInferLibMajorVersion()==10&&getInferLibMinorVersion()>=3,
                    "BEVFusionDet requires TensorRT 10.3 or later within major 10",ErrorCode::ModelLoadFailed);
            Plugins();
            camera=std::make_unique<Engine>(model.files.at("camera"),model.manifest["graphs"]["camera"]);
            bev=std::make_unique<Engine>(model.files.at("bev_features"),model.manifest["graphs"]["bev_features"]);
            query=std::make_unique<Engine>(model.files.at("query_decoder"),model.manifest["graphs"]["query_decoder"]);
            // The graph is fixed-shape: check actual buffer sizes before any
            // host upload or custom CUDA kernel can access them.
            camera->Expect("images",true,"float32",5*3*224*384);
            camera->Expect("sparse_depth",true,"float32",5*224*384);
            camera->Expect("camera_mask",true,"float32",5);
            camera->Expect("camera_features",false,"float32",5*80*28*48);
            camera->Expect("depth_probabilities",false,"float32",5*58*28*48);
            bev->Expect("lidar_bev",true,"float32",256*40*60);
            bev->Expect("camera_bev",true,"float32",80*80*120);
            bev->Expect("local_scores",false,"float32",21600);
            query->Expect("query_ids",true,"int64",200);
            query->Expect("center",false,"float32",2*200);
            query->Expect("dim",false,"float32",3*200);
            query->Expect("height",false,"float32",200);
            query->Expect("rot",false,"float32",2*200);
            query->Expect("score",false,"float32",9*200);
            Require(std::count_if(camera->ports.begin(),camera->ports.end(),[](const auto& p){return p.second.input;})==3&&
                    std::count_if(bev->ports.begin(),bev->ports.end(),[](const auto& p){return p.second.input;})==2,
                    "Unexpected inference inputs",ErrorCode::ModelLoadFailed);
            for(const auto& connection:model.query_inputs) {
                const auto& a=bev->ports.at(connection.second);const auto& b=query->ports.at(connection.first);
                Require(!a.input&&b.input&&a.shape==b.shape&&a.dtype==b.dtype,
                        "Incompatible query connection: "+connection.first,ErrorCode::ModelLoadFailed);
            }
            for(const auto& port:query->ports)if(!port.second.input)
                workspace.predictions[port.first].resize(port.second.bytes/4);
            sparse=spconv::load_engine_from_onnx(model.files.at("lidar_sparse"),spconv::Precision::Float16,false,false,false,10000,stream);
            Require(sparse && sparse->num_input()==1 && sparse->num_output()==1,"Sparse load failed",ErrorCode::ModelLoadFailed);
            image_preprocessor=std::make_unique<CudaImagePreprocessor>(camera_plan,stream);
            // Static camera mask and pooling topology are uploaded once per instance.
            camera->Upload("camera_mask",camera_plan.mask.data(),stream);
            const auto& plan=camera_plan.pool;
            if(!plan.order.empty()) {
                pool_ids.Reserve(plan.order.size()*4);pool_starts.Reserve(plan.starts.size()*4);pool_ranks.Reserve(plan.ranks.size()*4);
                CP_CUDA(cudaMemcpyAsync(pool_ids.data(),plan.order.data(),plan.order.size()*4,cudaMemcpyHostToDevice,stream));
                CP_CUDA(cudaMemcpyAsync(pool_starts.data(),plan.starts.data(),plan.starts.size()*4,cudaMemcpyHostToDevice,stream));
                CP_CUDA(cudaMemcpyAsync(pool_ranks.data(),plan.ranks.data(),plan.ranks.size()*4,cudaMemcpyHostToDevice,stream));
            }
            CP_CUDA(cudaStreamSynchronize(stream));
            Require(std::string(sparse->input(0)->name())=="0" && std::string(sparse->output(0)->name())=="39","Sparse port identity mismatch",ErrorCode::ModelLoadFailed);
        }catch(...){Clear();throw;}
    }
    ~Detector() override{Clear();}
    const ClassTable& object_classes() const noexcept override{return model.classes;}
    const std::vector<std::string>& required_camera_ids() const noexcept override{return model.slots;}
    Status Infer(const FrameBundle& frame,DetectionResult& result) override {
        profiling::InferenceScope inference_profile("BEVFusionDet");
        if(lost)return {ErrorCode::DeviceLost,"Instance has lost CUDA device"};
        if(invalid)return {ErrorCode::InvalidState,"Recreate instance after execution failure"};
        bool submitted=false;
        try {
            const auto start=std::chrono::steady_clock::now();
            DeviceScope selected(config.device_id);
            profile.Begin();
            profiling::CpuStage cpu("input_validation");
            auto aligned=[&](std::int64_t t){return std::abs(static_cast<long double>(t)-frame.context.header.timestamp_ns)<=config.max_time_delta_ns;};
            Require(frame.context.header.timestamp_ns>=0 && frame.point_cloud.header.timestamp_ns>=0 && aligned(frame.point_cloud.header.timestamp_ns),"Point timestamp mismatch");
            Require(frame.point_cloud.header.frame_id==config.model_frame_id,"Point frame must equal configured model frame");
            Require(frame.context.header.frame_id==config.ego_frame_id,"Context frame must equal output ego frame");
            Require(frame.context.camera_alignments.empty(),"Per-frame camera alignment is unsupported; supply synchronized reference-frame calibration");
            std::array<const ImageView*,5> images{};
            for(const auto& im:frame.images) {
                const auto slot=std::find(model.slots.begin(),model.slots.end(),im.camera_id);
                Require(slot!=model.slots.end(),"Unknown/duplicate image camera");
                const auto n=static_cast<std::size_t>(slot-model.slots.begin());
                Require(!images[n],"Unknown/duplicate image camera");images[n]=&im;
            }
            const auto& cams=camera_plan.cameras;const auto& mask=camera_plan.mask;
            for(int n=0;n<5;++n) {
                if(!cams[n].valid)continue;
                const auto& id=model.slots[n];const auto* im=images[n];
                Require(im,"Missing enabled camera: "+id);
                Require(aligned(im->timestamp_ns) && im->timestamp_ns>=0,"Camera timestamp mismatch: "+id);
            }
            image_preprocessor->Validate(images);
            cpu.Next("voxelization_vfe");
            const auto& vox=Voxelize(frame.point_cloud,workspace.voxel);
            cpu.Next("sparse_capacity_check");
            CheckSparseCapacity(vox,workspace.sparse_capacity);
            cpu.Next("image_preprocess_submit");
            diagnostic.clear();++calls;
            if(!config.diagnostic_directory.empty()) {
                diagnostic=fs::path(config.diagnostic_directory)/("infer_"+std::to_string(calls));
                Require(!fs::exists(diagnostic),"Diagnostic directory already exists",ErrorCode::InvalidArgument);fs::create_directories(diagnostic);
            }
            // Validate inputs/capacity before submission. Image crops, filters
            // and normalization execute on the existing inference stream.
            submitted=true;
            auto& image_port=camera->ports.at("images");
            image_preprocessor->Forward(images,image_port.storage.as<float>(),image_port.bytes/4,stream,&profile);
            if(!diagnostic.empty()) {
                camera->Download("images",workspace.diagnostic_images,stream);
                Save("images",workspace.diagnostic_images,{5,3,224,384});
            }
            cpu.Next("voxel_prepare_h2d_submit");
            Save("points",vox.points,{static_cast<std::int64_t>(vox.points.size()/5),5});
            Save("voxel_features",vox.means,{static_cast<std::int64_t>(vox.counts.size()),5});
            Save("camera_mask",mask,{5});
            if(!diagnostic.empty()){SaveNpy(diagnostic/"coors.npy",vox.coors.data(),{static_cast<std::int64_t>(vox.counts.size()),4},"<i4");SaveNpy(diagnostic/"num_points.npy",vox.counts.data(),{static_cast<std::int64_t>(vox.counts.size())},"<i4");}
            auto& half=workspace.half_voxels;half.resize(vox.means.size());
            for(std::size_t i=0;i<half.size();++i)half[i]=Eigen::half(vox.means[i]);
            voxel_features.Reserve(half.size()*2);indices.Reserve(vox.coors.size()*4);
            int gpu=profile.Start("voxels_h2d",stream);
            CP_CUDA(cudaMemcpyAsync(voxel_features.data(),half.data(),half.size()*2,cudaMemcpyHostToDevice,stream));
            CP_CUDA(cudaMemcpyAsync(indices.data(),vox.coors.data(),vox.coors.size()*4,cudaMemcpyHostToDevice,stream));
            profile.Stop(gpu,stream);
            cpu.Next("lidar_sparse_encoder_submit");
            gpu=profile.Start("lidar_sparse_encoder",stream);
            auto* input=sparse->input(0);input->features().reference(voxel_features.data(),{static_cast<std::int64_t>(half.size()/5),5},spconv::DataType::Float16,true);
            input->indices().reference(indices.data(),{static_cast<std::int64_t>(half.size()/5),4},spconv::DataType::Int32,true);input->set_grid_size({41,320,480});
            sparse->forward(stream);CP_CUDA(cudaPeekAtLastError());auto& out=sparse->output(0)->features();
            Require(out.device()&&out.dtype()==spconv::DataType::Float16 && (out.shape==std::vector<std::int64_t>{1,256,40,60} || out.shape==std::vector<std::int64_t>{1,128,2,40,60}) && out.bytes()>=1*256*40*60*2,"Sparse output contract mismatch",ErrorCode::InferenceFailed);
            HalfToFloat(out.ptr(),bev->ports.at("lidar_bev").storage.as<float>(),256*40*60,stream);CP_CUDA(cudaPeekAtLastError());
            profile.Stop(gpu,stream);
            if(!diagnostic.empty()){auto v=bev->Download("lidar_bev",stream);Save("lidar_bev",v,{1,256,40,60});}
            cpu.Next("sparse_depth_projection");
            auto& px=workspace.depth_pixels;auto& ds=workspace.depth_values;px.clear();ds.clear();
            std::array<int,5> depth_counts{};
            for(int n=0;n<5;++n)if(cams[n].valid)for(std::size_t i=0;i<vox.points.size();i+=5) {
                Eigen::Vector3f p(vox.points[i],vox.points[i+1],vox.points[i+2]);
                Eigen::Vector3f projected=Eigen::Vector3f::Zero();
                for(int a=0;a<3;++a){for(int b=0;b<3;++b)projected[a]+=cams[n].lidar2img(a,b)*p[b];projected[a]+=cams[n].lidar2img(a,3);}p=projected;
                float z=std::clamp(p.z(),1e-5f,1e5f);p.x()/=z;p.y()/=z;p.z()=z;
                p=cams[n].aug.block<3,3>(0,0)*p+cams[n].aug.block<3,1>(0,3);
                if(p.x()>=0 && p.x()<384 && p.y()>=0 && p.y()<224) {px.push_back(n*224*384+int(p.y())*384+int(p.x()));ds.push_back(z);++depth_counts[n];}
            }
            cpu.Next("sparse_depth_images_submit");
            gpu=profile.Start("sparse_depth_scatter_h2d",stream);
            auto& depth=camera->ports.at("sparse_depth");CP_CUDA(cudaMemsetAsync(depth.storage.data(),0,depth.bytes,stream));
            if(!px.empty()) {
                pixels.Reserve(px.size()*4);depths.Reserve(ds.size()*4);
                CP_CUDA(cudaMemcpyAsync(pixels.data(),px.data(),px.size()*4,cudaMemcpyHostToDevice,stream));CP_CUDA(cudaMemcpyAsync(depths.data(),ds.data(),ds.size()*4,cudaMemcpyHostToDevice,stream));
                int offset=0;for(int n=0;n<5;++n){ScatterDepth(pixels.as<int>()+offset,depths.as<float>()+offset,depth_counts[n],depth.storage.as<float>(),stream);offset+=depth_counts[n];}
            }
            profile.Stop(gpu,stream);
            CP_CUDA(cudaPeekAtLastError());
            if(!diagnostic.empty()){auto v=camera->Download("sparse_depth",stream);Save("sparse_depth",v,{5,1,224,384});SaveNpy(diagnostic/"depth_pixels.npy",px.data(),{static_cast<std::int64_t>(px.size())},"<i4");Save("depth_candidates",ds,{static_cast<std::int64_t>(ds.size())});}
            cpu.Next("camera_encoder_submit");
            gpu=profile.Start("camera_encoder",stream);
            camera->Run(stream);
            profile.Stop(gpu,stream);SaveEngine(*camera);
            Save("geometry",camera_plan.geometry,{1,5,58,28,48,3});
            cpu.Next("bev_pooling_submit");
            gpu=profile.Start("bev_pooling",stream);
            auto& pool=bev->ports.at("camera_bev");CP_CUDA(cudaMemsetAsync(pool.storage.data(),0,pool.bytes,stream));
            if(!camera_plan.pool.order.empty()) {
                Pool(camera->ports.at("camera_features").storage.as<float>(),camera->ports.at("depth_probabilities").storage.as<float>(),pool_ids.as<int>(),pool_starts.as<int>(),pool_ranks.as<int>(),camera_plan.pool.ranks.size(),pool.storage.as<float>(),stream);
            }
            profile.Stop(gpu,stream);
            CP_CUDA(cudaPeekAtLastError());if(!diagnostic.empty()){auto v=bev->Download("camera_bev",stream);Save("camera_bev",v,{1,80,80,120});}
            cpu.Next("bev_features_submit");
            gpu=profile.Start("bev_features",stream);
            bev->Run(stream);
            profile.Stop(gpu,stream);SaveEngine(*bev);
            cpu.Next("local_scores_d2h_wait");
            auto& scores=workspace.local_scores;bev->Download("local_scores",scores,stream,&profile,"local_scores_d2h");
            cpu.Next("query_selection");
            auto& ids=workspace.query_ids;Queries(scores,ids);
            if(!diagnostic.empty())SaveNpy(diagnostic/"query_ids.npy",ids.data(),{1,200},"<i8");
            cpu.Next("query_inputs_submit");
            gpu=profile.Start("query_inputs_transfer",stream);
            for(const auto& connection:model.query_inputs)
                query->Connect(*bev,connection.second,connection.first,stream);
            query->Upload("query_ids",ids.data(),stream);
            profile.Stop(gpu,stream);
            cpu.Next("query_decoder_submit");
            gpu=profile.Start("query_decoder",stream);
            query->Run(stream);
            profile.Stop(gpu,stream);
            cpu.Next("predictions_d2h_wait");
            auto& predictions=workspace.predictions;
            for(auto& port:query->ports)if(!port.second.input){query->Download(port.first,predictions.at(port.first),stream,&profile);Save("prediction."+port.first,predictions.at(port.first),port.second.shape);}
            cpu.Next("box_decode_postprocess");
            auto next=Decode(predictions,config,frame.context.header);
            cpu.Next("final_gpu_wait");
            CP_CUDA(cudaStreamSynchronize(stream));
            cpu.Stop();
            profile.Collect();
            if(!diagnostic.empty()) {
                int runtime_version=0,driver_version=0;CP_CUDA(cudaRuntimeGetVersion(&runtime_version));CP_CUDA(cudaDriverGetVersion(&driver_version));
                std::size_t free_bytes=0,total_bytes=0;CP_CUDA(cudaMemGetInfo(&free_bytes,&total_bytes));
                std::ofstream info(diagnostic/"run.yaml");info<<"cuda_runtime: "<<runtime_version<<"\ncuda_driver_api: "<<driver_version<<"\ntensorrt: "<<getInferLibMajorVersion()<<'.'<<getInferLibMinorVersion()<<'.'<<getInferLibPatchVersion()<<'.'<<getInferLibBuildVersion()<<"\ncuda_free_bytes_observed: "<<free_bytes<<"\ncuda_total_bytes: "<<total_bytes<<"\n";info<<"complete: true\ncount: "<<next.objects.size()<<"\nelapsed_ms: "<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<"\n";
                Require(bool(info),"Diagnostic report failed",ErrorCode::InferenceFailed);
            }
            result=std::move(next);inference_profile.Success();return {};
        }catch(const CudaFailure& e){if(e.code==ErrorCode::DeviceLost)lost=true;else if(submitted)invalid=true;Drain();return {e.code,e.what()};}
        catch(const Failure& e){if(submitted){invalid=true;Drain();}return {e.code,e.what()};}
        catch(const std::bad_alloc&){if(submitted){invalid=true;Drain();}return {ErrorCode::OutOfMemory,"BEVFusionDet allocation failed"};}
        catch(const std::exception& e){if(submitted){invalid=true;Drain();}return {ErrorCode::InferenceFailed,e.what()};}
    }
};
}

// Private module diagnostic entry; hidden from the SDK public ABI;
// not declared in public headers and never used by Infer.
int ProbeModules(const std::string& package,const fs::path& reference,const fs::path& output,int device) {
    auto model=LoadModel(package);Require(!fs::exists(output),"Probe output exists");fs::create_directories(output);
    DeviceScope selected(device);cudaStream_t stream=nullptr;CP_CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    auto read=[&](const std::string& name,std::size_t bytes){std::vector<char> v(bytes);std::ifstream f(reference/(name+".bin"),std::ios::binary|std::ios::ate);Require(bool(f)&&f.tellg()==std::streampos(bytes),"Invalid probe input: "+name);f.seekg(0);f.read(v.data(),v.size());Require(bool(f),"Truncated probe input");return v;};
    auto save=[&](const std::string& n,const std::vector<float>& a,const std::vector<std::int64_t>& shape){SaveNpy(output/(n+".npy"),a.data(),shape,"<f4");};
    try {
        Plugins();
        auto sparse=spconv::load_engine_from_onnx(model.files.at("lidar_sparse"),spconv::Precision::Float16,false,false,false,10000,stream);Require(bool(sparse),"Sparse probe load failed");
        auto size=fs::file_size(reference/"voxel_features.bin")/20;Require(size>0&&size<=160000,"Invalid probe voxel count");
        auto means=read("voxel_features",size*20),coors=read("coors",size*16);std::vector<Eigen::half> half(size*5);
        for(std::size_t i=0;i<half.size();++i){float v;std::memcpy(&v,means.data()+4*i,4);half[i]=Eigen::half(v);}
        DeviceBytes input,indices,bev;input.Reserve(half.size()*2);indices.Reserve(coors.size());bev.Reserve(256*40*60*4);
        CP_CUDA(cudaMemcpyAsync(input.data(),half.data(),half.size()*2,cudaMemcpyHostToDevice,stream));CP_CUDA(cudaMemcpyAsync(indices.data(),coors.data(),coors.size(),cudaMemcpyHostToDevice,stream));
        sparse->input(0)->features().reference(input.data(),{static_cast<std::int64_t>(size),5},spconv::DataType::Float16,true);
        sparse->input(0)->indices().reference(indices.data(),{static_cast<std::int64_t>(size),4},spconv::DataType::Int32,true);sparse->input(0)->set_grid_size({41,320,480});sparse->forward(stream);
        auto& f=sparse->output(0)->features();Require(f.device()&&f.dtype()==spconv::DataType::Float16&&f.bytes()>=256*40*60*2,"Bad sparse probe output");
        HalfToFloat(f.ptr(),bev.as<float>(),256*40*60,stream);std::vector<float> host(256*40*60);CP_CUDA(cudaMemcpyAsync(host.data(),bev.data(),host.size()*4,cudaMemcpyDeviceToHost,stream));CP_CUDA(cudaStreamSynchronize(stream));save("lidar_bev",host,{1,256,40,60});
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
        CP_CUDA(cudaMemcpyAsync(pf.data(),feature.data(),feature.size(),cudaMemcpyHostToDevice,stream));CP_CUDA(cudaMemcpyAsync(pd.data(),depth.data(),depth.size(),cudaMemcpyHostToDevice,stream));
        CP_CUDA(cudaMemcpyAsync(pi.data(),plan.order.data(),plan.order.size()*4,cudaMemcpyHostToDevice,stream));CP_CUDA(cudaMemcpyAsync(ps.data(),plan.starts.data(),plan.starts.size()*4,cudaMemcpyHostToDevice,stream));CP_CUDA(cudaMemcpyAsync(pr.data(),plan.ranks.data(),plan.ranks.size()*4,cudaMemcpyHostToDevice,stream));CP_CUDA(cudaMemsetAsync(po.data(),0,80*80*120*4,stream));
        Pool(pf.as<float>(),pd.as<float>(),pi.as<int>(),ps.as<int>(),pr.as<int>(),plan.ranks.size(),po.as<float>(),stream);host.resize(80*80*120);CP_CUDA(cudaMemcpyAsync(host.data(),po.data(),host.size()*4,cudaMemcpyDeviceToHost,stream));CP_CUDA(cudaStreamSynchronize(stream));save("camera_bev",host,{1,80,80,120});
        sparse.reset();CP_CUDA(cudaStreamSynchronize(stream));CP_CUDA(cudaStreamDestroy(stream));return 0;
    }catch(...){(void)cudaStreamSynchronize(stream);(void)cudaStreamDestroy(stream);throw;}
}

} // namespace perception::bevfusion_det
namespace perception {
Status LoadBEVFusionDetConfig(const std::string& path,BEVFusionDetConfig& result) {
    try {auto next=bevfusion_det::ReadConfig(path);result=std::move(next);return {};}
    catch(const bevfusion_det::Failure& e){return {e.code,e.what()};}
    catch(const std::exception& e){return {ErrorCode::InvalidConfig,e.what()};}
}
Status CreateBEVFusionDet(const BEVFusionDetConfig& config,std::unique_ptr<IBEVFusionDet>& result) {
    try {auto model=bevfusion_det::LoadModel(config.model_config_path);auto next=std::make_unique<bevfusion_det::Detector>(config,std::move(model));result=std::move(next);return {};}
    catch(const bevfusion_det::Failure& e){return {e.code,e.what()};}
    catch(const centerpoint::CudaFailure& e){return {e.code,e.what()};}
    catch(const YAML::Exception& e){return {ErrorCode::InvalidConfig,e.what()};}
    catch(const std::bad_alloc&){return {ErrorCode::OutOfMemory,"BEVFusionDet initialization allocation failed"};}
    catch(const std::exception& e){return {ErrorCode::ModelLoadFailed,e.what()};}
}
}
