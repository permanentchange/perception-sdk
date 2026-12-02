// Model loading/shape-folding flow adapted from lidar-inference-tool 9e7d2f7.
// Copyright (c) 2026 lidar-inference-tool contributors. MIT; see third_party/licenses.
#include "runtime.hpp"
#include "gpu.hpp"
#include "gpu_profiling.hpp"
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <NvInferVersion.h>
#include <onnx-parser.hpp>
#include <spconv/engine.hpp>
#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <string>

#if NV_TENSORRT_MAJOR < 8 || (NV_TENSORRT_MAJOR == 8 && NV_TENSORRT_MINOR < 5)
#error "CenterPoint requires the TensorRT 8.5+ name-based tensor API"
#endif

namespace perception::centerpoint {
namespace {
class Logger final : public nvinfer1::ILogger {
public:
    void log(Severity severity,const char* message) noexcept override {
        if(severity>Severity::kERROR) return;
        try {std::lock_guard<std::mutex> lock(mutex_); std::snprintf(error_.data(),error_.size(),"%s",message?message:"");} catch(...) {}
    }
    std::string error() {std::lock_guard<std::mutex> lock(mutex_);return error_.data();}
private:
    std::mutex mutex_; std::array<char,2048> error_{};
};
Logger& plugin_logger() {static Logger logger; return logger;}
void plugins() {
    static std::once_flag once;
    std::call_once(once,[] {if(!initLibNvInferPlugins(&plugin_logger(),"")) throw std::runtime_error("TensorRT plugin initialization failed");});
}
std::size_t volume(const nvinfer1::Dims& d) {
    if(d.nbDims<=0) throw std::runtime_error("unresolved TensorRT dimensions");
    std::size_t n=1;
    for(int i=0;i<d.nbDims;++i) if(d.d[i]<=0 || d.d[i]>std::numeric_limits<int>::max() ||
        !CheckedMultiply(n,static_cast<std::size_t>(d.d[i]),n)) throw std::runtime_error("TensorRT shape overflow");
    return n;
}
std::vector<std::int64_t> dimensions(const nvinfer1::Dims& d) {
    if(d.nbDims<=0) throw std::runtime_error("invalid TensorRT rank");
    std::vector<std::int64_t> result;
    for(int i=0;i<d.nbDims;++i) result.push_back(d.d[i]);
    return result;
}
std::string tensor_dtype(nvinfer1::DataType type) {
    if(type==nvinfer1::DataType::kFLOAT) return "FP32";
    if(type==nvinfer1::DataType::kHALF) return "FP16";
    return "dtype("+std::to_string(static_cast<int>(type))+")";
}
std::string tensor_shape(const nvinfer1::Dims& d) {
    if(d.nbDims<0) return "<invalid>";
    std::string result="[";
    for(int i=0;i<d.nbDims;++i) {
        if(i) result+=",";
        result+=std::to_string(d.d[i]);
    }
    return result+"]";
}
std::string tensor_description(const nvinfer1::ICudaEngine& engine,const char* name) {
    const auto mode=engine.getTensorIOMode(name);
    const char* role=mode==nvinfer1::TensorIOMode::kINPUT?"input":mode==nvinfer1::TensorIOMode::kOUTPUT?"output":"unknown";
    return std::string(name)+" "+role+" "+tensor_dtype(engine.getTensorDataType(name))+" "+tensor_shape(engine.getTensorShape(name));
}
std::string tensor_inventory(const nvinfer1::ICudaEngine& engine) {
    std::string result="; Engine I/O tensors:";
    for(int i=0;i<engine.getNbIOTensors();++i) {
        const char* name=engine.getIOTensorName(i);
        if(name) result+="\n  "+tensor_description(engine,name);
    }
    return result;
}
struct HeadStorage {
    std::array<DeviceBytes,6> output;
    DeviceBytes labels,workspace;
    PinnedBytes host_topk;
    int width{0},height{0},topk{0};
};
} // namespace
struct Runtime::Impl {
    Model model; int device;
    profiling::GpuProfiler profile;
    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> trt;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    std::shared_ptr<spconv::Engine> sparse;
    std::unique_ptr<Voxelizer> voxelizer;
    cudaStream_t stream{nullptr};
    DeviceBytes points,bindings;
    std::vector<float> host_packed;
    std::vector<std::unique_ptr<HeadStorage>> heads;
    std::vector<std::int64_t> expected_shape;
    bool invalid{false},lost{false};
    Impl(const Model& m,int d):model(m),device(d) {}
    ~Impl() {
        try {
            DeviceScope selected(device);
            if(stream) (void)cudaStreamSynchronize(stream);
            context.reset();engine.reset();trt.reset();sparse.reset();voxelizer.reset();heads.clear();
            if(stream) (void)cudaStreamDestroy(stream);
            stream=nullptr;
        } catch(...) {
            // Fatal device/context errors may make cleanup impossible; never reset the process GPU.
        }
    }
    void Init() {
        DeviceScope selected(device);
        CP_CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        plugins();
        std::ifstream in(model.head_engine,std::ios::binary|std::ios::ate);
        if(!in) throw std::runtime_error("cannot open head engine: "+model.head_engine);
        const auto size=in.tellg();
        if(size<=0) throw std::runtime_error("empty/unreadable head engine");
        std::vector<char> data(static_cast<std::size_t>(size)); in.seekg(0);
        if(!in.read(data.data(),static_cast<std::streamsize>(data.size()))) throw std::runtime_error("incomplete head engine read");
        trt.reset(nvinfer1::createInferRuntime(logger));
        if(!trt) throw std::runtime_error("TensorRT runtime initialization failed");
        engine.reset(trt->deserializeCudaEngine(data.data(),data.size()));
        if(!engine) throw std::runtime_error("TensorRT deserialize failed: "+logger.error());
        context.reset(engine->createExecutionContext());
        if(!context) throw std::runtime_error("TensorRT context creation failed");
        std::set<std::string> tensors;
        int inputs=0;
        for(int i=0;i<engine->getNbIOTensors();++i) {
            const char* name=engine->getIOTensorName(i);
            if(!name || !tensors.insert(name).second) throw std::runtime_error("invalid I/O tensor name");
            if(engine->getTensorIOMode(name)==nvinfer1::TensorIOMode::kINPUT) ++inputs;
            if(engine->getTensorLocation(name)!=nvinfer1::TensorLocation::kDEVICE ||
               engine->getTensorFormat(name)!=nvinfer1::TensorFormat::kLINEAR)
                throw std::runtime_error("only linear device tensors are supported");
        }
        if(inputs!=1 || !tensors.count(model.head_input) || engine->getTensorIOMode(model.head_input.c_str())!=nvinfer1::TensorIOMode::kINPUT ||
           engine->getTensorDataType(model.head_input.c_str())!=nvinfer1::DataType::kHALF)
            throw std::runtime_error("head requires the declared single FP16 input: "+model.head_input+tensor_inventory(*engine));
        auto shape=engine->getTensorShape(model.head_input.c_str());
        if(!model.head_input_shape.empty()) {
            if(model.head_input_shape.size()!=std::size_t(shape.nbDims)) throw std::runtime_error("head_input_shape rank mismatch");
            for(int i=0;i<shape.nbDims;++i) {
                if(shape.d[i]>0 && shape.d[i]!=model.head_input_shape[i]) throw std::runtime_error("static head_input_shape mismatch");
                shape.d[i]=static_cast<int>(model.head_input_shape[i]);
            }
        }
        (void)volume(shape);
        if((shape.nbDims!=4 && shape.nbDims!=5) || shape.d[0]!=1) throw std::runtime_error("head input must be batch-one NCHW/NCDHW");
        expected_shape=dimensions(shape);
        if(engine->getNbOptimizationProfiles()>0 && !context->setOptimizationProfileAsync(0,stream)) throw std::runtime_error("cannot select head profile 0");
        if(!context->setInputShape(model.head_input.c_str(),shape)) throw std::runtime_error("head shape not supported by profile 0");
        const auto grid=GridSize(model);
        const int expected_w=static_cast<int>(std::lround(double(grid[0])/model.stride));
        const int expected_h=static_cast<int>(std::lround(double(grid[1])/model.stride));
        std::set<std::string> used{model.head_input};
        heads.reserve(model.tasks.size());
        for(const auto& task:model.tasks) {
            auto storage=std::make_unique<HeadStorage>();
            const std::array<int,6> channels{2,1,3,2,model.has_velocity?2:0,static_cast<int>(task.labels.size())};
            for(int k=0;k<6;++k) {
                if(!channels[k]) continue;
                const auto& name=task.tensors[k];
                if(!tensors.count(name)) throw std::runtime_error("head output tensor not found: "+name+tensor_inventory(*engine));
                if(!used.insert(name).second) throw std::runtime_error("head tensor declared more than once: "+name);
                if(engine->getTensorIOMode(name.c_str())!=nvinfer1::TensorIOMode::kOUTPUT)
                    throw std::runtime_error("head tensor is not an output: "+tensor_description(*engine,name.c_str()));
                if(engine->getTensorDataType(name.c_str())!=nvinfer1::DataType::kFLOAT)
                    throw std::runtime_error("head output must be FP32; actual: "+tensor_description(*engine,name.c_str()));
                const auto d=context->getTensorShape(name.c_str());
                const auto n=volume(d);
                if(d.nbDims!=4 || d.d[0]!=1 || d.d[1]!=channels[k] || d.d[2]!=expected_h || d.d[3]!=expected_w)
                    throw std::runtime_error("head shape mismatch: "+name+" expected [1,"+std::to_string(channels[k])+","+std::to_string(expected_h)+","+std::to_string(expected_w)+"] actual "+tensor_shape(d));
                std::size_t bytes=0;
                if(!CheckedMultiply(n,sizeof(float),bytes)) throw std::runtime_error("head byte count overflow");
                storage->output[k].Reserve(bytes);
                if(!context->setTensorAddress(name.c_str(),storage->output[k].data())) throw std::runtime_error("head output binding failed");
            }
            storage->width=expected_w;storage->height=expected_h;
            std::size_t candidates=0,bytes=0;
            if(expected_w<=0 || expected_h<=0 || !CheckedMultiply(std::size_t(expected_w),std::size_t(expected_h),candidates) ||
               !CheckedMultiply(candidates,task.labels.size(),candidates) || candidates>std::numeric_limits<int>::max() ||
               !CheckedMultiply(candidates,sizeof(Candidate),bytes)) throw std::runtime_error("candidate count overflow");
            storage->workspace.Reserve(bytes);
            storage->topk=static_cast<int>(std::min(candidates,std::size_t(model.topk)));
            storage->host_topk.Reserve(std::size_t(storage->topk)*sizeof(Candidate));
            storage->labels.Reserve(task.labels.size()*sizeof(int));
            CP_CUDA(cudaMemcpyAsync(storage->labels.data(),task.labels.data(),task.labels.size()*sizeof(int),cudaMemcpyHostToDevice,stream));
            heads.push_back(std::move(storage));
        }
        if(used!=tensors) throw std::runtime_error("undeclared head tensors; manifest and engine disagree"+tensor_inventory(*engine));
        // Use the same distribution's headers, parser source and binary. No global logger changes.
        sparse=spconv::load_engine_from_onnx(model.sparse_onnx,spconv::Precision::Float16,false,false,false,10000,stream);
        if(!sparse || sparse->num_input()!=1 || sparse->num_output()!=1) throw std::runtime_error("sparse engine must expose one input and one output");
        voxelizer=std::make_unique<Voxelizer>(model);
        points.Reserve(std::size_t(model.max_points)*model.features.size()*sizeof(float));
        bindings.Reserve(model.features.size()*sizeof(FieldBinding));
        CP_CUDA(cudaStreamSynchronize(stream));
    }
    Status DrainFailure(ErrorCode code,const std::string& message,bool submitted) {
        if(code==ErrorCode::DeviceLost) {lost=true;invalid=true;return {code,message};}
        cudaError_t sync=cudaSuccess;
        try {
            DeviceScope selected(device);
            sync=stream?cudaStreamSynchronize(stream):cudaSuccess;
        } catch(const CudaFailure& e) {
            invalid=true; lost=e.code==ErrorCode::DeviceLost;
            return {lost?ErrorCode::DeviceLost:ErrorCode::InvalidState,message+"; "+e.what()};
        }
        if(sync!=cudaSuccess) {
            const CudaFailure failure(sync,"error-path stream synchronization");
            invalid=true;lost=failure.code==ErrorCode::DeviceLost;
            return {lost?ErrorCode::DeviceLost:ErrorCode::InvalidState,message+"; "+failure.what()};
        }
        if(submitted) {invalid=true;return {ErrorCode::InvalidState,message};}
        return {code,message};
    }
};
Runtime::Runtime(const Model& model,int device):impl_(std::make_unique<Impl>(model,device)) {impl_->Init();}
Runtime::~Runtime()=default;
Status Runtime::Run(const PointCloudView& cloud,const InputPlan& plan,std::vector<Candidate>& result,std::vector<Head>* capture) {
    auto& p=*impl_;
    if(p.lost) return {ErrorCode::DeviceLost,"fatal CUDA error; process-level recovery may be required"};
    if(p.invalid) return {ErrorCode::InvalidState,"recreate detector after failed GPU execution"};
    bool submitted=false;
    // Keep async D2H destinations alive until the error path has drained the stream.
    std::vector<Head> raw;
    try {
        DeviceScope selected(p.device);
        p.profile.Begin();
        profiling::CpuStage cpu("point_prepare_submit");
        if(cloud.point_count==0) {result.clear();if(capture)capture->clear();return {};}
        const float* device_points=nullptr;
        const auto count=static_cast<int>(cloud.point_count);
        if(cloud.buffer.memory_type==MemoryType::CudaDevice) {
            cudaPointerAttributes attributes{};
            const auto status=cudaPointerGetAttributes(&attributes,cloud.buffer.data);
            if(status!=cudaSuccess) {
                if(CudaFailure(status,"device pointer").code==ErrorCode::DeviceLost) CP_CUDA(status);
                (void)cudaGetLastError();return {ErrorCode::InvalidArgument,"invalid device pointer"};
            }
            if(attributes.type!=cudaMemoryTypeDevice || attributes.device!=p.device) return {ErrorCode::InvalidArgument,"device pointer metadata mismatch"};
            if(plan.packed_float) device_points=static_cast<const float*>(cloud.buffer.data);
            else {
                submitted=true;
                const int pack=p.profile.Start("device_point_pack",p.stream);
                CP_CUDA(cudaMemcpyAsync(p.bindings.data(),plan.fields.data(),plan.fields.size()*sizeof(FieldBinding),cudaMemcpyHostToDevice,p.stream));
                PackDevice(cloud.buffer.data,cloud.point_stride,count,p.bindings.as<FieldBinding>(),static_cast<int>(plan.fields.size()),p.points.as<float>(),p.model.model_to_ego,p.stream);
                p.profile.Stop(pack,p.stream);
                device_points=p.points.as<float>();
            }
        } else {
            const void* source=cloud.buffer.data;
            if(!plan.packed_float) {
                const auto s=PackHost(cloud,plan,p.model,p.host_packed);if(!s.ok())return s;
                source=p.host_packed.data();
            }
            submitted=true;
            const int h2d=p.profile.Start("points_h2d",p.stream);
            CP_CUDA(cudaMemcpyAsync(p.points.data(),source,cloud.point_count*p.model.features.size()*sizeof(float),cudaMemcpyHostToDevice,p.stream));
            p.profile.Stop(h2d,p.stream);
            device_points=p.points.as<float>();
        }
        cpu.Next("voxelization_submit_wait");
        SparseInput voxels; submitted=true;
        const auto s=p.voxelizer->Run(device_points,count,p.stream,voxels,&p.profile);
        if(!s.ok()) return s; // capacity rejection follows an explicit stream synchronization
        if(!voxels.count) {p.profile.Collect();result.clear();if(capture)capture->clear();return {};}
        cpu.Next("sparse_encoder_submit");
        const int sparse=p.profile.Start("sparse_encoder",p.stream);
        auto* input=p.sparse->input(0);
        if(!input) throw std::runtime_error("sparse input missing");
        input->features().reference(voxels.features,{voxels.count,static_cast<std::int64_t>(p.model.features.size())},spconv::DataType::Float16,true);
        input->indices().reference(voxels.indices,{voxels.count,4},spconv::DataType::Int32,true);
        input->set_grid_size(std::vector<int>(p.model.sparse_shape.begin(),p.model.sparse_shape.end()));
        p.sparse->forward(p.stream); CP_CUDA(cudaPeekAtLastError());
        auto* sparse_output=p.sparse->output(0);
        if(!sparse_output) throw std::runtime_error("sparse output missing");
        auto& features=sparse_output->features();
        if(features.empty() || !features.device() || features.dtype()!=spconv::DataType::Float16) throw std::runtime_error("sparse output must be device FP16");
        std::vector<std::int64_t> normalized;
        const auto shape_status=NormalizeHeadShape(p.expected_shape,features.shape,normalized);
        if(!shape_status.ok()) throw std::runtime_error(shape_status.message);
        std::size_t required=2;
        for(auto n:normalized) if(!CheckedMultiply(required,std::size_t(n),required)) throw std::runtime_error("sparse output byte overflow");
        if(features.bytes()<required) throw std::runtime_error("sparse output buffer too small");
        p.profile.Stop(sparse,p.stream);
        cpu.Next("head_submit");
        const int head=p.profile.Start("tensorrt_head",p.stream);
        if(!p.context->setTensorAddress(p.model.head_input.c_str(),features.ptr()) || !p.context->enqueueV3(p.stream))
            throw std::runtime_error("TensorRT enqueue failed: "+p.logger.error());
        p.profile.Stop(head,p.stream);
        cpu.Next("decode_topk_d2h_submit");
        const int decode=p.profile.Start("decode_topk_d2h",p.stream);
        std::uint64_t ordinal=0;
        for(std::size_t t=0;t<p.heads.size();++t) {
            auto& h=*p.heads[t]; const auto& task=p.model.tasks[t];
            const HeadPointers raw{h.output[0].as<float>(),h.output[1].as<float>(),h.output[2].as<float>(),h.output[3].as<float>(),
                p.model.has_velocity?h.output[4].as<float>():nullptr,h.output[5].as<float>()};
            DecodeDevice(MakeDecodeParameters(p.model,h.width,h.height),raw,h.labels.as<int>(),static_cast<int>(task.labels.size()),
                p.model.topk_policy,ordinal,h.workspace.as<Candidate>(),p.stream);
            ordinal+=std::uint64_t(h.width)*h.height*task.labels.size();
            CP_CUDA(cudaMemcpyAsync(h.host_topk.data(),h.workspace.data(),std::size_t(h.topk)*sizeof(Candidate),cudaMemcpyDeviceToHost,p.stream));
        }
        p.profile.Stop(decode,p.stream);
        // Capture changes data collection only, never switches the decoding implementation.
        if(capture) {
            raw.resize(p.heads.size());
            for(std::size_t t=0;t<p.heads.size();++t) {
                auto& h=*p.heads[t];raw[t].width=h.width;raw[t].height=h.height;
                for(int k=0;k<6;++k) if(h.output[k].capacity()) {
                    raw[t].values[k].resize(h.output[k].capacity()/sizeof(float));
                    CP_CUDA(cudaMemcpyAsync(raw[t].values[k].data(),h.output[k].data(),h.output[k].capacity(),cudaMemcpyDeviceToHost,p.stream));
                }
            }
        }
        cpu.Next("final_gpu_wait");
        CP_CUDA(cudaStreamSynchronize(p.stream));
        cpu.Next("candidate_collect");
        p.profile.Collect();
        std::vector<Candidate> next;
        for(const auto& h:p.heads) for(int i=0;i<h->topk;++i) {
            const auto& a=h->host_topk.as<Candidate>()[i]; if(a.valid && a.score>=0) next.push_back(a);
        }
        result=std::move(next);if(capture)*capture=std::move(raw);return {};
    } catch(const CudaFailure& e) {return p.DrainFailure(e.code,e.what(),submitted);}
      catch(const std::bad_alloc&) {return p.DrainFailure(ErrorCode::OutOfMemory,"GPU pipeline host allocation failed",submitted);}
      catch(const std::exception& e) {return p.DrainFailure(ErrorCode::InferenceFailed,e.what(),submitted);}
      catch(...) {return p.DrainFailure(ErrorCode::InternalError,"unknown GPU pipeline failure",submitted);}
}
} // namespace perception::centerpoint
