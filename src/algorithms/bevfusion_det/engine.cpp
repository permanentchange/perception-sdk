#include "engine.hpp"
#include "ops.hpp"
#include "gpu_profiling.hpp"
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <fstream>
#include <mutex>

namespace perception::bevfusion_det {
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
}
void EnsureTensorRTPlugins(){static std::once_flag flag;std::call_once(flag,[]{Require(initLibNvInferPlugins(&PluginLogger(),""),"TensorRT plugins failed",ErrorCode::ModelLoadFailed);});}
struct Engine::Impl {
    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
};
Engine::Engine(const std::string& file,const BEVFusionDetGraphConfig& graph):impl_(std::make_unique<Impl>()) {
        auto& logger=impl_->logger;auto& runtime=impl_->runtime;auto& engine=impl_->engine;auto& context=impl_->context;
        std::ifstream in(file,std::ios::binary|std::ios::ate);Require(bool(in),"Cannot read engine",ErrorCode::ModelLoadFailed);
        auto bytes=in.tellg();Require(bytes>0 && bytes<1024LL*1024*1024,"Invalid engine size",ErrorCode::ModelLoadFailed);
        std::vector<char> data(bytes);in.seekg(0);in.read(data.data(),bytes);Require(bool(in),"Truncated engine",ErrorCode::ModelLoadFailed);
        runtime.reset(nvinfer1::createInferRuntime(logger));Require(bool(runtime),"TensorRT runtime failed",ErrorCode::ModelLoadFailed);
        engine.reset(runtime->deserializeCudaEngine(data.data(),data.size()));Require(bool(engine),"Deserialize failed: "+logger.Error(),ErrorCode::ModelLoadFailed);
        context.reset(engine->createExecutionContext());Require(bool(context),"Context failed",ErrorCode::ModelLoadFailed);
        Require(engine->getNbOptimizationProfiles()==1 && engine->getNbIOTensors()==int(graph.inputs.size()+graph.outputs.size()),"Engine port/profile count mismatch",ErrorCode::ModelLoadFailed);
        for(int i=0;i<engine->getNbIOTensors();++i) {
            std::string name=engine->getIOTensorName(i);bool input=engine->getTensorIOMode(name.c_str())==nvinfer1::TensorIOMode::kINPUT;
            const auto& specs=input?graph.inputs:graph.outputs;const auto found=specs.find(name);
            Require(found!=specs.end(),"Unexpected engine port: "+name,ErrorCode::ModelLoadFailed);const auto& spec=found->second;
            const auto type=engine->getTensorDataType(name.c_str());std::string dtype=type==nvinfer1::DataType::kFLOAT?"float32":type==nvinfer1::DataType::kINT64?"int64":"unsupported";
            Require(spec.dtype==dtype,"Engine dtype mismatch: "+name,ErrorCode::ModelLoadFailed);
            Require(dtype!="unsupported","Unsupported engine dtype: "+name,ErrorCode::ModelLoadFailed);
            const auto dims=engine->getTensorShape(name.c_str());
            std::vector<std::int64_t> shape;
            std::size_t size=1;
            for (int k=0;k<dims.nbDims;++k) {
                Require(dims.d[k]>0,"Dynamic engine unsupported for BEVFusionDet",ErrorCode::ModelLoadFailed);
                const auto axis=static_cast<std::size_t>(dims.d[k]);
                Require(size<=SIZE_MAX/axis,"Engine tensor size overflow",ErrorCode::ModelLoadFailed);
                shape.push_back(dims.d[k]);
                size*=axis;
            }
            RequireTensorShape(shape,spec.shape,name);
            Require(engine->getTensorFormat(name.c_str())==nvinfer1::TensorFormat::kLINEAR && engine->getTensorLocation(name.c_str())==nvinfer1::TensorLocation::kDEVICE,"Engine shape/format mismatch: "+name,ErrorCode::ModelLoadFailed);
            Require(size<=SIZE_MAX/(dtype=="int64"?8:4),"Engine tensor byte overflow",ErrorCode::ModelLoadFailed);
            auto& p=ports[name];p.shape=shape;p.dtype=dtype;p.input=input;p.bytes=size*(dtype=="int64"?8:4);p.storage.Reserve(p.bytes);
            Require(context->setTensorAddress(name.c_str(),p.storage.data()),"Bind failed",ErrorCode::ModelLoadFailed);
        }
    }
Engine::~Engine()=default;
void Engine::Expect(const std::string& name,bool input,const std::string& dtype,
                    const std::vector<std::int64_t>& shape) const {
    const auto it=ports.find(name);
    Require(it!=ports.end() && it->second.input==input && it->second.dtype==dtype,
            "Incompatible inference tensor: "+name,ErrorCode::ModelLoadFailed);
    RequireTensorShape(it->second.shape,shape,name);
}
void Engine::Run(cudaStream_t stream){auto& context=impl_->context;auto& logger=impl_->logger;Require(context->enqueueV3(stream),"TensorRT execution failed: "+logger.Error(),ErrorCode::InferenceFailed);PERCEPTION_CUDA(cudaPeekAtLastError());}
void Engine::Upload(const std::string& n,const void* data,cudaStream_t s) {auto& p=ports.at(n);PERCEPTION_CUDA(cudaMemcpyAsync(p.storage.data(),data,p.bytes,cudaMemcpyHostToDevice,s));}
void Engine::Download(const std::string& n,std::vector<float>& out,cudaStream_t s,
                  profiling::GpuProfiler* profile,const char* stage) {
        auto& p=ports.at(n);
        Require(p.dtype=="float32","Download dtype mismatch",ErrorCode::InternalError);
        out.resize(p.bytes/4);
        const int token=profile?profile->Start(stage,s):-1;
        PERCEPTION_CUDA(cudaMemcpyAsync(out.data(),p.storage.data(),p.bytes,cudaMemcpyDeviceToHost,s));
        if(profile)profile->Stop(token,s);
        PERCEPTION_CUDA(cudaStreamSynchronize(s));
    }
std::vector<float> Engine::Download(const std::string& n,cudaStream_t s,
                                profiling::GpuProfiler* profile,const char* stage) {
        std::vector<float> out;
        // Diagnostic/probe callers own local storage; drain before unwinding it.
        try {Download(n,out,s,profile,stage);}
        catch(...) {(void)cudaStreamSynchronize(s);throw;}
        return out;
    }
void Engine::Connect(Engine& from,const std::string& source,const std::string& target,cudaStream_t s) {
        auto& a=from.ports.at(source);auto& b=ports.at(target);Require(a.shape==b.shape&&a.dtype==b.dtype,"Connection mismatch",ErrorCode::InvalidState);
        PERCEPTION_CUDA(cudaMemcpyAsync(b.storage.data(),a.storage.data(),b.bytes,cudaMemcpyDeviceToDevice,s));
    }
} // namespace perception::bevfusion_det
