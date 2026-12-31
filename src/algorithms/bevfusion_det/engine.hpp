#pragma once
// Private BEVFusionDet TensorRT adapter for the public typed port contract.
#include "common/cuda.hpp"
#include <perception/bevfusion_det.hpp>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace perception::profiling {class GpuProfiler;}
namespace perception::bevfusion_det {
struct Port {
    gpu::DeviceBytes storage;
    std::vector<std::int64_t> shape;
    std::string dtype;
    bool input;
    std::size_t bytes;
};
class Engine {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    std::map<std::string,Port> ports;
    Engine(const std::string& file,const BEVFusionDetGraphConfig& graph);
    ~Engine();
    Engine(const Engine&)=delete;
    Engine& operator=(const Engine&)=delete;
    void Expect(const std::string& name,bool input,const std::string& dtype,const std::vector<std::int64_t>& shape) const;
    void Run(cudaStream_t stream);
    void Upload(const std::string& name,const void* data,cudaStream_t stream);
    void Download(const std::string& name,std::vector<float>& out,cudaStream_t stream,
                  profiling::GpuProfiler* profile=nullptr,const char* stage="predictions_d2h");
    std::vector<float> Download(const std::string& name,cudaStream_t stream,
                                profiling::GpuProfiler* profile=nullptr,const char* stage="predictions_d2h");
    void Connect(Engine& from,const std::string& source,const std::string& target,cudaStream_t stream);
};
void EnsureTensorRTPlugins();
} // namespace perception::bevfusion_det
