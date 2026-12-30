#include "engine.hpp"
#include "gpu_profiling.hpp"
#include <NvInfer.h>
#include <algorithm>
#include <fstream>
#include <mutex>
#include <cstdio>

namespace perception::grae {
namespace {
class Logger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kERROR) {
            try { std::lock_guard<std::mutex> lock(mutex_); error_ = message; } catch (...) {}
        }
    }
    std::string Error() { std::lock_guard<std::mutex> lock(mutex_); return error_; }
private:
    std::mutex mutex_;
    std::string error_;
};
// Symbols -1=N and -2=M are local contract notation, not TensorRT dimensions.
struct Spec { const char* name; bool input; std::vector<int> axes; };
std::vector<Spec> Specs(bool spatial) {
    if (spatial) return {{"coordinate_info", true, {-1,kCoordinateDimension}}, {"spatial_info", true, {-1,-1,kSpatialDimension}},
                         {"spatial_dist", true, {-1,-1}}, {"instance_feature", false, {-1,kFeatureDimension}}};
    return {{"instance_feature", true, {-1,kFeatureDimension}}, {"temporal_info", true, {-1,-2,kTemporalDimension}},
            {"temporal_dist", true, {-2,-1}}, {"tracked_feature", true, {-2,kFeatureDimension}},
            {"motion_feature", false, {-1,kFeatureDimension}}, {"affinity_logits", false, {-1,-2}}};
}
nvinfer1::Dims Shape(const Spec& spec, int n, int m, bool declaration = false) {
    nvinfer1::Dims dims{};
    dims.nbDims = static_cast<int>(spec.axes.size());
    for (int i = 0; i < dims.nbDims; ++i) {
        const auto axis = spec.axes[i];
        dims.d[i] = axis > 0 ? axis : declaration ? -1 : axis == -1 ? n : m;
    }
    return dims;
}
bool Equal(const nvinfer1::Dims& a, const nvinfer1::Dims& b) {
    return a.nbDims == b.nbDims && std::equal(a.d, a.d + a.nbDims, b.d);
}
std::vector<std::int64_t> Vector(const nvinfer1::Dims& d) { return {d.d, d.d + d.nbDims}; }
std::size_t Elements(const std::vector<std::int64_t>& shape) {
    std::size_t count = 1;
    for (auto d : shape) {
        Require(d > 0, "Unresolved GRAE tensor dimension", ErrorCode::InferenceFailed);
        count *= static_cast<std::size_t>(d);
    }
    return count;
}
} // namespace
struct Engine::Impl {
    Logger logger; // Must outlive runtime, engine, context.
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    std::vector<Spec> specs;
    std::map<std::string, gpu::DeviceBytes> buffers;
    profiling::GpuProfiler profiler;
    const char* profile_stage{nullptr};
    void SetShapes(int n, int m) {
        for (const auto& s : specs) if (s.input)
            Require(context->setInputShape(s.name, Shape(s, n, m)),
                    std::string("setInputShape failed: ") + s.name, ErrorCode::InferenceFailed);
        Require(context->inferShapes(0, nullptr) == 0, "GRAE shape inference failed", ErrorCode::InferenceFailed);
        for (const auto& s : specs)
            Require(Equal(context->getTensorShape(s.name), Shape(s, n, m)),
                    std::string("Resolved GRAE shape mismatch: ") + s.name, ErrorCode::InferenceFailed);
    }
};
Engine::Engine(const Model& model, bool spatial) : impl_(std::make_unique<Impl>()) {
    auto& p = *impl_;
    p.profile_stage=spatial ? "spatial" : "temporal";
    const auto& file = spatial ? model.spatial_engine_path : model.temporal_engine_path;
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    Require(bool(in), "Cannot read engine: " + file, ErrorCode::ModelLoadFailed);
    const auto bytes = in.tellg();
    Require(bytes > 0 && bytes < 1024LL * 1024 * 1024, "Invalid engine size: " + file, ErrorCode::ModelLoadFailed);
    std::vector<char> data(static_cast<std::size_t>(bytes));
    in.seekg(0); in.read(data.data(), bytes);
    Require(bool(in), "Truncated engine: " + file, ErrorCode::ModelLoadFailed);
    p.runtime.reset(nvinfer1::createInferRuntime(p.logger));
    Require(bool(p.runtime), "Cannot create TensorRT runtime: " + p.logger.Error(), ErrorCode::ModelLoadFailed);
    p.engine.reset(p.runtime->deserializeCudaEngine(data.data(), data.size()));
    Require(bool(p.engine), "Cannot deserialize " + file + ": " + p.logger.Error(), ErrorCode::ModelLoadFailed);
    p.specs = Specs(spatial);
    Require(p.engine->getNbOptimizationProfiles() == 1 && p.engine->getNbIOTensors() == static_cast<int>(p.specs.size()),
            "GRAE engine tensor/profile count mismatch: " + file, ErrorCode::ModelLoadFailed);
    for (const auto& s : p.specs) {
        // getTensorIOMode also rejects missing names; exact count excludes extra ports.
        Require(p.engine->getTensorIOMode(s.name) == (s.input ? nvinfer1::TensorIOMode::kINPUT : nvinfer1::TensorIOMode::kOUTPUT) &&
                p.engine->getTensorDataType(s.name) == nvinfer1::DataType::kFLOAT &&
                p.engine->getTensorLocation(s.name) == nvinfer1::TensorLocation::kDEVICE &&
                p.engine->getTensorFormat(s.name) == nvinfer1::TensorFormat::kLINEAR &&
                !p.engine->isShapeInferenceIO(s.name) && Equal(p.engine->getTensorShape(s.name), Shape(s, 0, 0, true)),
                std::string("GRAE tensor name/direction/dtype/shape/format mismatch: ") + s.name, ErrorCode::ModelLoadFailed);
        if (!s.input) continue;
        const std::array<nvinfer1::OptProfileSelector,3> selectors{nvinfer1::OptProfileSelector::kMIN,
            nvinfer1::OptProfileSelector::kOPT, nvinfer1::OptProfileSelector::kMAX};
        const std::array<int,3> ns{model.n.min,model.n.opt,model.n.max}, ms{model.m.min,model.m.opt,model.m.max};
        for (std::size_t i = 0; i < selectors.size(); ++i)
            Require(Equal(p.engine->getProfileShape(s.name, 0, selectors[i]), Shape(s, ns[i], ms[i])),
                    std::string("GRAE engine profile mismatch: ") + s.name, ErrorCode::ModelLoadFailed);
    }
    p.context.reset(p.engine->createExecutionContext());
    Require(bool(p.context), "Cannot create GRAE execution context: " + p.logger.Error(), ErrorCode::ModelLoadFailed);
    // Verify resolved outputs at MIN/OPT/MAX, independent of config declarations.
    try {
        p.SetShapes(model.n.min, model.m.min);
        p.SetShapes(model.n.opt, model.m.opt);
        p.SetShapes(model.n.max, model.m.max);
    } catch (const Failure& e) { throw Failure(ErrorCode::ModelLoadFailed, e.what()); }
}
Engine::~Engine() = default;
DrainFailure::DrainFailure(std::exception_ptr original, cudaError_t drained) noexcept
    : code(gpu::CudaErrorCode(drained)) {
    const char* initiating = "unknown exception";
    try { std::rethrow_exception(original); }
    catch (const std::exception& e) {
        std::snprintf(message.data(),message.size(),"GRAE execution failure drain: %s; initiating failure: %.1600s",
                      cudaGetErrorString(drained),e.what());
        return;
    } catch (...) {}
    std::snprintf(message.data(),message.size(),"GRAE execution failure drain: %s; initiating failure: %s",
                  cudaGetErrorString(drained),initiating);
}
[[noreturn]] void RethrowAfterDrain(std::exception_ptr original, cudaError_t drained) {
    if (drained == cudaSuccess) std::rethrow_exception(original);
    throw DrainFailure(original, drained);
}
std::map<std::string, Tensor> Engine::Run(int n, int m, const std::map<std::string, const Tensor*>& inputs, cudaStream_t stream) {
    auto& p = *impl_;
    std::map<std::string, Tensor> outputs;
    // outputs remains alive until all pending D2H writes have been drained, also on failure.
    try {
        p.SetShapes(n, m);
        for (const auto& s : p.specs) {
            const auto shape = Vector(Shape(s, n, m));
            const auto count = Elements(shape);
            auto& buffer = p.buffers[s.name];
            buffer.Reserve(count * sizeof(float));
            Require(p.context->setTensorAddress(s.name, buffer.data()), std::string("Cannot bind GRAE tensor: ") + s.name, ErrorCode::InferenceFailed);
            if (s.input) {
                const auto& tensor = *inputs.at(s.name);
                Require(tensor.shape == shape && tensor.values.size() == count, std::string("Invalid GRAE input: ") + s.name, ErrorCode::InvalidArgument);
                PERCEPTION_CUDA(cudaMemcpyAsync(buffer.data(), tensor.values.data(), count * sizeof(float), cudaMemcpyHostToDevice, stream));
            } else {
                outputs[s.name] = {shape, std::vector<float>(count)};
            }
        }
        p.profiler.Begin();
        const int token=p.profiler.Start(p.profile_stage,stream);
        Require(p.context->enqueueV3(stream), "GRAE enqueueV3 failed: " + p.logger.Error(), ErrorCode::InferenceFailed);
        PERCEPTION_CUDA(cudaPeekAtLastError());
        p.profiler.Stop(token,stream);
        for (auto& item : outputs)
            PERCEPTION_CUDA(cudaMemcpyAsync(item.second.values.data(), p.buffers.at(item.first).data(),
                                            item.second.values.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        PERCEPTION_CUDA(cudaStreamSynchronize(stream));
        p.profiler.Collect(); // Existing synchronization already completed both events.
        return outputs;
    } catch (...) {
        // outputs and caller inputs remain alive until this active drain finishes.
        const auto original = std::current_exception();
        const auto drained = cudaStreamSynchronize(stream);
        RethrowAfterDrain(original, drained);
    }
}
} // namespace perception::grae
