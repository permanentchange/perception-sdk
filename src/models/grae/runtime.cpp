#include "runtime.hpp"
#include "config.hpp"
#include "engine.hpp"
#include "profiling.hpp"
#include <algorithm>
#include <cmath>

namespace perception::grae {
namespace {
void Check(const Tensor& tensor, std::initializer_list<std::int64_t> shape, const char* name) {
    std::size_t count = 1;
    for (auto dim : shape) count *= static_cast<std::size_t>(dim);
    Require(tensor.shape == std::vector<std::int64_t>(shape) && tensor.values.size() == count,
            std::string("Shape/element count mismatch: ") + name, ErrorCode::InvalidArgument);
    Require(std::all_of(tensor.values.begin(), tensor.values.end(), [](float x) { return std::isfinite(x); }),
            std::string("Non-finite input: ") + name, ErrorCode::InvalidArgument);
}
void Finite(const Tensor& tensor) {
    Require(std::all_of(tensor.values.begin(), tensor.values.end(), [](float x) { return std::isfinite(x); }),
            "Non-finite GRAE output", ErrorCode::InferenceFailed);
}
// Stream is destroyed on the creating device, including partial construction failures.
class Stream {
public:
    explicit Stream(int device) : device_(device) {
        gpu::DeviceScope scope(device_);
        PERCEPTION_CUDA(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    }
    ~Stream() {
        try {
            gpu::DeviceScope scope(device_);
            (void)cudaStreamSynchronize(stream_);
            (void)cudaStreamDestroy(stream_);
        } catch (...) {} // best effort after fatal GPU errors
    }
    cudaStream_t get() const { return stream_; }
private:
    int device_;
    cudaStream_t stream_{nullptr};
};
} // namespace
struct Runtime::Impl {
    Model model;
    int device;
    Stream stream;
    std::unique_ptr<Engine> spatial, temporal;
    bool valid{true};
    Impl(Model m, int d) : model(std::move(m)), device(d), stream(d) {
        gpu::DeviceScope scope(device);
        spatial = std::make_unique<Engine>(model, true);
        temporal = std::make_unique<Engine>(model, false);
    }
    ~Impl() {
        try {
            gpu::DeviceScope scope(device);
            (void)cudaStreamSynchronize(stream.get());
            temporal.reset(); spatial.reset();
        } catch (...) {} // normal teardown always runs with the owning device selected
    }
    void Capacity(int n, int m) const {
        Require(n >= 0 && n <= model.n.max && m >= 0 && m <= model.m.max,
                "GRAE N/M outside loaded Engine profile capacity", ErrorCode::InvalidArgument);
    }
    void Validate(const SpatialInput& in) const {
        Capacity(in.n, 0);
        const auto n = in.n;
        Check(in.coordinate_info, {n,kCoordinateDimension}, "coordinate_info");
        Check(in.spatial_info, {n,n,kSpatialDimension}, "spatial_info");
        Check(in.spatial_dist, {n,n}, "spatial_dist");
    }
    void Validate(int n, const HistoryInput& in) const {
        Capacity(n, in.m);
        Check(in.temporal_info, {n,in.m,kTemporalDimension}, "temporal_info");
        Check(in.temporal_dist, {in.m,n}, "temporal_dist (M,N)");
        Check(in.tracked_feature, {in.m,kFeatureDimension}, "tracked_feature");
    }
    Tensor Spatial(const SpatialInput& in) {
        if (in.n == 0) return {{0,kFeatureDimension},{}};
        profiling::CpuStage stage("spatial_runtime");
        auto outputs = spatial->Run(in.n, 1, {{"coordinate_info", &in.coordinate_info},
            {"spatial_info", &in.spatial_info}, {"spatial_dist", &in.spatial_dist}}, stream.get());
        auto result = std::move(outputs.at("instance_feature"));
        Finite(result);
        return result;
    }
    TemporalOutput Temporal(int n, const Tensor& feature, const HistoryInput& in) {
        if (n == 0) return {{{0,kFeatureDimension},{}}, {{0,in.m},{}}};
        if (in.m == 0) return {feature, {{n,0},{}}};
        profiling::CpuStage stage("temporal_runtime");
        auto outputs = temporal->Run(n, in.m, {{"instance_feature", &feature}, {"temporal_info", &in.temporal_info},
            {"temporal_dist", &in.temporal_dist}, {"tracked_feature", &in.tracked_feature}}, stream.get());
        TemporalOutput result{std::move(outputs.at("motion_feature")), std::move(outputs.at("affinity_logits"))};
        Finite(result.motion_feature); Finite(result.affinity_logits);
        return result;
    }
    template<class F> Status Execute(F operation) {
        if (!valid) return {ErrorCode::InvalidState, "GRAE execution failed previously; recreate Runtime"};
        try {
            gpu::DeviceScope scope(device);
            operation();
            return {};
        } catch (const DrainFailure& e) { valid = false; return {e.code, e.what()}; }
          catch (const gpu::CudaFailure& e) { valid = false; return {e.code, e.what()}; }
          catch (const Failure& e) {
            if (e.code != ErrorCode::InvalidArgument) valid = false;
            return {e.code, e.what()};
        } catch (const std::bad_alloc&) { return {ErrorCode::OutOfMemory, "GRAE runtime allocation failed"}; }
          catch (const std::exception& e) { valid = false; return {ErrorCode::InternalError, e.what()}; }
    }
};
Runtime::Runtime() = default;
Runtime::~Runtime() = default;
Limits Runtime::limits() const noexcept { return {impl_->model.n.max, impl_->model.m.max}; }
Status Runtime::CheckHealth() const {
    if (!impl_->valid) return {ErrorCode::InvalidState, "GRAE Runtime failed; recreate instance"};
    return {};
}
Status Runtime::Create(const GRAEModelConfig& supplied, int device, std::unique_ptr<Runtime>& output) {
    try {
        Require(device >= 0, "Invalid GPU device", ErrorCode::InvalidArgument);
        Model model=supplied;
        auto status = ValidateModel(model);
        if (!status.ok()) return status;
        int devices = 0;
        PERCEPTION_CUDA(cudaGetDeviceCount(&devices));
        Require(device < devices, "GPU device unavailable", ErrorCode::InvalidArgument);
        gpu::DeviceScope scope(device);
        auto runtime = std::unique_ptr<Runtime>(new Runtime);
        runtime->impl_ = std::make_unique<Impl>(std::move(model), device);
        output = std::move(runtime);
        return {};
    } catch (const gpu::CudaFailure& e) { return {e.code, e.what()}; }
      catch (const Failure& e) { return {e.code, e.what()}; }
      catch (const std::bad_alloc&) { return {ErrorCode::OutOfMemory, "GRAE runtime allocation failed"}; }
      catch (const std::exception& e) { return {ErrorCode::ModelLoadFailed, e.what()}; }
}
Status Runtime::Spatial(const SpatialInput& in, Tensor& output) {
    return impl_->Execute([&] { impl_->Validate(in); auto next = impl_->Spatial(in); output = std::move(next); });
}
Status Runtime::Temporal(const TemporalInput& in, TemporalOutput& output) {
    return impl_->Execute([&] {
        impl_->Validate(in.n, in.history);
        Check(in.instance_feature, {in.n,kFeatureDimension}, "instance_feature");
        auto next = impl_->Temporal(in.n, in.instance_feature, in.history);
        output = std::move(next);
    });
}
Status Runtime::Cascade(const SpatialInput& in, const HistoryInput& history, Output& output) {
    return impl_->Execute([&] {
        profiling::CpuStage stage("runtime_validation");
        impl_->Validate(in); impl_->Validate(in.n, history);
        stage.Stop();
        Output next;
        next.instance_feature = impl_->Spatial(in);
        auto temporal = impl_->Temporal(in.n, next.instance_feature, history);
        next.motion_feature = std::move(temporal.motion_feature);
        next.affinity_logits = std::move(temporal.affinity_logits);
        output = std::move(next);
    });
}
} // namespace perception::grae
