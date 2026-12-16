// Runs the actual private C++ runtime, without trtexec or Python inference.
#include "algorithms/grae_3dmot/runtime.hpp"
#include "algorithms/grae_3dmot/config.hpp"
#include "algorithms/grae_3dmot/features.hpp"
#include <cuda_runtime_api.h>
#include <perception/grae_3dmot.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace perception::grae {void ProbeTracking(const std::string&,int);}
namespace {
namespace fs = std::filesystem;
using namespace perception;
using namespace perception::grae;
void Expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
void Success(const Status& status) {
    Expect(status.ok(), "code=" + std::to_string(static_cast<int>(status.code)) + " " + status.message);
}
Tensor Zeros(std::initializer_list<std::int64_t> shape) {
    std::size_t count = 1;
    for (auto d : shape) count *= static_cast<std::size_t>(d);
    return {shape, std::vector<float>(count, 0.0f)};
}
SpatialInput EmptySpatial() { return {0, Zeros({0,18}), Zeros({0,0,19}), Zeros({0,0})}; }
HistoryInput EmptyHistory(int n, int m) { return {m, Zeros({n,m,12}), Zeros({m,n}), Zeros({m,128})}; }
Tensor Read(const fs::path& directory, const char* name, std::initializer_list<std::int64_t> shape) {
    auto out = Zeros(shape);
    const auto file = directory / (std::string(name) + ".bin");
    const auto bytes = out.values.size() * sizeof(float);
    Expect(fs::file_size(file) == bytes, "Wrong FP32 file size: " + file.string());
    std::ifstream in(file, std::ios::binary);
    in.read(reinterpret_cast<char*>(out.values.data()), static_cast<std::streamsize>(bytes));
    Expect(bool(in), "Cannot read: " + file.string());
    return out;
}
int Dimension(const fs::path& file, int width, int limit) {
    const auto bytes = fs::file_size(file);
    const auto stride = sizeof(float) * width;
    Expect(bytes > 0 && bytes % stride == 0 && bytes / stride <= static_cast<unsigned>(limit), "Invalid input size: " + file.string());
    return static_cast<int>(bytes / stride);
}
SpatialInput ReadSpatial(const fs::path& dir) {
    const int n = Dimension(dir / "coordinate_info.bin", 18, 128);
    return {n, Read(dir,"coordinate_info",{n,18}), Read(dir,"spatial_info",{n,n,19}), Read(dir,"spatial_dist",{n,n})};
}
TemporalInput ReadTemporal(const fs::path& dir) {
    const int n = Dimension(dir / "instance_feature.bin", 128, 128);
    const int m = Dimension(dir / "tracked_feature.bin", 128, 256);
    return {n, Read(dir,"instance_feature",{n,128}), {m, Read(dir,"temporal_info",{n,m,12}),
            Read(dir,"temporal_dist",{m,n}), Read(dir,"tracked_feature",{m,128})}};
}
void Check(const char* name, const Tensor& value, std::initializer_list<std::int64_t> shape) {
    const auto expected = Zeros(shape);
    Expect(value.shape == expected.shape && value.values.size() == expected.values.size(), std::string("Wrong output shape: ") + name);
    Expect(std::all_of(value.values.begin(), value.values.end(), [](float x) { return std::isfinite(x); }), std::string("Non-finite: ") + name);
    std::cout << "PASS " << name << " [";
    for (std::size_t i = 0; i < value.shape.size(); ++i) std::cout << (i ? "," : "") << value.shape[i];
    std::cout << "] finite\n";
}
void RunCase(Runtime& runtime, const fs::path& dir, const std::string& mode) {
    std::cout << "Input: " << dir << '\n';
    if (mode == "spatial") {
        const auto in = ReadSpatial(dir);
        Tensor out; Success(runtime.Spatial(in,out)); Check("instance_feature",out,{in.n,128});
    } else if (mode == "temporal") {
        const auto in = ReadTemporal(dir);
        TemporalOutput out; Success(runtime.Temporal(in,out));
        Check("motion_feature",out.motion_feature,{in.n,128}); Check("affinity_logits",out.affinity_logits,{in.n,in.history.m});
    } else {
        const auto spatial = ReadSpatial(dir);
        const auto temporal = ReadTemporal(dir);
        Expect(spatial.n == temporal.n, "Reference input N mismatch");
        Output out; Success(runtime.Cascade(spatial,temporal.history,out));
        Check("instance_feature",out.instance_feature,{spatial.n,128});
        Check("motion_feature",out.motion_feature,{spatial.n,128});
        Check("affinity_logits",out.affinity_logits,{spatial.n,temporal.history.m});
    }
}
void SpecialCases(Runtime& runtime, const fs::path& small) {
    const auto spatial = ReadSpatial(small);
    const auto temporal = ReadTemporal(small);
    Output out;
    Success(runtime.Cascade(EmptySpatial(),EmptyHistory(0,0),out));
    Check("empty instance",out.instance_feature,{0,128}); Check("empty motion",out.motion_feature,{0,128}); Check("empty affinity",out.affinity_logits,{0,0});
    Success(runtime.Cascade(EmptySpatial(),EmptyHistory(0,3),out)); Check("empty affinity with history",out.affinity_logits,{0,3});
    Tensor empty;
    Success(runtime.Spatial(EmptySpatial(),empty)); Check("empty spatial",empty,{0,128});
    TemporalOutput empty_temporal;
    Success(runtime.Temporal({0,empty,EmptyHistory(0,3)},empty_temporal)); Check("empty temporal",empty_temporal.affinity_logits,{0,3});
    Success(runtime.Cascade(spatial,EmptyHistory(spatial.n,0),out));
    Check("first-frame affinity",out.affinity_logits,{spatial.n,0});
    Expect(out.instance_feature.values == out.motion_feature.values, "First-frame motion must equal spatial feature");
    TemporalOutput first;
    Success(runtime.Temporal({temporal.n,temporal.instance_feature,EmptyHistory(temporal.n,0)},first));
    Expect(first.motion_feature.values == temporal.instance_feature.values, "Temporal M=0 must copy feature");
    const auto old = out.instance_feature.values;
    auto bad_spatial = spatial; bad_spatial.n = 129;
    Expect(runtime.Cascade(bad_spatial,temporal.history,out).code == ErrorCode::InvalidArgument, "N overflow not rejected");
    auto bad_history = temporal.history; bad_history.m = 257;
    Expect(runtime.Cascade(spatial,bad_history,out).code == ErrorCode::InvalidArgument, "M overflow not rejected");
    bad_spatial.n = -1;
    Expect(runtime.Cascade(bad_spatial,temporal.history,out).code == ErrorCode::InvalidArgument, "Negative N not rejected");
    bad_spatial = spatial; bad_spatial.coordinate_info.values.pop_back();
    Expect(runtime.Cascade(bad_spatial,temporal.history,out).code == ErrorCode::InvalidArgument, "Wrong element count not rejected");
    bad_spatial = spatial; bad_spatial.coordinate_info.values[0] = std::numeric_limits<float>::quiet_NaN();
    Expect(runtime.Cascade(bad_spatial,temporal.history,out).code == ErrorCode::InvalidArgument, "NaN input not rejected");
    TemporalInput bad_temporal{2,Zeros({2,128}),EmptyHistory(2,3)};
    bad_temporal.history.temporal_dist.shape = {2,3};
    Expect(runtime.Temporal(bad_temporal,first).code == ErrorCode::InvalidArgument, "Reversed temporal_dist not rejected");
    Expect(out.instance_feature.values == old && out.affinity_logits.shape == std::vector<std::int64_t>({spatial.n,0}), "Failure changed output");
    Expect(runtime.CheckHealth().ok(),"Rejected input invalidated Runtime");
    // A rejected input leaves the runtime usable. Compare wiring against an explicit two-call chain.
    Tensor feature; Success(runtime.Spatial(spatial,feature));
    Success(runtime.Temporal({spatial.n,feature,temporal.history},first));
    Success(runtime.Cascade(spatial,temporal.history,out));
    Expect(out.instance_feature.values == feature.values && out.motion_feature.values == first.motion_feature.values &&
           out.affinity_logits.values == first.affinity_logits.values, "Cascade wiring differs from explicit chain");
    std::cout << "PASS empty/first-frame/capacity/shape/transaction/retry/cascade wiring\n";
}
void GeometrySmoke(Runtime& runtime) {
    // Diagnostic fixtures only: caller-supplied snapshots are never generated
    // by the production geometry/features module or maintained as tracks.
    GRAETrackerConfig config;
    config.object_classes = {{42,"car"},{7,"truck"},{100,"barrier"}};
    FrameContext context;
    context.header = {1700000000123456789LL,23,"ego"};
    context.ego_pose = EgoPose{context.header.timestamp_ns,"diagnostic_reference",
        {{10,-3,1},{std::cos(0.075),std::sin(0.075),0,0}}};
    DetectionResult detections{context.header,{
        {{{1,2,0.5f},4,2,1.5f,0.3f},42,0.9f,Vector2f{1,0.2f}},
        {{{2,1,1},1,1,1,0},100,0.8f,std::nullopt},
        {{{4,3,1},8,2.5f,3,-0.2f},7,0.7f,std::nullopt}}};
    PreparedInput first;
    Success(PrepareInputs(detections,context,config,{},first));
    Expect(first.detections.objects.size()==2 && first.detections.objects[1].original_detection_index==2 &&
           first.detections.objects[0].model_class_index==0 && first.detections.objects[1].model_class_index==6 &&
           first.detections.filtered_detection_indices==std::vector<std::size_t>({1}), "Geometry mapping/filter indices");
    Output out;
    Success(runtime.Cascade(first.features.spatial,first.features.history,out));
    Check("geometry first-frame instance",out.instance_feature,{2,128});
    Check("geometry first-frame motion",out.motion_feature,{2,128});
    Check("geometry first-frame affinity",out.affinity_logits,{2,0});
    Expect(out.motion_feature.values==out.instance_feature.values,"Geometry first-frame copy");
    Detection restored;
    Success(GeometryToEgo(first.detections.objects[0],context,"ego",restored));
    Expect(std::abs(restored.box.center.x-1)<1e-5 && std::abs(restored.box.yaw-0.3f)<1e-5,"SDK/full-pose round trip");
    std::vector<TrackSnapshot> history(3);
    for (std::size_t j=0;j<history.size();++j) {
        history[j].predicted=first.detections.objects[j%2];
        // These positions are explicitly supplied as already predicted fixtures.
        history[j].predicted.center.x+=0.5*double(j+1);
        history[j].predicted.observation_time_ns=context.header.timestamp_ns-static_cast<std::int64_t>(j+1)*250000000;
        for (std::size_t k=0;k<128;++k) history[j].motion_feature[k]=static_cast<float>(j*128+k)/512;
    }
    PreparedInput prepared;
    Success(PrepareInputs(detections,context,config,history,prepared));
    Tensor spatial;
    Success(runtime.Spatial(prepared.features.spatial,spatial));
    Check("geometry standalone spatial",spatial,{2,128});
    TemporalOutput temporal;
    Success(runtime.Temporal({2,spatial,prepared.features.history},temporal));
    Check("geometry standalone temporal motion",temporal.motion_feature,{2,128});
    Check("geometry standalone temporal affinity",temporal.affinity_logits,{2,3});
    Success(runtime.Cascade(prepared.features.spatial,prepared.features.history,out));
    Check("geometry cascade motion",out.motion_feature,{2,128});
    Check("geometry cascade affinity",out.affinity_logits,{2,3});
    Expect(out.instance_feature.values==spatial.values && out.motion_feature.values==temporal.motion_feature.values &&
           out.affinity_logits.values==temporal.affinity_logits.values,"Geometry cascade wiring");
    detections.objects.clear();
    Success(PrepareInputs(detections,context,config,history,prepared));
    Success(runtime.Cascade(prepared.features.spatial,prepared.features.history,out));
    Check("geometry empty instance",out.instance_feature,{0,128});
    Check("geometry empty motion",out.motion_feature,{0,128});
    Check("geometry empty affinity with history",out.affinity_logits,{0,3});
    Success(PrepareInputs(detections,context,config,{},prepared));
    Success(runtime.Cascade(prepared.features.spatial,prepared.features.history,out));
    Check("geometry empty first frame",out.affinity_logits,{0,0});
    std::cout << "PASS SDK DetectionResult/FrameContext -> geometry/features -> real Spatial/Temporal/Cascade\n";
}
} // namespace
int main(int argc, char** argv) {
    try {
        std::string model, deployment, mode = "cascade";
        fs::path input;
        int device = 0;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help") {
                std::cout << "grae_3dmot_module_probe --model model.yaml [--deployment deployment.yaml] --device 0 "
                             "--mode load|spatial|temporal|cascade|suite|geometry|tracking [--input directory]\n"
                             "suite input is the reference root; spatial/temporal/cascade take one nN_mM directory. geometry/tracking use SDK fixtures.\n";
                return 0;
            }
            Expect(i + 1 < argc, "Missing argument value: " + arg);
            const std::string value = argv[++i];
            if (arg == "--model") model = value;
            else if (arg == "--deployment") deployment = value;
            else if (arg == "--input") input = value;
            else if (arg == "--device") { std::size_t used=0; device=std::stoi(value,&used); Expect(used==value.size(), "Invalid device"); }
            else if (arg == "--mode") mode = value;
            else throw std::runtime_error("Unknown argument: " + arg);
        }
        Expect(mode == "load" || mode == "spatial" || mode == "temporal" || mode == "cascade" || mode == "suite" || mode == "geometry" || mode == "tracking", "Unknown mode");
        if (model.empty()) { std::cout << "SKIP: no external model config supplied (--model)\n"; return 77; }
        if (!deployment.empty()) {
            GRAETrackerConfig config; Success(LoadGRAETrackerConfig(deployment,config));
            std::cout << "PASS deployment configuration\n";
        }
        // Explicit missing/invalid assets are FAIL even on a host without a GPU.
        Model checked_model;
        Success(LoadModel(model,checked_model));
        int device_count = 0;
        const auto gpu_status = cudaGetDeviceCount(&device_count);
        if (gpu_status == cudaErrorNoDevice || gpu_status == cudaErrorInsufficientDriver ||
            (gpu_status == cudaSuccess && device_count == 0)) {
            std::cout << "SKIP: CUDA GPU/driver unavailable\n";
            return 77;
        }
        Expect(gpu_status == cudaSuccess, std::string("CUDA initialization: ") + cudaGetErrorString(gpu_status));
        if (mode == "tracking") { ProbeTracking(model,device); return 0; }
        std::unique_ptr<Runtime> runtime;
        Success(Runtime::Create(model,device,runtime));
        Expect(runtime->limits().n==checked_model.n.max && runtime->limits().m==checked_model.m.max &&
               runtime->CheckHealth().ok(),"Validated engine limits/health");
        std::cout << "PASS CUDA initialization, Spatial/Temporal engine loading and tensor/profile contracts\n";
        if (mode == "load") return 0;
        if (mode == "geometry") { GeometrySmoke(*runtime); return 0; }
        Expect(!input.empty(), "--input required for inference");
        if (mode == "suite") {
            for (const auto* size : {"n1_m1","n64_m48","n1_m1"})
                for (const auto* stage : {"spatial","temporal","cascade"}) RunCase(*runtime,input/size,stage);
            SpecialCases(*runtime,input/"n1_m1");
            for (int i = 0; i < 3; ++i) {
                runtime.reset();
                Success(Runtime::Create(model,device,runtime));
                RunCase(*runtime,input/"n1_m1","cascade");
            }
            // Factory failure must preserve a previously usable instance.
            auto* old = runtime.get();
            Expect(!Runtime::Create(model + ".missing",device,runtime).ok() && runtime.get() == old, "Failed creation replaced runtime");
            RunCase(*runtime,input/"n1_m1","cascade");
            std::cout << "PASS dynamic shape switching and repeated creation/destruction\n";
        } else RunCase(*runtime,input,mode);
        return 0;
    } catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << '\n'; return 1; }
}
