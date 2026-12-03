#pragma once
// [EXAMPLE ONLY] Shared demo reporting, timing, and profiling helpers.
// Namespace perception::example is NOT an installed SDK API namespace;
// the imported profiling types/functions in <perception/...> ARE public.
// Inference itself is always invoked through a public detector interface.
#include <perception/profiling.hpp>
#include <perception/version.hpp>
#include <perception/types/results.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#ifdef PERCEPTION_DEMO_CUDA
#include <cuda_runtime_api.h>
#endif

namespace perception::example {
using BenchmarkClock = std::chrono::steady_clock;
inline double Elapsed(BenchmarkClock::time_point t) {
    return std::chrono::duration<double,std::milli>(BenchmarkClock::now()-t).count();
}
inline int BenchmarkCount(const char* text,int minimum) {
    const std::string value=text;std::size_t used=0;const auto n=std::stoll(value,&used);
    if(used!=value.size() || n<minimum || n>1000000) throw std::invalid_argument("Invalid benchmark iteration count");
    return static_cast<int>(n);
}
inline std::string Quote(const std::string& value) {
    std::ostringstream out;out<<'"';
    for(unsigned char c:value) {
        if(c=='"'||c=='\\') out<<'\\'<<c;
        else if(c<32) out<<"\\u00"<<std::hex<<std::setw(2)<<std::setfill('0')<<int(c)<<std::dec;
        else out<<c;
    }
    out<<'"';return out.str();
}
inline void WriteDetections(std::ostream& out,const DetectionResult& result) {
    out<<'[';bool first=true;
    for(const auto& d:result.objects) {
        if(!first)out<<',';
        first=false;
        const auto& b=d.box;
        out<<"{\"class_id\":"<<d.class_id<<",\"score\":"<<d.score<<",\"box\":["
           <<b.center.x<<','<<b.center.y<<','<<b.center.z<<','<<b.length<<','<<b.width<<','<<b.height<<','<<b.yaw<<"],\"velocity\":";
        if(d.velocity)out<<'['<<d.velocity->x<<','<<d.velocity->y<<']';else out<<"null";
        out<<'}';
    }
    out<<']';
}
inline void WriteGpu(std::ostream& out,int device) {
#ifdef PERCEPTION_DEMO_CUDA
    cudaDeviceProp p{};int driver=0,runtime=0;char bus[32]{};
    auto check=[](cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));};
    check(cudaGetDeviceProperties(&p,device));check(cudaDriverGetVersion(&driver));check(cudaRuntimeGetVersion(&runtime));
    check(cudaDeviceGetPCIBusId(bus,sizeof(bus),device));
    out<<"{\"logical_device\":"<<device<<",\"name\":"<<Quote(p.name)<<",\"pci_bus_id\":"<<Quote(bus)
       <<",\"compute_capability\":"<<Quote(std::to_string(p.major)+"."+std::to_string(p.minor))
       <<",\"total_memory_bytes\":"<<p.totalGlobalMem<<",\"cuda_driver_api\":"<<driver<<",\"cuda_runtime\":"<<runtime<<'}';
#else
    out<<"{\"logical_device\":"<<device<<",\"runtime_query_available\":false}";
#endif
}
struct BenchmarkFrame {std::string id;std::size_t points;};
// All input loading and device-input uploads must finish before entering here.
// Calls cycle over frames. Warmup is a total call count, not a per-frame count.
// Keep every measured result in memory, and serialize only after the hot loop.
// This also provides output evidence for offline profiling equivalence checks.
template<class Infer>
int RunBenchmark(const std::string& output,const std::string& algorithm,double init_ms,int device,
                 int warmup,int iterations,bool profile,const std::vector<BenchmarkFrame>& frames,Infer infer) {
    if(frames.empty())throw std::invalid_argument("No benchmark frames");
    if(std::filesystem::exists(output))throw std::runtime_error("Refusing to overwrite benchmark output");
    struct Reset {~Reset(){SetInferenceProfilingEnabled(false);}} reset;
    SetInferenceProfilingEnabled(profile);
    for(int i=0;i<warmup;++i) {DetectionResult result;auto s=infer(std::size_t(i)%frames.size(),result);if(!s.ok())throw std::runtime_error(s.message);}
    struct Row {double ms;std::size_t frame;DetectionResult result;InferenceProfile profile;};
    std::vector<Row> rows;rows.reserve(iterations);
    for(int i=0;i<iterations;++i) {
        Row row{};row.frame=std::size_t(i)%frames.size();
        const auto start=BenchmarkClock::now();
        const auto status=infer(row.frame,row.result);
        row.ms=Elapsed(start);
        if(!status.ok())throw std::runtime_error("Infer failed: "+status.message);
        if(profile) {
            row.profile=GetLastInferenceProfile();
            if(!row.profile.success || !row.profile.complete || row.profile.algorithm.empty())
                throw std::runtime_error("Incomplete inference profile");
        }
        rows.push_back(std::move(row));
    }
    std::ofstream out(output);if(!out)throw std::runtime_error("Cannot create benchmark output");
    out<<std::setprecision(12)<<"{\"record_type\":\"metadata\",\"algorithm\":"<<Quote(algorithm)
       <<",\"initialization_ms\":"<<init_ms<<",\"warmup\":"<<warmup<<",\"iterations\":"<<iterations
       <<",\"profile\":"<<(profile?"true":"false")<<",\"sdk_build\":"<<Quote(GetBuildInfo())<<",\"gpu\":";
    WriteGpu(out,device);out<<"}\n";
    for(std::size_t i=0;i<rows.size();++i) {
        const auto& r=rows[i];const auto& f=frames[r.frame];
        out<<"{\"record_type\":\"measurement\",\"iteration\":"<<i<<",\"frame\":"<<Quote(f.id)
           <<",\"input_points\":"<<f.points<<",\"detection_count\":"<<r.result.objects.size()<<",\"infer_ms\":"<<r.ms;
        if(profile) out<<",\"profile_wall_ms\":"<<r.profile.wall_ms;
        out<<",\"stages\":[";bool first=true;
        for(const auto& s:r.profile.stages) {
            if(!first)out<<',';
            first=false;
            out<<"{\"name\":"<<Quote(s.name)<<",\"timer\":"<<Quote(s.timer)<<",\"elapsed_ms\":"<<s.elapsed_ms<<'}';
        }
        out<<"],\"detections\":";WriteDetections(out,r.result);out<<"}\n";
    }
    out.close();if(!out)throw std::runtime_error("Benchmark output write failed");
    return 0;
}
} // namespace perception::example
