#pragma once
#include "profiling.hpp"
#include <cuda_runtime_api.h>

namespace perception::profiling {
// Per runtime event pool. No synchronization is added. End markers must be
// recorded BEFORE an existing stream synchronization; Collect runs after it.
class GpuProfiler {
    struct Pair { cudaEvent_t start{nullptr}, end{nullptr}; const char* name{nullptr}; bool stopped{false}; };
    std::array<Pair,64> pairs_{};
    std::size_t count_{0};
    int device_{-1};
public:
    GpuProfiler() = default;
    GpuProfiler(const GpuProfiler&) = delete;
    GpuProfiler& operator=(const GpuProfiler&) = delete;
    ~GpuProfiler() {
        if(device_<0) return;
        int previous=-1;
        if(cudaGetDevice(&previous)!=cudaSuccess || cudaSetDevice(device_)!=cudaSuccess) return;
        for(auto& p:pairs_) {if(p.start) (void)cudaEventDestroy(p.start); if(p.end) (void)cudaEventDestroy(p.end);}
        if(previous!=device_) (void)cudaSetDevice(previous);
    }
    void Begin() noexcept {count_=0;}
    int Start(const char* name,cudaStream_t stream) noexcept {
        if(!Active()) return -1;
        if(count_==pairs_.size()) {Incomplete(); return -1;}
        auto& p=pairs_[count_]; p.name=name; p.stopped=false;
        if(device_<0 && cudaGetDevice(&device_)!=cudaSuccess) {Incomplete();return -1;}
        if((!p.start && cudaEventCreate(&p.start)!=cudaSuccess) ||
           (!p.end && cudaEventCreate(&p.end)!=cudaSuccess) ||
           cudaEventRecord(p.start,stream)!=cudaSuccess) {Incomplete();return -1;}
        return static_cast<int>(count_++);
    }
    void Stop(int token,cudaStream_t stream) noexcept {
        if(token<0) return;
        auto& p=pairs_[token];
        p.stopped=cudaEventRecord(p.end,stream)==cudaSuccess;
        if(!p.stopped) Incomplete();
    }
    void Collect() noexcept {
        if(!Active()) return;
        for(std::size_t i=0;i<count_;++i) {
            const auto& p=pairs_[i]; float ms=0;
            if(!p.stopped || cudaEventElapsedTime(&ms,p.start,p.end)!=cudaSuccess) Incomplete();
            else Add(p.name,"gpu",ms);
        }
    }
};
} // namespace perception::profiling
