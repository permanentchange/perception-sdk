#pragma once
#include <perception/profiling.hpp>
#include <array>
#include <chrono>
#include <cstddef>

namespace perception::profiling {
using Clock = std::chrono::steady_clock;
bool Active() noexcept;
void Add(const char* name, const char* timer, double ms) noexcept;
void Incomplete() noexcept;
class InferenceScope {
public:
    explicit InferenceScope(const char* algorithm) noexcept;
    ~InferenceScope();
    void Success() noexcept;
private:
    bool enabled_;
    Clock::time_point start_;
};
class CpuStage {
public:
    explicit CpuStage(const char* name) noexcept : enabled_(Active()), name_(name) {
        if (enabled_) start_ = Clock::now();
    }
    ~CpuStage() { Stop(); }
    void Stop() noexcept {
        if (enabled_ && name_) {
            Add(name_, "cpu", std::chrono::duration<double,std::milli>(Clock::now()-start_).count());
            name_ = nullptr;
        }
    }
    void Next(const char* name) noexcept {
        Stop(); name_ = name;
        if (enabled_) start_ = Clock::now();
    }
private:
    bool enabled_;
    const char* name_;
    Clock::time_point start_;
};
} // namespace perception::profiling
