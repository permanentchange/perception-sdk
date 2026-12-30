#pragma once
#include <perception/profiling.hpp>
#include <array>
#include <chrono>
#include <cstddef>

namespace perception::profiling {
using Clock = std::chrono::steady_clock;
bool Active() noexcept;
// Private fixed-capacity recording. Names/prefixes have static storage duration;
// public strings are materialized only by GetLastInferenceProfile().
struct RecordedSample {
    const char* name{nullptr};
    const char* timer{nullptr};
    double ms{0};
    const char* prefix{""};
};
class CompositionScope {
public:
    explicit CompositionScope(const char* algorithm) noexcept;
    ~CompositionScope();
    Clock::time_point BeginComponent() const noexcept;
    void Capture(const char* prefix, Clock::time_point begin) noexcept;
    void Success() noexcept { success_ = true; }
    void Incomplete() noexcept { complete_ = false; }
private:
    void Append(RecordedSample sample) noexcept;
    const char* algorithm_;
    bool enabled_, success_{false}, complete_{true};
    Clock::time_point start_{};
    std::array<RecordedSample,128> samples_{};
    std::size_t count_{0};
};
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
