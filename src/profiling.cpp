#include "profiling.hpp"
#include <cstring>

namespace perception {
namespace {
struct State {
    bool enabled{false}, active{false}, success{false}, complete{true};
    const char* algorithm{nullptr};
    double wall_ms{0};
    std::array<profiling::RecordedSample,128> samples{};
    std::size_t count{0};
};
thread_local State state;
}
void SetInferenceProfilingEnabled(bool enabled) noexcept {
    state = State{}; state.enabled = enabled;
}
InferenceProfile GetLastInferenceProfile() {
    InferenceProfile out;
    if (!state.algorithm) return out;
    out.algorithm=state.algorithm; out.wall_ms=state.wall_ms;
    out.success=state.success; out.complete=state.complete;
    out.stages.reserve(state.count);
    for (std::size_t i=0;i<state.count;++i) {
        const auto& s=state.samples[i];
        out.stages.push_back({std::string(s.prefix)+s.name,s.timer,s.ms});
    }
    return out;
}
namespace profiling {
bool Active() noexcept { return state.active; }
CompositionScope::CompositionScope(const char* algorithm) noexcept
    : algorithm_(algorithm), enabled_(state.enabled) {
    if (!enabled_) return;
    start_=Clock::now();
    state=State{};state.enabled=true;
}
Clock::time_point CompositionScope::BeginComponent() const noexcept {
    return enabled_ ? Clock::now() : Clock::time_point{};
}
void CompositionScope::Append(RecordedSample sample) noexcept {
    if (count_==samples_.size()) {complete_=false;return;}
    samples_[count_++]=sample;
}
void CompositionScope::Capture(const char* prefix,Clock::time_point begin) noexcept {
    if (!enabled_) return;
    Append({"call","cpu",std::chrono::duration<double,std::milli>(Clock::now()-begin).count(),prefix});
    if (!state.algorithm) {complete_=false;return;}
    complete_=complete_ && state.complete;
    Append({"profile_wall","cpu",state.wall_ms,prefix});
    for (std::size_t i=0;i<state.count;++i) {
        auto sample=state.samples[i];
        // An outer CV composition captures the detector/tracker composition with
        // an empty prefix, retaining those stages' original ownership.
        if (sample.prefix[0] && prefix[0]) {complete_=false;continue;}
        if (!sample.prefix[0]) sample.prefix=prefix;
        Append(sample);
    }
    state=State{};state.enabled=true;
}
CompositionScope::~CompositionScope() {
    if (!enabled_) return;
    state=State{};state.enabled=true;state.algorithm=algorithm_;
    state.success=success_;state.complete=complete_;state.count=count_;
    state.samples=samples_;
    state.wall_ms=std::chrono::duration<double,std::milli>(Clock::now()-start_).count();
}
void Incomplete() noexcept { if (state.active) state.complete=false; }
void Add(const char* name,const char* timer,double ms) noexcept {
    if (!state.active) return;
    for (std::size_t i=0;i<state.count;++i) {
        auto& s=state.samples[i];
        if (std::strcmp(s.name,name)==0 && std::strcmp(s.timer,timer)==0) {s.ms+=ms; return;}
    }
    if (state.count==state.samples.size()) {Incomplete(); return;}
    state.samples[state.count++]={name,timer,ms};
}
InferenceScope::InferenceScope(const char* algorithm) noexcept : enabled_(state.enabled) {
    if (!enabled_) return;
    start_=Clock::now(); state.active=true; state.algorithm=algorithm;
    state.count=0; state.wall_ms=0; state.success=false; state.complete=true;
}
InferenceScope::~InferenceScope() {
    if (!enabled_) return;
    state.wall_ms=std::chrono::duration<double,std::milli>(Clock::now()-start_).count();
    state.active=false;
}
void InferenceScope::Success() noexcept {if(enabled_) state.success=true;}
}
} // namespace perception
