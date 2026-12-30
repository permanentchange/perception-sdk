#pragma once
#include <perception/export.hpp>
#include <string>
#include <vector>

namespace perception {
struct ProfileStage {
    std::string name;
    // "cpu": steady_clock host interval (may include submission/wait).
    // "gpu": CUDA Event interval on the stage's stream (streams may overlap).
    std::string timer;
    double elapsed_ms{0};
};
struct InferenceProfile {
    std::string algorithm;
    double wall_ms{0};
    bool success{false};
    bool complete{true};
    std::vector<ProfileStage> stages;
};
// Opt in on the thread calling Infer, Update or Predict; disabled by default. Does not
// change any algorithm/config layout. Instances retain and reuse their CUDA Events.
// Disabling clears the thread's last profile. Same-instance serial-use rules apply.
PERCEPTION_API void SetInferenceProfilingEnabled(bool enabled) noexcept;
// Snapshot of the last profiled Infer, Update or Predict on this thread; empty if disabled/no call yet.
// Copies/allocations happen here, outside the algorithm call. Failed calls have success=false.
// Fixed detector/GRAE compositions publish one profile with detector./tracker.
// stages; CV compositions also expose predictor. stages. Includes cpu "call" and "profile_wall" intervals for each component.
[[nodiscard]] PERCEPTION_API InferenceProfile GetLastInferenceProfile();
} // namespace perception
