#pragma once
// GRAE family model contract/geometry errors; no tracker state or policy.
#include <perception/grae_3dmot.hpp>
#include "contract.hpp"
#include <stdexcept>
namespace perception::grae {
struct Failure : std::runtime_error {
    ErrorCode code;
    Failure(ErrorCode c, const std::string& message) : std::runtime_error(message), code(c) {}
};
inline void Require(bool condition, const std::string& message, ErrorCode code) {
    if (!condition) throw Failure(code, message);
}
using Profile = GRAEOptimizationProfile;
using Model = GRAEModelConfig;
// No GPU access; shared by the YAML and typed configuration entry points.
Status ValidateModel(const Model&);
} // namespace perception::grae
