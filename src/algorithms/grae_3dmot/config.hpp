#pragma once
// Private GRAE model contract; never installed as SDK API.
#include <perception/grae_3dmot.hpp>
#include "contract.hpp"
#include <stdexcept>
#include <string>
#include <vector>

namespace perception::grae {
struct Failure : std::runtime_error {
    ErrorCode code;
    Failure(ErrorCode c, const std::string& message) : std::runtime_error(message), code(c) {}
};
inline void Require(bool condition, const std::string& message, ErrorCode code) {
    if (!condition) throw Failure(code, message);
}
struct Profile { int min{1}, opt{1}, max{1}; };
struct Model {
    std::string spatial_engine, temporal_engine;
    Profile n, m;
    int feature_dimension{kFeatureDimension};
    std::vector<std::string> classes;
};
// Transactional: failure preserves output; no GPU required.
Status LoadModel(const std::string& path, Model& output);
} // namespace perception::grae
