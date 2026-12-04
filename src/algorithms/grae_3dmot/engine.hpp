#pragma once
#include "config.hpp"
#include "runtime.hpp"
#include "common/cuda.hpp"
#include <map>
#include <memory>

namespace perception::grae {
// GRAE-only TensorRT adapter. Must be constructed/called/destroyed on its device.
class Engine {
public:
    Engine(const Model&, bool spatial);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    std::map<std::string, Tensor> Run(int n, int m, const std::map<std::string, const Tensor*>& inputs, cudaStream_t);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace perception::grae
