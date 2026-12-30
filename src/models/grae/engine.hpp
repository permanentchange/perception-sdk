#pragma once
#include "config.hpp"
#include "runtime.hpp"
#include "common/cuda.hpp"
#include <map>
#include <memory>
#include <exception>

namespace perception::grae {
// Fixed storage avoids allocating diagnostic strings while handling host OOM.
struct DrainFailure : std::exception {
    ErrorCode code;
    DrainFailure(std::exception_ptr original, cudaError_t drained) noexcept;
    const char* what() const noexcept override { return message.data(); }
private:
    std::array<char,2048> message{};
};
// Rethrow the initiating failure unless draining revealed a CUDA failure.
// Kept separate so classification can be tested without faulting a GPU.
[[noreturn]] void RethrowAfterDrain(std::exception_ptr original, cudaError_t drained);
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
