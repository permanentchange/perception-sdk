// Classification only: no GPU fault is injected and no CUDA work is submitted.
#include "algorithms/grae_3dmot/engine.hpp"
#include <iostream>
#include <stdexcept>
#include <cstring>

int main() {
    using namespace perception;
    using namespace perception::grae;
    try {
        std::exception_ptr original;
        try { throw std::bad_alloc(); } catch (...) { original=std::current_exception(); }
        bool host_oom=false;
        try { RethrowAfterDrain(original,cudaSuccess); }
        catch (const std::bad_alloc&) { host_oom=true; }
        if (!host_oom) throw std::runtime_error("successful drain must retain host OOM type");
        for (auto error : {cudaErrorIllegalAddress,cudaErrorLaunchFailure,cudaErrorMemoryAllocation,cudaErrorInvalidValue}) {
            bool caught=false;
            try { RethrowAfterDrain(original,error); }
            catch (const DrainFailure& e) {
                caught=true;
                const auto expected=error==cudaErrorMemoryAllocation ? ErrorCode::OutOfMemory :
                    error==cudaErrorInvalidValue ? ErrorCode::CudaError : ErrorCode::DeviceLost;
                if (e.code!=expected || !std::strstr(e.what(),"bad_alloc") || !std::strstr(e.what(),"drain"))
                    throw std::runtime_error("drain classification/original diagnostic lost");
            }
            if (!caught) throw std::runtime_error("failed drain must override recoverable OOM");
        }
        try { throw Failure(ErrorCode::InvalidArgument,"input marker"); }
        catch (...) { original=std::current_exception(); }
        try { RethrowAfterDrain(original,cudaSuccess); }
        catch (const Failure& e) {
            if (e.code!=ErrorCode::InvalidArgument) throw;
            std::cout<<"PASS successful drain preserves initiating error; failed drain propagates CUDA failure\n";
            return 0;
        }
        throw std::runtime_error("initiating exception not propagated");
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
