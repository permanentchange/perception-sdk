#pragma once
#include "common/cuda.hpp"
#include <stdexcept>

namespace perception::bevfusion_det {
// Private, serial-use scheduling resources. The caller submits the whole camera
// branch first, then LiDAR on Main(), then JoinCamera() before fusion. Correctness
// events are independent of the optional profiling event pool.
class BranchSchedule {
public:
    BranchSchedule() {
        PERCEPTION_CUDA(cudaGetDevice(&device_));
        try {
            PERCEPTION_CUDA(cudaStreamCreateWithFlags(&main_,cudaStreamNonBlocking));
            PERCEPTION_CUDA(cudaStreamCreateWithFlags(&camera_,cudaStreamNonBlocking));
            PERCEPTION_CUDA(cudaEventCreateWithFlags(&camera_ready_,cudaEventDisableTiming));
        } catch(...) {Release();throw;}
    }
    ~BranchSchedule() {Release();}
    BranchSchedule(const BranchSchedule&)=delete;
    BranchSchedule& operator=(const BranchSchedule&)=delete;
    cudaStream_t Main() const noexcept {return main_;}
    cudaStream_t Camera() const noexcept {return camera_;}
    // The previous call must have completed or been drained before reuse.
    void BeginFrame() noexcept {camera_recorded_=false;}
    void RecordCameraReady() {
        PERCEPTION_CUDA(cudaEventRecord(camera_ready_,camera_));
        camera_recorded_=true;
    }
    void JoinCamera() {
        if(!camera_recorded_)throw std::logic_error("Camera completion not recorded for this frame");
        PERCEPTION_CUDA(cudaStreamWaitEvent(main_,camera_ready_,0));
        camera_recorded_=false;
    }
    // Also covers failures BEFORE recording/joining the camera event. Always try
    // both streams, even if the first synchronization reports a CUDA error.
    cudaError_t Drain() noexcept {
        if(device_<0)return cudaSuccess;
        int previous=-1;auto status=cudaGetDevice(&previous);
        if(status!=cudaSuccess)return status;
        if(previous!=device_) {
            status=cudaSetDevice(device_);
            if(status!=cudaSuccess)return status;
        }
        status=DrainSelected();
        if(previous!=device_) {
            const auto restore=cudaSetDevice(previous);
            if(status==cudaSuccess)status=restore;
        }
        return status;
    }
private:
    cudaError_t DrainSelected() noexcept {
        const auto a=camera_?cudaStreamSynchronize(camera_):cudaSuccess;
        const auto b=main_?cudaStreamSynchronize(main_):cudaSuccess;
        camera_recorded_=false;
        return a!=cudaSuccess?a:b;
    }
    void Release() noexcept {
        if(device_<0)return;
        int previous=-1;
        if(cudaGetDevice(&previous)!=cudaSuccess)return;
        if(previous!=device_ && cudaSetDevice(device_)!=cudaSuccess)return;
        (void)DrainSelected();
        if(camera_ready_)(void)cudaEventDestroy(camera_ready_);
        if(camera_)(void)cudaStreamDestroy(camera_);
        if(main_)(void)cudaStreamDestroy(main_);
        camera_ready_=nullptr;camera_=nullptr;main_=nullptr;
        if(previous!=device_)(void)cudaSetDevice(previous);
        device_=-1;
    }
    int device_{-1};
    cudaStream_t main_{nullptr},camera_{nullptr};
    cudaEvent_t camera_ready_{nullptr};
    bool camera_recorded_{false};
};
} // namespace perception::bevfusion_det
