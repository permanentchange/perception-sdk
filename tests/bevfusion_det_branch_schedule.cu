// GPU-only scheduling regression; no TensorRT Engine or model assets required.
#include "algorithms/bevfusion_det/branch_schedule.hpp"
#include "gpu_profiling.hpp"
#include "common/cuda.hpp"
#include <cuda_runtime.h>
#include <iostream>
#include <memory>
#include <vector>

#define CHECK(x) do {if(!(x))throw std::runtime_error(#x);}while(false)
namespace {
using namespace perception;
using bevfusion_det::BranchSchedule;
using gpu::DeviceBytes;
constexpr int kCount=513,kGuard=16;
struct DrainOnExit {
    BranchSchedule& schedule;
    ~DrainOnExit(){(void)schedule.Drain();}
};
__global__ void Fill(int* out,int n,int seed,unsigned long long delay) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const auto start=clock64();
    while(clock64()-start<delay){}
    out[i]=seed+i;
}
__global__ void Fuse(const int* camera,const int* lidar,int* out,int n) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)out[i]=camera[i]+lidar[i];
}
void FillOn(DeviceBytes& out,int seed,unsigned long long delay,cudaStream_t stream) {
    Fill<<<(kCount+127)/128,128,0,stream>>>(out.as<int>(),kCount,seed,delay);
    PERCEPTION_CUDA(cudaGetLastError());
}
void ExpectUnrecorded(BranchSchedule& schedule) {
    bool rejected=false;
    try {schedule.JoinCamera();}catch(const std::logic_error&){rejected=true;}
    CHECK(rejected);
}
void TestJoinAndReuse() {
    BranchSchedule schedule;
    DeviceBytes camera,lidar,out;
    camera.Reserve(kCount*sizeof(int));lidar.Reserve(kCount*sizeof(int));
    out.Reserve((kCount+kGuard)*sizeof(int));
    std::vector<int> actual(kCount+kGuard);
    profiling::GpuProfiler profiler;
    DrainOnExit drain{schedule};
    CHECK(schedule.Main()!=nullptr && schedule.Camera()!=nullptr && schedule.Main()!=schedule.Camera());
    unsigned main_flags=0,camera_flags=0;
    PERCEPTION_CUDA(cudaStreamGetFlags(schedule.Main(),&main_flags));
    PERCEPTION_CUDA(cudaStreamGetFlags(schedule.Camera(),&camera_flags));
    CHECK((main_flags&cudaStreamNonBlocking)!=0 && (camera_flags&cudaStreamNonBlocking)!=0);
    for(int frame=0;frame<12;++frame) {
        const bool enabled=frame%3!=0;
        SetInferenceProfilingEnabled(frame%2!=0);
        {
            profiling::InferenceScope scope("BEVFusionDetBranchSchedule");
            profiler.Begin();schedule.BeginFrame();ExpectUnrecorded(schedule);
            PERCEPTION_CUDA(cudaMemsetAsync(out.data(),0x5a,(kCount+kGuard)*sizeof(int),schedule.Main()));
            // Camera submitted first. Alternate which branch is slower; no
            // requirement that this hardware actually overlaps their execution.
            int token=profiler.Start("test_camera",schedule.Camera());
            if(enabled)FillOn(camera,frame*7,frame%2?200000:0,schedule.Camera());
            else PERCEPTION_CUDA(cudaMemsetAsync(camera.data(),0,kCount*sizeof(int),schedule.Camera()));
            profiler.Stop(token,schedule.Camera());schedule.RecordCameraReady();
            token=profiler.Start("test_lidar",schedule.Main());
            FillOn(lidar,frame*11,frame%2?0:200000,schedule.Main());
            profiler.Stop(token,schedule.Main());
            token=profiler.Start("test_join",schedule.Main());
            schedule.JoinCamera();profiler.Stop(token,schedule.Main());
            Fuse<<<(kCount+127)/128,128,0,schedule.Main()>>>(camera.as<int>(),lidar.as<int>(),out.as<int>(),kCount);
            PERCEPTION_CUDA(cudaGetLastError());
            PERCEPTION_CUDA(cudaMemcpyAsync(actual.data(),out.data(),actual.size()*sizeof(int),cudaMemcpyDeviceToHost,schedule.Main()));
            PERCEPTION_CUDA(cudaStreamSynchronize(schedule.Main()));
            // Only Main() was explicitly fenced. The join must cover Camera().
            PERCEPTION_CUDA(cudaStreamQuery(schedule.Camera()));profiler.Collect();scope.Success();
        }
        for(int i=0;i<kCount;++i)CHECK(actual[i]==frame*11+i+(enabled?frame*7+i:0));
        for(int i=kCount;i<kCount+kGuard;++i)CHECK(actual[i]==0x5a5a5a5a);
        if(frame%2) {
            const auto p=GetLastInferenceProfile();CHECK(p.success&&p.complete&&p.stages.size()==3);
        }
        SetInferenceProfilingEnabled(false);
    }
}
struct InjectedFailure {};
void TestPreNetworkRejectionAndRetry() {
    using bevfusion_det::FramePhase;
    using bevfusion_det::DrainRejectedFrame;
    using bevfusion_det::RecordDrainStatus;
    BranchSchedule schedule;
    DeviceBytes camera,lidar,out;
    camera.Reserve(kCount*sizeof(int));lidar.Reserve(kCount*sizeof(int));out.Reserve(kCount*sizeof(int));
    std::vector<int> actual(kCount);
    DrainOnExit drain{schedule};
    bool invalid=false,lost=false;
    DrainRejectedFrame(schedule,FramePhase::Input,invalid,lost);
    CHECK(!invalid&&!lost);

    // Mirror Runtime's preprocessing -> host check -> networks boundary. Reject
    // after successful preprocessing submission, before recording camera_ready
    // or calling either network. Reuse the same streams/buffers on the next frame.
    for(int frame=0;frame<6;++frame) {
        const int seed=100*frame;
        schedule.BeginFrame();
        FillOn(lidar,seed,0,schedule.Main());
        PERCEPTION_CUDA(cudaStreamSynchronize(schedule.Main())); // Voxel metadata fence.
        auto phase=FramePhase::Preprocessing;
        try {
            FillOn(camera,seed+1,200000,schedule.Camera());
            phase=FramePhase::PreNetworkChecks;
            throw InjectedFailure{}; // Simulated host capacity rejection.
        } catch(const InjectedFailure&) {DrainRejectedFrame(schedule,phase,invalid,lost);}
        CHECK(!invalid&&!lost);
        PERCEPTION_CUDA(cudaStreamQuery(schedule.Camera()));
        PERCEPTION_CUDA(cudaStreamQuery(schedule.Main()));
        ExpectUnrecorded(schedule);
        PERCEPTION_CUDA(cudaMemcpy(actual.data(),camera.data(),actual.size()*sizeof(int),cudaMemcpyDeviceToHost));
        for(int i=0;i<kCount;++i)CHECK(actual[i]==seed+1+i);

        schedule.BeginFrame();
        FillOn(camera,seed+2,0,schedule.Camera());
        schedule.RecordCameraReady();
        FillOn(lidar,seed+3,0,schedule.Main());
        schedule.JoinCamera();
        Fuse<<<(kCount+127)/128,128,0,schedule.Main()>>>(camera.as<int>(),lidar.as<int>(),out.as<int>(),kCount);
        PERCEPTION_CUDA(cudaGetLastError());
        PERCEPTION_CUDA(cudaMemcpyAsync(actual.data(),out.data(),actual.size()*sizeof(int),cudaMemcpyDeviceToHost,schedule.Main()));
        PERCEPTION_CUDA(cudaStreamSynchronize(schedule.Main()));
        for(int i=0;i<kCount;++i)CHECK(actual[i]==2*seed+5+2*i);
        PERCEPTION_CUDA(cudaStreamQuery(schedule.Camera()));
    }
    // An exception during preprocessing submission, or after network work is
    // allowed, is not the retryable host-rejection case.
    for(auto phase:{FramePhase::Preprocessing,FramePhase::Networks}) {
        invalid=false;lost=false;schedule.BeginFrame();
        FillOn(camera,7,100000,schedule.Camera());
        if(phase==FramePhase::Networks) {
            schedule.RecordCameraReady();
            FillOn(lidar,9,100000,schedule.Main());
            schedule.JoinCamera();
        }
        DrainRejectedFrame(schedule,phase,invalid,lost);
        CHECK(invalid&&!lost);
        PERCEPTION_CUDA(cudaStreamQuery(schedule.Camera()));
        PERCEPTION_CUDA(cudaStreamQuery(schedule.Main()));
        ExpectUnrecorded(schedule);
    }
    // Exercise error classification without deliberately damaging the device.
    invalid=false;lost=false;
    RecordDrainStatus(cudaErrorUnknown,invalid,lost);CHECK(invalid&&!lost);
    invalid=false;
    RecordDrainStatus(cudaErrorIllegalAddress,invalid,lost);CHECK(invalid&&lost);
    RecordDrainStatus(cudaSuccess,invalid,lost);CHECK(invalid&&lost);
}
void TestFailureDrain() {
    BranchSchedule schedule;
    DeviceBytes camera,lidar;camera.Reserve(kCount*sizeof(int));lidar.Reserve(kCount*sizeof(int));
    std::vector<int> a(kCount),b(kCount);
    DrainOnExit drain{schedule};
    // Model a host exception before record, after record, and after the join.
    for(int phase=0;phase<3;++phase) {
        schedule.BeginFrame();
        try {
            FillOn(camera,17+phase,200000,schedule.Camera());
            FillOn(lidar,29+phase,100000,schedule.Main());
            if(phase>=1)schedule.RecordCameraReady();
            if(phase==2)schedule.JoinCamera();
            throw InjectedFailure{};
        } catch(const InjectedFailure&) {PERCEPTION_CUDA(schedule.Drain());}
        PERCEPTION_CUDA(cudaStreamQuery(schedule.Camera()));PERCEPTION_CUDA(cudaStreamQuery(schedule.Main()));
        PERCEPTION_CUDA(cudaMemcpy(a.data(),camera.data(),a.size()*sizeof(int),cudaMemcpyDeviceToHost));
        PERCEPTION_CUDA(cudaMemcpy(b.data(),lidar.data(),b.size()*sizeof(int),cudaMemcpyDeviceToHost));
        for(int i=0;i<kCount;++i){CHECK(a[i]==17+phase+i);CHECK(b[i]==29+phase+i);}
        ExpectUnrecorded(schedule);PERCEPTION_CUDA(schedule.Drain()); // Idempotent drain.
    }
    int devices=0;PERCEPTION_CUDA(cudaGetDeviceCount(&devices));
    if(devices>1) {
        PERCEPTION_CUDA(cudaSetDevice(1));PERCEPTION_CUDA(schedule.Drain());
        int current=-1;PERCEPTION_CUDA(cudaGetDevice(&current));CHECK(current==1);PERCEPTION_CUDA(cudaSetDevice(0));
    }
}
void TestDestructionAndInstances() {
    DeviceBytes a,b;a.Reserve(kCount*sizeof(int));b.Reserve(kCount*sizeof(int));
    std::vector<int> host(kCount);
    {
        auto first=std::make_unique<BranchSchedule>();
        auto second=std::make_unique<BranchSchedule>();
        CHECK(first->Main()!=second->Main() && first->Camera()!=second->Camera());
        // Neither event is recorded: destruction must drain unjoined branches.
        FillOn(a,31,200000,first->Camera());
        FillOn(b,47,100000,second->Main());
        first.reset();second.reset();
    }
    PERCEPTION_CUDA(cudaMemcpy(host.data(),a.data(),host.size()*sizeof(int),cudaMemcpyDeviceToHost));
    for(int i=0;i<kCount;++i)CHECK(host[i]==31+i);
    PERCEPTION_CUDA(cudaMemcpy(host.data(),b.data(),host.size()*sizeof(int),cudaMemcpyDeviceToHost));
    for(int i=0;i<kCount;++i)CHECK(host[i]==47+i);
}
} // namespace
int main() {
    int count=0;const auto status=cudaGetDeviceCount(&count);
    if(status==cudaErrorNoDevice || status==cudaErrorInsufficientDriver || (status==cudaSuccess && !count)) {
        std::cout<<"SKIP: CUDA device unavailable\n";return 77;
    }
    try {
        PERCEPTION_CUDA(status);perception::gpu::DeviceScope device(0);
        TestJoinAndReuse();TestPreNetworkRejectionAndRetry();TestFailureDrain();TestDestructionAndInstances();
        std::cout<<"Dual streams: fusion dependency, event reuse, profiling on/off, zero camera branch, pre-network rejection/retry, failure drain and ownership passed\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
