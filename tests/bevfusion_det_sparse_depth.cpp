#include "bevfusion_det_fixture.hpp"
// GPU projection/candidate order and unchanged collision semantics; no models.
#include "algorithms/bevfusion_det/sparse_depth.hpp"
#include "algorithms/bevfusion_det/static_plan.hpp"
#include "algorithms/bevfusion_det/voxelize.hpp"
#include "common/cuda.hpp"
#include "gpu_profiling.hpp"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <map>

#define CHECK(x) do {if(!(x))throw std::runtime_error(#x);}while(false)
namespace {
using namespace perception;
using namespace perception::bevfusion_det;
constexpr std::size_t kOutput=5*224*384,kGuard=16;
struct Stream {
    cudaStream_t value{nullptr};
    Stream(){PERCEPTION_CUDA(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking));}
    ~Stream(){if(value){(void)cudaStreamSynchronize(value);(void)cudaStreamDestroy(value);}}
};
struct Drain {cudaStream_t s;~Drain(){(void)cudaStreamSynchronize(s);}};
void Reference(const StaticCameraPlan& plan,const std::vector<float>& points,
               std::vector<int>& pixels,std::vector<float>& depths) {
    pixels.clear();depths.clear();
    for(int n=0;n<5;++n)if(plan.cameras[n].valid) {
        const auto& c=plan.cameras[n];
        for(std::size_t i=0;i<points.size();i+=5) {
            Eigen::Vector3f p(points[i],points[i+1],points[i+2]);
            Eigen::Vector3f projected=Eigen::Vector3f::Zero();
            for(int a=0;a<3;++a){for(int b=0;b<3;++b)projected[a]+=c.lidar2img(a,b)*p[b];projected[a]+=c.lidar2img(a,3);}p=projected;
            float z=std::clamp(p.z(),1e-5f,1e5f);p.x()/=z;p.y()/=z;p.z()=z;
            p=c.aug.block<3,3>(0,0)*p+c.aug.block<3,1>(0,3);
            if(p.x()>=0 && p.x()<384 && p.y()>=0 && p.y()<224) {
                pixels.push_back(n*224*384+int(p.y())*384+int(p.x()));depths.push_back(z);
            }
        }
    }
}
void Compare(CudaSparseDepth& gpu,const StaticCameraPlan& plan,const float* points,
             const std::vector<float>& host,gpu::DeviceBytes& output,cudaStream_t stream,bool enabled) {
    std::vector<int> expected_pixels,actual_pixels;std::vector<float> expected_depths,actual_depths;
    Reference(plan,host,expected_pixels,expected_depths);
    std::vector<float> actual(kOutput+kGuard),poison(kOutput+kGuard,123.f);
    profiling::GpuProfiler profiler;Drain drain{stream};
    PERCEPTION_CUDA(cudaMemcpyAsync(output.data(),poison.data(),poison.size()*4,cudaMemcpyHostToDevice,stream));
    SetInferenceProfilingEnabled(enabled);
    {
        profiling::InferenceScope scope("BEVFusionDetSparseDepth");profiler.Begin();
        gpu.Forward(points,static_cast<int>(host.size()/5),output.as<float>(),kOutput,stream,&profiler);
        PERCEPTION_CUDA(cudaMemcpyAsync(actual.data(),output.data(),actual.size()*4,cudaMemcpyDeviceToHost,stream));
        PERCEPTION_CUDA(cudaStreamSynchronize(stream));profiler.Collect();scope.Success();
    }
    if(enabled){const auto p=GetLastInferenceProfile();CHECK(p.success&&p.complete&&!p.stages.empty());}
    SetInferenceProfilingEnabled(false);
    gpu.DownloadCandidates(actual_pixels,actual_depths,stream);
    CHECK(expected_pixels==actual_pixels);CHECK(expected_depths.size()==actual_depths.size());
    if(!expected_depths.empty())CHECK(std::memcmp(expected_depths.data(),actual_depths.data(),expected_depths.size()*4)==0);
    std::map<int,std::vector<float>> candidates;
    for(std::size_t i=0;i<expected_pixels.size();++i)candidates[expected_pixels[i]].push_back(expected_depths[i]);
    for(std::size_t i=0;i<kOutput;++i) {
        const auto it=candidates.find(static_cast<int>(i));
        if(it==candidates.end())CHECK(actual[i]==0.f);
        else CHECK(std::find(it->second.begin(),it->second.end(),actual[i])!=it->second.end());
    }
    for(std::size_t i=kOutput;i<actual.size();++i)CHECK(actual[i]==123.f);
}
void Test(unsigned disabled,bool perspective) {
    Stream stream;auto plan=FixtureCameraPlan();
    for(int c=0;c<5;++c) {
        auto& camera=plan.cameras[c];camera.valid=!(disabled&(1u<<c));
        camera.lidar2img=Mat4::Zero();
        camera.lidar2img(0,0)=perspective?150.f:12.f;camera.lidar2img(0,3)=perspective?220.f:192.f;
        camera.lidar2img(1,1)=perspective?130.f:10.f;camera.lidar2img(1,3)=perspective?180.f:112.f;
        camera.lidar2img(2,2)=perspective?1.f:0.f;camera.lidar2img(2,3)=perspective?2.f:1.f;
        camera.aug=perspective?MakePreprocessPlan(640,360).augmentation:Mat4::Identity();
    }
    std::vector<float> host;
    gpu::DeviceBytes input,output;std::unique_ptr<CudaSparseDepth> gpu;
    CudaVoxelizer voxelizer(TestSpec());Drain drain{stream.value};
    gpu=std::make_unique<CudaSparseDepth>(plan,stream.value);output.Reserve((kOutput+kGuard)*4);
    for(int frame=0;frame<4;++frame) {
        host.clear();
        if(frame!=2)for(int i=0;i<(frame==3?1:3000);++i) {
            const float x=-7.5f+float(i%150)*.1f,y=-7.5f+float((i/150)%150)*.1f;
            const float z=frame==1?float(i%4)-1.f:.25f;
            host.insert(host.end(),{x,y,z,1.f,1.f});
        }
        input.Reserve(std::max<std::size_t>(1,host.size()*4));
        if(!host.empty())PERCEPTION_CUDA(cudaMemcpyAsync(input.data(),host.data(),host.size()*4,cudaMemcpyHostToDevice,stream.value));
        Compare(*gpu,plan,input.as<float>(),host,output,stream.value,frame%2!=0);
    }
    // Viewport/clamp boundaries and collisions of different depths. Some points
    // deliberately lie outside the ROI to test this private projection in isolation.
    host={-16.f,-11.2f,0.f,1.f,1.f, 16.f,11.2f,0.f,1.f,1.f,
          0.f,0.f,-2.f,1.f,1.f, 0.f,0.f,200000.f,1.f,1.f,
          0.f,0.f,0.f,1.f,1.f, 0.f,0.f,1.f,1.f,1.f};
    input.Reserve(host.size()*4);PERCEPTION_CUDA(cudaMemcpyAsync(input.data(),host.data(),host.size()*4,cudaMemcpyHostToDevice,stream.value));
    Compare(*gpu,plan,input.as<float>(),host,output,stream.value,true);
    // Integrate with GPU voxelization: depth sees every ROI point, including
    // the eleventh and later samples in a voxel, not just ten VFE samples.
    host.clear();for(int i=0;i<30;++i)host.insert(host.end(),{.001f*i,.001f*i,.002f*i,float(i),1.f});
    PointCloudView view;view.buffer={host.data(),host.size()*4,MemoryType::Host,-1};view.point_count=host.size()/5;view.point_stride=20;
    const char* names[]={"x","y","z","intensity","has_intensity"};
    for(int c=0;c<5;++c)view.fields.push_back({names[c],ScalarType::Float32,std::size_t(c)*4});
    const auto vox=voxelizer.Forward(view,stream.value);CHECK(vox.point_count==int(host.size()/5));
    Compare(*gpu,plan,vox.points,host,output,stream.value,true);
    auto reject=[&](const float* p,int n,float* out,std::size_t size){bool failed=false;
        try{gpu->Forward(p,n,out,size,stream.value);}catch(const Failure&){failed=true;}CHECK(failed);};
    reject(nullptr,1,output.as<float>(),kOutput);reject(vox.points,-1,output.as<float>(),kOutput);
    reject(vox.points,vox.point_count,nullptr,kOutput);reject(vox.points,vox.point_count,output.as<float>(),kOutput-1);
    Compare(*gpu,plan,vox.points,host,output,stream.value,false);
}
}
int main() {
    int count=0;const auto status=cudaGetDeviceCount(&count);
    if(status==cudaErrorNoDevice || status==cudaErrorInsufficientDriver || (status==cudaSuccess&&!count)) {
        std::cout<<"SKIP: CUDA device unavailable\n";return 77;
    }
    try {PERCEPTION_CUDA(status);perception::gpu::DeviceScope device(0);
        Test(0,false);Test(4,true);Test(31,false);
        std::cout<<"GPU sparse depth candidates, order, viewport, collision membership, slots and reuse passed\n";return 0;
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
