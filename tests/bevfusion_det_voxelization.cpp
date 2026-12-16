#include "bevfusion_det_fixture.hpp"
// Target-device tests: deterministic GPU voxels vs the retained CPU rules.
#include "algorithms/bevfusion_det/voxelize.hpp"
#include "algorithms/bevfusion_det/ops.hpp"
#include "common/cuda.hpp"
#include "gpu_profiling.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>

#define CHECK(x) do {if(!(x))throw std::runtime_error(#x);}while(false)
namespace {
using namespace perception;
using namespace perception::bevfusion_det;
struct Stream {
    cudaStream_t value{nullptr};
    Stream(){PERCEPTION_CUDA(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking));}
    ~Stream(){if(value){(void)cudaStreamSynchronize(value);(void)cudaStreamDestroy(value);}}
};
PointCloudView View(const std::vector<float>& points) {
    PointCloudView p;p.buffer={points.data(),points.size()*4,MemoryType::Host,-1};
    p.point_count=points.size()/5;p.point_stride=20;
    const char* names[]={"x","y","z","intensity","has_intensity"};
    for(int c=0;c<5;++c)p.fields.push_back({names[c],ScalarType::Float32,std::size_t(c)*4});
    return p;
}
void Compare(CudaVoxelizer& gpu,const PointCloudView& p,cudaStream_t stream,bool profiling_on=false) {
    const auto expected=Voxelize(p);CheckSparseCapacity(expected);
    Voxels actual;std::vector<Eigen::half> expected_half(expected.means.size()),actual_half(expected.means.size());
    for(std::size_t i=0;i<expected_half.size();++i)expected_half[i]=Eigen::half(expected.means[i]);
    profiling::GpuProfiler timer;
    SetInferenceProfilingEnabled(profiling_on);
    {
        profiling::InferenceScope scope("BEVFusionDetVoxels");timer.Begin();
        const auto v=gpu.Forward(p,stream,&timer);timer.Collect();
        CHECK(v.voxel_count==int(expected.counts.size()) && v.point_count==int(expected.points.size()/5));
        gpu.Download(v,actual,stream);
        PERCEPTION_CUDA(cudaMemcpyAsync(actual_half.data(),v.features,actual_half.size()*2,cudaMemcpyDeviceToHost,stream));
        PERCEPTION_CUDA(cudaStreamSynchronize(stream));scope.Success();
    }
    CHECK(actual.points==expected.points);CHECK(actual.coors==expected.coors);CHECK(actual.counts==expected.counts);
    CHECK(actual.means.size()==expected.means.size());
    CHECK(std::memcmp(actual.means.data(),expected.means.data(),expected.means.size()*4)==0);
    CHECK(std::memcmp(actual_half.data(),expected_half.data(),expected_half.size()*2)==0);
    if(profiling_on) {const auto report=GetLastInferenceProfile();CHECK(report.success&&report.complete&&!report.stages.empty());}
    SetInferenceProfilingEnabled(false);
}
template<class F> void Reject(F f) {
    bool failed=false;try{f();}catch(const Failure&){failed=true;}CHECK(failed);
}
std::vector<float> CapacityCloud(int n) {
    std::vector<float> p;p.reserve(std::size_t(n)*5);
    for(int i=0;i<n;++i) {
        const int x=1+4*(i%120),y=1+4*((i/120)%80),z=1+4*(i/(120*80));
        p.insert(p.end(),{-8.f+(x+.25f)*.05f,-8.f+(y+.25f)*.05f,-1.f+(z+.25f)*.1f,1.f,1.f});
    }
    return p;
}
void Test() {
    Stream stream;const auto contract=FixtureSparse();CudaVoxelizer gpu(TestSpec(),&contract,stream.value);
    CHECK(!gpu.NeedsCpuSparseCapacity());
    std::vector<float> p;
    for(int i=0;i<40;++i)p.insert(p.end(),{0.f,0.f,0.f,float(i),1.f});
    p.insert(p.end(),{1.f,1.f,1.f,2.f,0.f, -8.f,0.f,0.f,1.f,1.f, 16.f,0.f,0.f,1.f,1.f});
    Compare(gpu,View(p),stream.value,true);
    // Alternating signs and many points in the same voxel expose reduction-order errors.
    p.clear();
    for(int i=0;i<2000;++i)p.insert(p.end(),{float(i%7)*.2f,0.f,.1f,
        i%3==0?10000.f:i%3==1?-9999.f:.001f,1.f});
    Compare(gpu,View(p),stream.value);
    // A range-accepted point may round to an out-of-grid voxel near the maximum.
    p.insert(p.end(),{std::nextafter(16.f,-100.f),0.f,0.f,1.f,1.f,
                     std::nextafter(-8.f,100.f),0.f,0.f,2.f,1.f});
    Compare(gpu,View(p),stream.value);
    // Non-contiguous, unaligned fields and rows; packing is byte-preserving.
    auto view=View(p);std::vector<unsigned char> padded(view.point_count*37+3,0xa5);
    const std::array<std::size_t,5> offsets={17,1,25,9,29};
    for(std::size_t i=0;i<view.point_count;++i)for(int c=0;c<5;++c)
        std::memcpy(padded.data()+3+i*37+offsets[c],p.data()+i*5+c,4);
    view.point_stride=37;view.buffer={padded.data()+3,view.point_count*37,MemoryType::Host,-1};
    for(int c=0;c<5;++c)view.fields[c].offset_bytes=offsets[c];
    Compare(gpu,view,stream.value);
    gpu::PinnedBytes pinned;pinned.Reserve(p.size()*4);std::memcpy(pinned.data(),p.data(),p.size()*4);
    view=View(p);view.buffer={pinned.data(),p.size()*4,MemoryType::HostPinned,-1};Compare(gpu,view,stream.value,true);
    // Counts grow and shrink without retaining previous frame state.
    std::mt19937 random(17);std::uniform_real_distribution<float> xy(-7.f,7.f),z(-.9f,2.9f);
    p.clear();for(int i=0;i<32000;++i)p.insert(p.end(),{xy(random),xy(random),z(random),float(i%256),1.f});
    Compare(gpu,View(p),stream.value);p.resize(100*5);Compare(gpu,View(p),stream.value);
    // Exactly 200000 first-layer outputs passes, one further disjoint voxel fails.
    auto limit=CapacityCloud(25000);Compare(gpu,View(limit),stream.value);
    limit=CapacityCloud(25001);
    Reject([&]{const auto v=Voxelize(View(limit));CheckSparseCapacity(v);});
    bool capacity_failed=false;
    try{(void)gpu.Forward(View(limit),stream.value);}
    catch(const Failure& e){CHECK(e.code==ErrorCode::InferenceFailed);
        CHECK(std::string(e.what())=="Sparse output_bound exceeded: first_stride");capacity_failed=true;}
    CHECK(capacity_failed);
    Compare(gpu,View(CapacityCloud(25000)),stream.value); // Same bitmap after rejection.
    // More than 25000 voxels with overlapping neighborhoods takes the exact path.
    p.clear();
    for(int i=0;i<160001;++i) {
        const int x=i%480,y=(i/480)%320,zv=i/(480*320);
        p.insert(p.end(),{-8.f+(x+.25f)*.05f,-8.f+(y+.25f)*.05f,-1.f+(zv+.25f)*.1f,float(i%19),1.f});
    }
    const std::array<float,5> first={p[0],p[1],p[2],7.f,1.f};
    p.insert(p.end(),first.begin(),first.end()); // Still accepted after the new-voxel cap.
    Compare(gpu,View(p),stream.value,true);
    const std::vector<float> good={0.f,0.f,0.f,1.f,1.f};
    p=good;p.insert(p.end(),{100.f,0.f,0.f,std::numeric_limits<float>::quiet_NaN(),1.f});
    Reject([&]{(void)gpu.Forward(View(p),stream.value);}); // Invalid attrs outside ROI still fail.
    p=good;p[4]=2.f;Reject([&]{(void)gpu.Forward(View(p),stream.value);});
    p={100.f,0.f,0.f,1.f,1.f};Reject([&]{(void)gpu.Forward(View(p),stream.value);});
    view=View(good);view.point_count=0;Reject([&]{(void)gpu.Forward(view,stream.value);});
    view=View(good);view.fields.push_back(view.fields[0]);Reject([&]{(void)gpu.Forward(view,stream.value);});
    view=View(good);view.buffer.size_bytes=1;Reject([&]{(void)gpu.Forward(view,stream.value);});
    view=View(good);view.buffer.memory_type=static_cast<MemoryType>(99);Reject([&]{(void)gpu.Forward(view,stream.value);});
    view=View(good);view.fields[1].offset_bytes=0;Reject([&]{(void)gpu.Forward(view,stream.value);});
    view=View(good);view.fields[0].scalar_type=static_cast<ScalarType>(99);Reject([&]{(void)gpu.Forward(view,stream.value);});
    Compare(gpu,View(good),stream.value,true); // Recovery after errors and bitmap reuse.
    CudaVoxelizer other(TestSpec());Compare(other,View(good),stream.value);
}
SparseStage Regular(const std::string& name,int input,int output,std::array<int,3> shape) {
    SparseStage s;s.name=name;s.input=input;s.output=output;s.input_shape=shape;
    s.kernel={3,2,3};s.stride={2,3,2};s.padding={2,1,2};s.dilation={2,1,2};
    for(int a=0;a<3;++a)s.output_shape[a]=(shape[a]+2*s.padding[a]-s.dilation[a]*(s.kernel[a]-1)-1)/s.stride[a]+1;
    s.bound=10000;return s;
}
void TestGenericCapacity() {
    Stream stream;auto spec=SmallSpec();spec.max_voxels={96,96};
    SparseContract graph;graph.input_shape=spec.sparse_shape;
    auto sub=Regular("root_count",0,0,graph.input_shape);sub.subm=true;
    sub.kernel={3,3,3};sub.stride={1,1,1};sub.padding={1,1,1};sub.dilation={1,1,1};
    sub.output_shape=sub.input_shape;
    graph.stages={sub,Regular("first_branch",0,1,graph.input_shape),Regular("second_branch",0,2,graph.input_shape)};
    // Different branch geometry; both originate from VFE.
    auto& second=graph.stages[2];second.kernel={2,1,2};second.dilation={1,1,1};
    second.stride={1,2,1};second.padding={0,0,0};
    for(int a=0;a<3;++a)second.output_shape[a]=(second.input_shape[a]-second.kernel[a])/second.stride[a]+1;
    std::vector<float> dense;
    for(int i=0;i<96;++i) {
        const int x=(i*7)%20,y=(i*5+i/20)%12,z=(i/20)%4;
        dense.insert(dense.end(),{1.f+(x+.25f)*.25f,-3.f+(y+.25f)*.25f,-1.f+(z+.25f)*.5f,1.f,1.f});
    }
    const std::vector<float> few(dense.begin(),dense.begin()+5);
    const auto expected=Voxelize(View(dense),spec);
    SparseCapacityWorkspace reference;CheckSparseCapacity(expected.coors,graph,reference);
    for(auto& stage:graph.stages) {
        const auto n=reference.coordinates.at(stage.output).size();
        CHECK(n>1);stage.bound=static_cast<int>(n);
    }
    // The same instance sees a short frame, a dense frame, rejection and retry;
    // the CPU reference supplies the expected first node and status.
    for(int variant=0;variant<4;++variant) {
        auto current=graph;
        if(variant) --current.stages[variant-1].bound;
        CudaVoxelizer gpu(spec,&current,stream.value);CHECK(!gpu.NeedsCpuSparseCapacity());
        for(const auto* points:std::array<const std::vector<float>*,3>{&few,&dense,&few}) {
            const auto cpu=Voxelize(View(*points),spec);
            std::string failure;
            try{CheckSparseCapacity(cpu.coors,current,reference);}
            catch(const Failure& e){CHECK(e.code==ErrorCode::InferenceFailed);failure=e.what();}
            try {
                const auto device=gpu.Forward(View(*points),stream.value);
                CHECK(failure.empty());
                Voxels actual;gpu.Download(device,actual,stream.value);
                CHECK(cpu.coors==actual.coors&&cpu.counts==actual.counts);
            }catch(const Failure& e){CHECK(!failure.empty()&&e.code==ErrorCode::InferenceFailed);CHECK(failure==e.what());}
        }
    }
    auto complex=graph;
    auto later=Regular("later",1,3,graph.stages[1].output_shape);later.bound=1;
    complex.stages.push_back(later);
    CudaVoxelizer fallback(spec,&complex,stream.value);CHECK(fallback.NeedsCpuSparseCapacity());
    const auto device=fallback.Forward(View(dense),stream.value);
    CHECK(device.voxel_count==static_cast<int>(expected.counts.size()));
}

}
int main() {
    int count=0;const auto status=cudaGetDeviceCount(&count);
    if(status==cudaErrorNoDevice || status==cudaErrorInsufficientDriver || (status==cudaSuccess&&!count)) {
        std::cout<<"SKIP: CUDA device unavailable\n";return 77;
    }
    try {PERCEPTION_CUDA(status);perception::gpu::DeviceScope device(0);Test();TestGenericCapacity();
        std::cout<<"GPU voxel order, first-ten VFE, full ROI points, capacity, layouts and reuse passed\n";return 0;
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
