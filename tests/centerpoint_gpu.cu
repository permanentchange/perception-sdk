// Synthetic GPU tests; no model or libspconv required. Not a model accuracy test.
#include "algorithms/centerpoint_voxel/gpu.hpp"
#include <cuda_fp16.h>
#include "gpu_profiling.hpp"
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#define CHECK(x) do {if(!(x)){std::cerr<<__LINE__<<": "<<#x<<'\n';return 1;}}while(false)
using namespace perception;
using namespace perception::centerpoint;
struct Stream {cudaStream_t s{};Stream(){CP_CUDA(cudaStreamCreate(&s));}~Stream(){if(s){(void)cudaStreamSynchronize(s);(void)cudaStreamDestroy(s);}}};
int main() {
    int devices=0;const auto status=cudaGetDeviceCount(&devices);
    if(status!=cudaSuccess || devices==0){std::cout<<"SKIP: no usable CUDA device\n";return 77;}
    try {
        DeviceScope device(0);Stream stream;
        Model m;m.features={{"x",{}},{"y",{}},{"z",{}},{"intensity",{}}};
        m.range={0,0,0,4,3,2};m.post_range=m.range;m.voxel={1,1,1};m.sparse_shape={2,3,4};
        m.max_points=20;m.max_voxels=10;m.max_points_per_voxel=2;
        const std::vector<float> points{0.1f,0.2f,0.3f,2,0.3f,0.4f,0.5f,4,2.2f,1.1f,0.1f,6,4,0,0,7};
        DeviceBytes d;d.Reserve(points.size()*sizeof(float));
        CP_CUDA(cudaMemcpyAsync(d.data(),points.data(),points.size()*sizeof(float),cudaMemcpyHostToDevice,stream.s));
        Voxelizer voxelizer(m);SparseInput sparse;
        CHECK(voxelizer.Run(d.as<float>(),4,stream.s,sparse).ok() && sparse.count==2);
        std::vector<half> features(8);std::vector<int> indices(8);
        CP_CUDA(cudaMemcpyAsync(features.data(),sparse.features,features.size()*sizeof(half),cudaMemcpyDeviceToHost,stream.s));
        CP_CUDA(cudaMemcpyAsync(indices.data(),sparse.indices,indices.size()*sizeof(int),cudaMemcpyDeviceToHost,stream.s));
        CP_CUDA(cudaStreamSynchronize(stream.s));
        std::map<int,std::array<float,4>> by_key;
        for(int i=0;i<2;++i){CHECK(indices[4*i]==0);auto& values=by_key[(indices[4*i+1]*3+indices[4*i+2])*4+indices[4*i+3]];for(int f=0;f<4;++f)values[f]=__half2float(features[4*i+f]);}
        CHECK(by_key.count(0) && by_key.count(6));
        CHECK(std::abs(by_key[0][0]-0.2f)<0.001f && by_key[0][3]==3 && by_key[6][3]==6);
        m.max_voxels=1;Voxelizer limited(m);SparseInput unchanged{nullptr,nullptr,99};
        CHECK(limited.Run(d.as<float>(),4,stream.s,unchanged).code==ErrorCode::InvalidArgument && unchanged.count==99);
        CHECK(limited.Run(d.as<float>(),0,stream.s,sparse).ok() && sparse.count==0);
        // GPU reorders fields without a device->host->device round trip.
        const std::array<float,4> row{3,1,2,4};const std::array<FieldBinding,4> map{{{4,ScalarType::Float32,0,false},{8,ScalarType::Float32,0,false},{0,ScalarType::Float32,0,false},{12,ScalarType::Float32,0,false}}};
        DeviceBytes mapping,packed;mapping.Reserve(sizeof(map));packed.Reserve(sizeof(row));
        CP_CUDA(cudaMemcpyAsync(d.data(),row.data(),sizeof(row),cudaMemcpyHostToDevice,stream.s));
        CP_CUDA(cudaMemcpyAsync(mapping.data(),map.data(),sizeof(map),cudaMemcpyHostToDevice,stream.s));
        PackDevice(d.data(),sizeof(row),1,mapping.as<FieldBinding>(),4,packed.as<float>(),{0,0,0,0},stream.s);
        std::array<float,4> reordered{};CP_CUDA(cudaMemcpyAsync(reordered.data(),packed.data(),sizeof(row),cudaMemcpyDeviceToHost,stream.s));
        CP_CUDA(cudaStreamSynchronize(stream.s));CHECK((reordered==std::array<float,4>({1,2,3,4})));
        // Shared decode math and CPU/GPU Top-K semantics, including velocity.
        m.stride=1;m.topk=1;m.decode_threshold=0.01f;m.has_velocity=true;m.physical_velocity=true;
        m.tasks={{{0},{"reg","height","dim","rot","vel","hm"}}};
        Head h;h.width=2;h.height=1;h.values={std::vector<float>{100,0,0,0},std::vector<float>{0,0},std::vector<float>(6,0),std::vector<float>{0,0,1,1},std::vector<float>{1,2,11,12},std::vector<float>{5,4}};
        std::array<DeviceBytes,6> outputs;
        for(int k=0;k<6;++k){outputs[k].Reserve(h.values[k].size()*sizeof(float));CP_CUDA(cudaMemcpyAsync(outputs[k].data(),h.values[k].data(),h.values[k].size()*sizeof(float),cudaMemcpyHostToDevice,stream.s));}
        DeviceBytes labels,workspace;labels.Reserve(sizeof(int));workspace.Reserve(2*sizeof(Candidate));int label=0;
        CP_CUDA(cudaMemcpyAsync(labels.data(),&label,sizeof(label),cudaMemcpyHostToDevice,stream.s));
        HeadPointers pointers{outputs[0].as<float>(),outputs[1].as<float>(),outputs[2].as<float>(),outputs[3].as<float>(),outputs[4].as<float>(),outputs[5].as<float>()};
        for(const auto policy:{TopKPolicy::HeatmapThenFilter,TopKPolicy::FilterThenTopK}){
            m.topk_policy=policy;std::vector<Candidate> reference;CHECK(DecodeReference(m,{h},reference).ok());
            DecodeDevice(MakeDecodeParameters(m,2,1),pointers,labels.as<int>(),1,policy,0,workspace.as<Candidate>(),stream.s);
            Candidate first;CP_CUDA(cudaMemcpyAsync(&first,workspace.data(),sizeof(first),cudaMemcpyDeviceToHost,stream.s));CP_CUDA(cudaStreamSynchronize(stream.s));
            if(reference.empty())CHECK(!first.valid);else CHECK(first.valid && first.ordinal==reference[0].ordinal && first.vx==2 && first.vy==12);
        }
        // Reuse events over calls, collect only after an existing stream sync.
        // Empty voxel output must also have complete event measurements.
        profiling::GpuProfiler profile;
        SetInferenceProfilingEnabled(true);
        for(int i=0;i<3;++i) {
            {
                profiling::InferenceScope scope("gpu_test");profile.Begin();
                const int event=profile.Start("copy",stream.s);
                CP_CUDA(cudaMemsetAsync(d.data(),0,d.capacity(),stream.s));
                profile.Stop(event,stream.s);
                CP_CUDA(cudaStreamSynchronize(stream.s));profile.Collect();scope.Success();
            }
            const auto p=GetLastInferenceProfile();
            CHECK(p.complete&&p.success&&p.stages.size()==1&&p.stages[0].timer=="gpu"&&p.stages[0].elapsed_ms>=0);
        }
        {
            profiling::InferenceScope scope("empty_voxels");profile.Begin();
            // x=1000 is outside the model range.
            const std::array<float,4> outside{1000,0,0,1};
            CP_CUDA(cudaMemcpyAsync(d.data(),outside.data(),sizeof(outside),cudaMemcpyHostToDevice,stream.s));
            CHECK(voxelizer.Run(d.as<float>(),1,stream.s,sparse,&profile).ok()&&sparse.count==0);
            profile.Collect();scope.Success();
        }
        CHECK(GetLastInferenceProfile().complete&&GetLastInferenceProfile().stages.size()==1);
        SetInferenceProfilingEnabled(false);
        std::cout<<"GPU voxel, capacity, packing, decode parity and profiling passed\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
