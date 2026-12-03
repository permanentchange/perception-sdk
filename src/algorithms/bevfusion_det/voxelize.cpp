#include "voxelize.hpp"
#include "voxelize_kernels.hpp"
#include "ops/cuda/scan.hpp"
#include "ops.hpp"
#include "gpu_profiling.hpp"
#include "common/cuda.hpp"
#include <algorithm>
#include <cstring>
#include <set>

namespace perception::bevfusion_det {
using gpu::DeviceBytes;
using gpu::PinnedBytes;
namespace {
std::array<std::size_t,5> Layout(const PointCloudView& cloud) {
    Require(cloud.buffer.memory_type!=MemoryType::CudaDevice && cloud.buffer.device_id==-1,"BEVFusionDet requires host points");
    Require(cloud.point_count>0 && cloud.point_count<=10000000,"Point count must be in [1,10000000]");
    Require(cloud.point_stride>=20 && cloud.point_stride<=4096,"Invalid point stride");
    Require(cloud.buffer.data && cloud.buffer.size_bytes>=cloud.point_count*cloud.point_stride,"Point buffer is too short");
    const std::array<std::string,5> names={"x","y","z","intensity","has_intensity"};
    std::array<std::size_t,5> offsets{};std::set<std::string> seen;
    for(const auto& f:cloud.fields)Require(seen.insert(f.name).second,"Duplicate point field");
    for(int c=0;c<5;++c) {
        const auto it=std::find_if(cloud.fields.begin(),cloud.fields.end(),[&](const auto& f){return f.name==names[c];});
        Require(it!=cloud.fields.end() && it->scalar_type==ScalarType::Float32 && it->offset_bytes<=cloud.point_stride-4,
                "Missing/invalid Float32 point field: "+names[c]);
        offsets[c]=it->offset_bytes;
    }
    return offsets;
}
}
struct CudaVoxelizer::Impl {
    DeviceBytes input,points,keys_in,keys_out,ids_in,ids_out,flags,prefix,starts;
    DeviceBytes means,features,coors,counts,occupancy,metadata,temp;
    PinnedBytes staging,host_metadata;
    std::size_t capacity{0};
    void Reserve(std::size_t n) {
        if(n>capacity) {
            const auto next=std::max(n,std::min<std::size_t>(10000000,capacity+capacity/2));
            input.Reserve(next*20);points.Reserve(next*20);
            for(auto* p:{&keys_in,&keys_out,&ids_in,&ids_out,&flags,&prefix,&starts})p->Reserve(next*4);
            const auto v=std::min<std::size_t>(next,pointops::kMaxVoxels);
            means.Reserve(v*20);features.Reserve(v*10);coors.Reserve(v*16);counts.Reserve(v*4);
            capacity=next;
        }
        occupancy.Reserve(pointops::kCapacityWords*sizeof(unsigned));
        metadata.Reserve(sizeof(pointops::Metadata));host_metadata.Reserve(sizeof(pointops::Metadata));
    }
};
CudaVoxelizer::CudaVoxelizer():impl_(std::make_unique<Impl>()) {}
CudaVoxelizer::~CudaVoxelizer()=default;
DeviceVoxels CudaVoxelizer::Forward(const PointCloudView& cloud,cudaStream_t stream,profiling::GpuProfiler* profile) {
    const auto offsets=Layout(cloud);auto& w=*impl_;const int n=static_cast<int>(cloud.point_count);
    try {
        w.Reserve(cloud.point_count);
        std::size_t scan_bytes=0,sort_bytes=0;
        PERCEPTION_CUDA(gpu::ops::InclusiveSumI32(nullptr,scan_bytes,w.flags.as<int>(),w.prefix.as<int>(),n,stream));
        PERCEPTION_CUDA(pointops::Sort(nullptr,sort_bytes,w.keys_in.as<std::uint32_t>(),w.keys_out.as<std::uint32_t>(),
                              w.ids_in.as<int>(),w.ids_out.as<int>(),n,stream));
        w.temp.Reserve(std::max(scan_bytes,sort_bytes));
        const bool packed=cloud.point_stride==20 && offsets==std::array<std::size_t,5>{0,4,8,12,16};
        const void* upload=cloud.buffer.data;
        if(!packed || cloud.buffer.memory_type!=MemoryType::HostPinned) {
            w.staging.Reserve(cloud.point_count*20);auto* dst=w.staging.as<unsigned char>();
            const auto* src=static_cast<const unsigned char*>(cloud.buffer.data);
            if(packed)std::memcpy(dst,src,cloud.point_count*20);
            else for(std::size_t i=0;i<cloud.point_count;++i)for(int c=0;c<5;++c)
                std::memcpy(dst+i*20+c*4,src+i*cloud.point_stride+offsets[c],4);
            upload=dst;
        }
        auto start=[&](const char* name){return profile?profile->Start(name,stream):-1;};
        auto stop=[&](int token){if(profile)profile->Stop(token,stream);PERCEPTION_CUDA(cudaPeekAtLastError());};
        int token=start("points_h2d");
        PERCEPTION_CUDA(cudaMemcpyAsync(w.input.data(),upload,cloud.point_count*20,cudaMemcpyHostToDevice,stream));stop(token);
        auto* meta=w.metadata.as<pointops::Metadata>();
        token=start("points_filter");
        PERCEPTION_CUDA(cudaMemsetAsync(meta,0,sizeof(*meta),stream));
        pointops::Classify(w.input.as<float>(),n,w.flags.as<int>(),w.keys_in.as<std::uint32_t>(),w.ids_in.as<int>(),meta,stream);
        stop(token);
        token=start("points_compact");
        PERCEPTION_CUDA(gpu::ops::InclusiveSumI32(w.temp.data(),scan_bytes,w.flags.as<int>(),w.prefix.as<int>(),n,stream));
        pointops::Compact(w.input.as<float>(),n,w.flags.as<int>(),w.prefix.as<int>(),w.points.as<float>(),meta,stream);stop(token);
        token=start("voxel_group");
        PERCEPTION_CUDA(pointops::Sort(w.temp.data(),sort_bytes,w.keys_in.as<std::uint32_t>(),w.keys_out.as<std::uint32_t>(),
                              w.ids_in.as<int>(),w.ids_out.as<int>(),n,stream));
        PERCEPTION_CUDA(cudaMemsetAsync(w.flags.data(),0,cloud.point_count*4,stream));
        pointops::MarkFirst(n,w.keys_out.as<std::uint32_t>(),w.ids_out.as<int>(),w.flags.as<int>(),w.starts.as<int>(),stream);
        PERCEPTION_CUDA(gpu::ops::InclusiveSumI32(w.temp.data(),scan_bytes,w.flags.as<int>(),w.prefix.as<int>(),n,stream));stop(token);
        token=start("voxel_vfe");
        pointops::MakeVoxels(w.input.as<float>(),n,w.keys_out.as<std::uint32_t>(),w.ids_out.as<int>(),w.flags.as<int>(),
                            w.prefix.as<int>(),w.starts.as<int>(),w.means.as<float>(),w.features.data(),w.coors.as<int>(),
                            w.counts.as<int>(),meta,stream);stop(token);
        token=start("sparse_capacity_check");
        PERCEPTION_CUDA(cudaMemsetAsync(w.occupancy.data(),0,pointops::kCapacityWords*sizeof(unsigned),stream));
        pointops::CheckCapacity(std::min(n,pointops::kMaxVoxels),w.coors.as<int>(),w.occupancy.as<unsigned>(),meta,stream);stop(token);
        token=start("voxel_metadata_d2h");
        PERCEPTION_CUDA(cudaMemcpyAsync(w.host_metadata.data(),meta,sizeof(*meta),cudaMemcpyDeviceToHost,stream));stop(token);
        PERCEPTION_CUDA(cudaStreamSynchronize(stream));
        const auto& result=*w.host_metadata.as<pointops::Metadata>();
        Require(!(result.errors&1u),"Nonfinite point");
        Require(!(result.errors&2u),"has_intensity must be 0 or 1");
        Require(!(result.errors&4u),"Sparse network active-point bound exceeded",ErrorCode::InferenceFailed);
        Require(result.voxels>0,"No accepted voxel; empty-cloud fusion is unsupported");
        return {w.points.as<float>(),w.means.as<float>(),w.features.data(),w.coors.as<std::int32_t>(),
                w.counts.as<std::int32_t>(),result.points,result.voxels};
    } catch(...) {(void)cudaStreamSynchronize(stream);throw;}
}
void CudaVoxelizer::DownloadPoints(const DeviceVoxels& v,std::vector<float>& out,cudaStream_t stream,
                                   profiling::GpuProfiler* profile) const {
    try {
        out.resize(std::size_t(v.point_count)*5);
        const int token=profile?profile->Start("range_points_d2h",stream):-1;
        PERCEPTION_CUDA(cudaMemcpyAsync(out.data(),v.points,out.size()*4,cudaMemcpyDeviceToHost,stream));
        if(profile)profile->Stop(token,stream);
        PERCEPTION_CUDA(cudaStreamSynchronize(stream));
    } catch(...) {(void)cudaStreamSynchronize(stream);throw;}
}
void CudaVoxelizer::Download(const DeviceVoxels& v,Voxels& out,cudaStream_t stream) const {
    try {
        out.points.resize(std::size_t(v.point_count)*5);out.means.resize(std::size_t(v.voxel_count)*5);
        out.coors.resize(std::size_t(v.voxel_count)*4);out.counts.resize(v.voxel_count);
        PERCEPTION_CUDA(cudaMemcpyAsync(out.points.data(),v.points,out.points.size()*4,cudaMemcpyDeviceToHost,stream));
        PERCEPTION_CUDA(cudaMemcpyAsync(out.means.data(),v.means,out.means.size()*4,cudaMemcpyDeviceToHost,stream));
        PERCEPTION_CUDA(cudaMemcpyAsync(out.coors.data(),v.coors,out.coors.size()*4,cudaMemcpyDeviceToHost,stream));
        PERCEPTION_CUDA(cudaMemcpyAsync(out.counts.data(),v.counts,out.counts.size()*4,cudaMemcpyDeviceToHost,stream));
        PERCEPTION_CUDA(cudaStreamSynchronize(stream));
    } catch(...) {(void)cudaStreamSynchronize(stream);throw;}
}
} // namespace perception::bevfusion_det
