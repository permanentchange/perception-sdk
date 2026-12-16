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
struct CudaVoxelizer::Impl {
    DeviceBytes input,points,keys_in,keys_out,ids_in,ids_out,flags,prefix,starts;
    DeviceBytes means,features,coors,counts,metadata,temp,capacity_bitmap;
    SparseCapacityPlan capacity_plan;
    std::vector<DeviceBytes> capacity_axes;
    PinnedBytes staging,host_metadata;
    pointops::Parameters parameters{};
    std::size_t capacity{0};
    void Reserve(std::size_t n) {
        if(n>capacity) {
            const auto next=std::max(n,std::min<std::size_t>(10000000,capacity+capacity/2));
            input.Reserve(next*20);points.Reserve(next*20);
            for(auto* p:{&keys_in,&keys_out,&ids_in,&ids_out,&flags,&prefix,&starts})p->Reserve(next*4);
            const auto v=std::min<std::size_t>(next,parameters.max_voxels);
            means.Reserve(v*20);features.Reserve(v*10);coors.Reserve(v*16);counts.Reserve(v*4);
            capacity=next;
        }
        metadata.Reserve(sizeof(pointops::Metadata));host_metadata.Reserve(sizeof(pointops::Metadata));
    }
};
CudaVoxelizer::CudaVoxelizer(const ModelSpec& s,const SparseContract* contract,cudaStream_t stream):impl_(std::make_unique<Impl>()) {
    auto& p=impl_->parameters;std::copy(s.point_range.begin(),s.point_range.end(),p.range);std::copy(s.voxel.begin(),s.voxel.end(),p.voxel);std::copy(s.grid.begin(),s.grid.end(),p.grid);p.max_voxels=s.max_voxels[1];p.max_points=s.max_points;
    if(contract) {
        auto& w=*impl_;
        w.capacity_plan=BuildSparseCapacityPlan(*contract,p.max_voxels);
        w.capacity_bitmap.Reserve(w.capacity_plan.bitmap_words*sizeof(unsigned));
        w.capacity_axes.resize(w.capacity_plan.checks.size());
        try {
            for(std::size_t i=0;i<w.capacity_plan.checks.size();++i) {
                const auto& spans=w.capacity_plan.checks[i].spans;
                if(spans.empty())continue;
                const auto bytes=spans.size()*sizeof(SparseAxisSpan);
                w.capacity_axes[i].Reserve(bytes);
                PERCEPTION_CUDA(cudaMemcpyAsync(w.capacity_axes[i].data(),spans.data(),bytes,cudaMemcpyHostToDevice,stream));
            }
            if(w.capacity_plan.bitmap_words)PERCEPTION_CUDA(cudaStreamSynchronize(stream));
        }catch(...) {(void)cudaStreamSynchronize(stream);throw;}
    }
}
bool CudaVoxelizer::NeedsCpuSparseCapacity() const noexcept {return impl_->capacity_plan.cpu_fallback;}
CudaVoxelizer::~CudaVoxelizer()=default;
DeviceVoxels CudaVoxelizer::Forward(const PointCloudView& cloud,cudaStream_t stream,profiling::GpuProfiler* profile) {
    const auto offsets=ValidatePointInput(cloud);auto& w=*impl_;const int n=static_cast<int>(cloud.point_count);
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
        pointops::Classify(w.input.as<float>(),n,w.parameters,w.flags.as<int>(),w.keys_in.as<std::uint32_t>(),w.ids_in.as<int>(),meta,stream);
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
        pointops::MakeVoxels(w.input.as<float>(),n,w.parameters,w.keys_out.as<std::uint32_t>(),w.ids_out.as<int>(),w.flags.as<int>(),
                            w.prefix.as<int>(),w.starts.as<int>(),w.means.as<float>(),w.features.data(),w.coors.as<int>(),
                            w.counts.as<int>(),meta,stream);stop(token);
        if(!w.capacity_plan.checks.empty()) {
            token=start("sparse_capacity_check");
            for(std::size_t i=0;i<w.capacity_plan.checks.size();++i) {
                const auto& check=w.capacity_plan.checks[i];
                pointops::CapacityParameters params{};
                std::copy(check.output_shape.begin(),check.output_shape.end(),params.shape);
                std::copy(check.steps.begin(),check.steps.end(),params.steps);
                std::copy(check.offsets.begin(),check.offsets.end(),params.offsets);
                params.bound=check.bound;params.safe_inputs=check.safe_inputs;params.check_id=static_cast<int>(i)+1;
                if(check.bitmap_words) {
                    PERCEPTION_CUDA(cudaMemsetAsync(w.capacity_bitmap.data(),0,check.bitmap_words*sizeof(unsigned),stream));
                    PERCEPTION_CUDA(cudaMemsetAsync(&meta->capacity_count,0,sizeof(meta->capacity_count),stream));
                }
                pointops::CheckCapacity(w.coors.as<int>(),std::min(n,w.parameters.max_voxels),params,
                    w.capacity_axes[i].as<SparseAxisSpan>(),w.capacity_bitmap.as<unsigned>(),meta,stream);
                PERCEPTION_CUDA(cudaPeekAtLastError());
            }
            stop(token);
        }
        token=start("voxel_metadata_d2h");
        PERCEPTION_CUDA(cudaMemcpyAsync(w.host_metadata.data(),meta,sizeof(*meta),cudaMemcpyDeviceToHost,stream));stop(token);
        PERCEPTION_CUDA(cudaStreamSynchronize(stream));
        const auto& result=*w.host_metadata.as<pointops::Metadata>();
        Require(!(result.errors&1u),"Nonfinite point");
        Require(!(result.errors&2u),"has_intensity must be 0 or 1");
        Require(result.voxels>0,"No accepted voxel; empty-cloud fusion is unsupported");
        if(result.capacity_failure)
            throw Failure(ErrorCode::InferenceFailed,"Sparse output_bound exceeded: "+
                w.capacity_plan.checks.at(static_cast<std::size_t>(result.capacity_failure-1)).name);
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
