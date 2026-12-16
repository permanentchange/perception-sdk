#include "image_preprocess.hpp"
#include "image_preprocess_kernels.hpp"
#include "static_plan.hpp"
#include "gpu_profiling.hpp"
#include "common/cuda.hpp"
#include <cstring>
#include <deque>
#include <algorithm>
namespace perception::bevfusion_det {
namespace {
struct Slot {
    bool enabled{};unsigned width{},height{};
    ImageParameters params{};
    gpu::PinnedBytes host;
    gpu::DeviceBytes source,offsets,taps;
};
}
struct CudaImagePreprocessor::Impl {std::deque<Slot> slots;std::size_t slot_floats{};};
CudaImagePreprocessor::CudaImagePreprocessor(const StaticCameraPlan& plan,cudaStream_t stream):impl_(std::make_unique<Impl>()){
    impl_->slots.resize(plan.spec.views);impl_->slot_floats=3*plan.spec.ImagePixels();
    try{
        for(std::size_t n=0;n<impl_->slots.size();++n){
            auto& slot=impl_->slots[n];slot.enabled=plan.cameras[n].valid;if(!slot.enabled)continue;
            const auto& p=plan.preprocess[n];const auto& map=plan.sampling[n];
            slot.width=map.source_width;slot.height=map.source_height;
            Require(slot.width&&slot.height&&map.offsets.size()==std::size_t(p.output_width)*p.output_height+1&&!map.taps.empty(),"Invalid fused sampling plan",ErrorCode::InternalError);
            slot.params.height=p.output_height;slot.params.width=p.output_width;
            std::copy(p.mean.begin(),p.mean.end(),slot.params.mean);std::copy(p.stddev.begin(),p.stddev.end(),slot.params.stddev);std::copy(map.border.begin(),map.border.end(),slot.params.border);
            auto bytes=std::size_t(slot.width)*slot.height*3;
            slot.host.Reserve(bytes);slot.source.Reserve(bytes);
            slot.offsets.Reserve(map.offsets.size()*sizeof(int));slot.taps.Reserve(map.taps.size()*sizeof(SamplingTap));
            PERCEPTION_CUDA(cudaMemcpyAsync(slot.offsets.data(),map.offsets.data(),map.offsets.size()*sizeof(int),cudaMemcpyHostToDevice,stream));
            PERCEPTION_CUDA(cudaMemcpyAsync(slot.taps.data(),map.taps.data(),map.taps.size()*sizeof(SamplingTap),cudaMemcpyHostToDevice,stream));
        }
    }catch(...){(void)cudaStreamSynchronize(stream);throw;}
}
CudaImagePreprocessor::~CudaImagePreprocessor()=default;
void CudaImagePreprocessor::Validate(const std::vector<const ImageView*>& images)const{
    Require(images.size()==impl_->slots.size(),"Image slot count mismatch");
    for(std::size_t n=0;n<images.size();++n){const auto& s=impl_->slots[n];if(!s.enabled)continue;Require(images[n],"Missing enabled camera image");ValidateImageInput(*images[n],s.width,s.height);}
}
void CudaImagePreprocessor::Forward(const std::vector<const ImageView*>& images,float* output,std::size_t size,cudaStream_t stream,profiling::GpuProfiler* profile){
    Validate(images);Require(output&&size>=impl_->slot_floats*impl_->slots.size(),"Preprocess output buffer too short",ErrorCode::InternalError);
    for(std::size_t n=0;n<images.size();++n){
        auto& s=impl_->slots[n];if(!s.enabled)continue;
        const auto& p=images[n]->planes[0];if(p.buffer.memory_type==MemoryType::HostPinned)continue;
        const auto row=std::size_t(s.width)*3;const auto* src=static_cast<const unsigned char*>(p.buffer.data);
        for(unsigned y=0;y<s.height;++y)std::memcpy(s.host.as<unsigned char>()+y*row,src+y*p.row_stride_bytes,row);
    }
    for(std::size_t n=0;n<images.size();++n){
        auto& s=impl_->slots[n];auto* dst=output+n*impl_->slot_floats;
        if(!s.enabled){
            int token=profile?profile->Start("image_disabled_zero",stream):-1;
            PERCEPTION_CUDA(cudaMemsetAsync(dst,0,impl_->slot_floats*sizeof(float),stream));if(profile)profile->Stop(token,stream);continue;
        }
        const auto& p=images[n]->planes[0];auto row=std::size_t(s.width)*3;
        int token=profile?profile->Start("images_h2d",stream):-1;
        if(p.buffer.memory_type==MemoryType::HostPinned)PERCEPTION_CUDA(cudaMemcpy2DAsync(s.source.data(),row,p.buffer.data,p.row_stride_bytes,row,s.height,cudaMemcpyHostToDevice,stream));
        else PERCEPTION_CUDA(cudaMemcpyAsync(s.source.data(),s.host.data(),row*s.height,cudaMemcpyHostToDevice,stream));
        if(profile)profile->Stop(token,stream);
        token=profile?profile->Start("image_fused_preprocess",stream):-1;
        FusedImagePreprocess(s.source.as<unsigned char>(),s.params,s.offsets.as<int>(),s.taps.as<SamplingTap>(),dst,stream);
        PERCEPTION_CUDA(cudaPeekAtLastError());if(profile)profile->Stop(token,stream);
    }
}
}
