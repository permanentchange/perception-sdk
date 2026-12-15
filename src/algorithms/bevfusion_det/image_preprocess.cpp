#include "image_preprocess.hpp"
#include "image_preprocess_kernels.hpp"
#include "ops/cuda/image_remap.hpp"
#include "static_plan.hpp"
#include "gpu_profiling.hpp"
#include "common/cuda.hpp"
#include <cstring>
#include <deque>
#include <algorithm>

namespace perception::bevfusion_det {
namespace {
using gpu::DeviceBytes;
using gpu::PinnedBytes;

struct Axis {
    std::vector<ImageResizeSpan> spans;
    std::vector<int> weights;
    DeviceBytes device_spans,device_weights;
    void Init(const std::vector<ResizeCoefficient>& coefficients,cudaStream_t stream) {
        for(const auto& coefficient:coefficients) {
            spans.push_back({coefficient.start,static_cast<int>(weights.size()),
                             static_cast<int>(coefficient.weights.size())});
            weights.insert(weights.end(),coefficient.weights.begin(),coefficient.weights.end());
        }
        device_spans.Reserve(spans.size()*sizeof(ImageResizeSpan));
        device_weights.Reserve(weights.size()*sizeof(int));
        // Host coefficient vectors stay alive until the owning instance is drained.
        PERCEPTION_CUDA(cudaMemcpyAsync(device_spans.data(),spans.data(),spans.size()*sizeof(ImageResizeSpan),cudaMemcpyHostToDevice,stream));
        PERCEPTION_CUDA(cudaMemcpyAsync(device_weights.data(),weights.data(),weights.size()*sizeof(int),cudaMemcpyHostToDevice,stream));
    }
};
struct Slot {
    bool enabled{false};
    bool remap_enabled{false};
    PreprocessPlan plan;
    camera::RemapPlan remap;
    Axis horizontal_axis,vertical_axis;
    PinnedBytes host_crop,host_source;
    DeviceBytes crop,horizontal,source,map_x,map_y;
};
} // namespace
struct CudaImagePreprocessor::Impl {
    std::deque<Slot> slots;
    std::size_t slot_floats{};
};
CudaImagePreprocessor::CudaImagePreprocessor(const StaticCameraPlan& plan,cudaStream_t stream)
    :impl_(std::make_unique<Impl>()) {
    impl_->slots.resize(plan.spec.views);impl_->slot_floats=3*plan.spec.ImagePixels();
    try {
        for(std::size_t n=0;n<impl_->slots.size();++n) {
            auto& slot=impl_->slots[n];slot.enabled=plan.cameras[n].valid;
            if(!slot.enabled)continue;
            slot.plan=plan.preprocess[n];
            const auto& p=slot.plan;
            Require(p.width>0 && p.height>0 && p.crop_width>0 && p.crop_height>0 &&
                    p.horizontal.size()==std::size_t(p.output_width) && p.vertical.size()==std::size_t(p.output_height),
                    "Invalid cached image plan",ErrorCode::InternalError);
            const auto bytes=std::size_t(p.crop_width)*p.crop_height*3;
            slot.remap_enabled=n<plan.remap_enabled.size() && plan.remap_enabled[n];
            if(slot.remap_enabled) {
                slot.remap=plan.remap[n];
                const auto source_row=std::size_t(slot.remap.source_width)*3;
                const auto source_bytes=source_row*slot.remap.source_height;
                const auto map_count=std::size_t(slot.remap.output_width)*slot.remap.output_height;
                Require(slot.remap.source_width>0 && slot.remap.source_height>0 &&
                        slot.remap.output_width==static_cast<std::uint32_t>(p.crop_width) &&
                        slot.remap.output_height==static_cast<std::uint32_t>(p.crop_height) &&
                        slot.remap.map_x.size()==map_count && slot.remap.map_y.size()==map_count,
                        "Invalid cached camera remap plan",ErrorCode::InternalError);
                slot.host_source.Reserve(source_bytes);
                slot.source.Reserve(source_bytes);
                slot.map_x.Reserve(map_count*sizeof(float));
                slot.map_y.Reserve(map_count*sizeof(float));
                PERCEPTION_CUDA(cudaMemcpyAsync(slot.map_x.data(),slot.remap.map_x.data(),map_count*sizeof(float),cudaMemcpyHostToDevice,stream));
                PERCEPTION_CUDA(cudaMemcpyAsync(slot.map_y.data(),slot.remap.map_y.data(),map_count*sizeof(float),cudaMemcpyHostToDevice,stream));
            } else {
                slot.host_crop.Reserve(bytes);
            }
            slot.crop.Reserve(bytes);
            slot.horizontal.Reserve(std::size_t(p.crop_height)*p.output_width*3);
            slot.horizontal_axis.Init(p.horizontal,stream);
            slot.vertical_axis.Init(p.vertical,stream);
        }
    } catch(...) {
        // No local/instance coefficient memory may unwind while DMA is pending.
        (void)cudaStreamSynchronize(stream);throw;
    }
}
CudaImagePreprocessor::~CudaImagePreprocessor()=default;
void CudaImagePreprocessor::Validate(const std::vector<const ImageView*>& images) const {
    Require(images.size()==impl_->slots.size(),"Image slot count mismatch");
    for(std::size_t n=0;n<impl_->slots.size();++n) {
        const auto& slot=impl_->slots[n];if(!slot.enabled)continue;
        Require(images[n],"Missing enabled camera image");
        // Same metadata contract as the retained CPU Preprocess reference.
        const auto& im=*images[n];const auto& plan=slot.plan;
        const unsigned width=slot.remap_enabled?slot.remap.source_width:plan.width;
        const unsigned height=slot.remap_enabled?slot.remap.source_height:plan.height;
        ValidateImageInput(im,width,height);
    }
}
void CudaImagePreprocessor::Forward(const std::vector<const ImageView*>& images,float* output,
                                  std::size_t size,cudaStream_t stream,profiling::GpuProfiler* profile) {
    Validate(images);
    Require(output && size>=impl_->slots.size()*impl_->slot_floats,"Preprocess output buffer too short",ErrorCode::InternalError);
    // Pack all pageable Host crops first. Separate buffers per slot prevent a
    // later camera's CPU copy from overwriting an in-flight H2D source.
    for(std::size_t n=0;n<impl_->slots.size();++n) {
        auto& slot=impl_->slots[n];if(!slot.enabled)continue;
        const auto& plane=images[n]->planes[0];
        if(plane.buffer.memory_type==MemoryType::HostPinned)continue;
        const auto& p=slot.plan;
        if(slot.remap_enabled) {
            const auto row_bytes=std::size_t(slot.remap.source_width)*3;
            const auto* source=static_cast<const unsigned char*>(plane.buffer.data);
            for(std::uint32_t y=0;y<slot.remap.source_height;++y)
                std::memcpy(slot.host_source.as<unsigned char>()+std::size_t(y)*row_bytes,
                            source+std::size_t(y)*plane.row_stride_bytes,row_bytes);
        } else {
            const auto row_bytes=std::size_t(p.crop_width)*3;
            const auto* source=static_cast<const unsigned char*>(plane.buffer.data)+
                               std::size_t(p.top)*plane.row_stride_bytes+std::size_t(p.left)*3;
            for(int y=0;y<p.crop_height;++y)
                std::memcpy(slot.host_crop.as<unsigned char>()+std::size_t(y)*row_bytes,
                            source+std::size_t(y)*plane.row_stride_bytes,row_bytes);
        }
    }
    for(std::size_t n=0;n<impl_->slots.size();++n) {
        auto& slot=impl_->slots[n];auto* target=output+n*impl_->slot_floats;
        if(!slot.enabled) {
            const int token=profile?profile->Start("image_disabled_zero",stream):-1;
            PERCEPTION_CUDA(cudaMemsetAsync(target,0,impl_->slot_floats*sizeof(float),stream));
            if(profile)profile->Stop(token,stream);
            continue;
        }
        const auto& p=slot.plan;const auto& plane=images[n]->planes[0];
        const auto row_bytes=std::size_t(p.crop_width)*3;
        int token=profile?profile->Start("images_h2d",stream):-1;
        if(slot.remap_enabled) {
            const auto source_row=std::size_t(slot.remap.source_width)*3;
            if(plane.buffer.memory_type==MemoryType::HostPinned) {
                PERCEPTION_CUDA(cudaMemcpy2DAsync(slot.source.data(),source_row,
                    plane.buffer.data,plane.row_stride_bytes,source_row,
                    slot.remap.source_height,cudaMemcpyHostToDevice,stream));
            } else {
                PERCEPTION_CUDA(cudaMemcpyAsync(slot.source.data(),slot.host_source.data(),
                    source_row*slot.remap.source_height,cudaMemcpyHostToDevice,stream));
            }
        } else if(plane.buffer.memory_type==MemoryType::HostPinned) {
            const auto* source=static_cast<const unsigned char*>(plane.buffer.data)+
                               std::size_t(p.top)*plane.row_stride_bytes+std::size_t(p.left)*3;
            PERCEPTION_CUDA(cudaMemcpy2DAsync(slot.crop.data(),row_bytes,source,plane.row_stride_bytes,
                                     row_bytes,p.crop_height,cudaMemcpyHostToDevice,stream));
        } else {
            PERCEPTION_CUDA(cudaMemcpyAsync(slot.crop.data(),slot.host_crop.data(),row_bytes*p.crop_height,
                                   cudaMemcpyHostToDevice,stream));
        }
        if(profile)profile->Stop(token,stream);
        if(slot.remap_enabled) {
            token=profile?profile->Start("image_remap",stream):-1;
            gpu::ops::RemapRGB8(slot.source.as<std::uint8_t>(),
                static_cast<int>(slot.remap.source_width),
                static_cast<int>(slot.remap.source_height),
                std::size_t(slot.remap.source_width)*3,
                slot.map_x.as<float>(),slot.map_y.as<float>(),
                static_cast<int>(slot.remap.output_width),
                static_cast<int>(slot.remap.output_height),
                slot.remap.border_rgb.data(),slot.crop.as<std::uint8_t>(),
                row_bytes,stream);
            PERCEPTION_CUDA(cudaPeekAtLastError());
            if(profile)profile->Stop(token,stream);
        }
        token=profile?profile->Start("image_resize_horizontal",stream):-1;
        ResizeImageHorizontal(slot.crop.as<unsigned char>(),p.crop_width,p.crop_height,p.output_width,
                              slot.horizontal_axis.device_spans.as<ImageResizeSpan>(),
                              slot.horizontal_axis.device_weights.as<int>(),
                              slot.horizontal.as<unsigned char>(),stream);
        PERCEPTION_CUDA(cudaPeekAtLastError());
        if(profile)profile->Stop(token,stream);
        token=profile?profile->Start("image_resize_normalize",stream):-1;
        ImageParameters parameters{p.output_height,p.output_width,{},{}};
        std::copy(p.mean.begin(),p.mean.end(),parameters.mean);std::copy(p.stddev.begin(),p.stddev.end(),parameters.stddev);
        ResizeImageVerticalNormalize(slot.horizontal.as<unsigned char>(),parameters,
                                     slot.vertical_axis.device_spans.as<ImageResizeSpan>(),
                                     slot.vertical_axis.device_weights.as<int>(),target,stream);
        PERCEPTION_CUDA(cudaPeekAtLastError());
        if(profile)profile->Stop(token,stream);
    }
}
} // namespace perception::bevfusion_det
