#include "image_preprocess.hpp"
#include "image_preprocess_kernels.hpp"
#include "static_plan.hpp"
#include "gpu_profiling.hpp"
#include "common/cuda.hpp"
#include <cstring>

namespace perception::bevfusion_det {
namespace {
using gpu::DeviceBytes;
using gpu::PinnedBytes;
constexpr std::size_t kSlotFloats=3*224*384;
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
    PreprocessPlan plan;
    Axis horizontal_axis,vertical_axis;
    PinnedBytes host_crop;
    DeviceBytes crop,horizontal;
};
} // namespace
struct CudaImagePreprocessor::Impl {
    std::array<Slot,5> slots;
};
CudaImagePreprocessor::CudaImagePreprocessor(const StaticCameraPlan& plan,cudaStream_t stream)
    :impl_(std::make_unique<Impl>()) {
    try {
        for(std::size_t n=0;n<5;++n) {
            auto& slot=impl_->slots[n];slot.enabled=plan.cameras[n].valid;
            if(!slot.enabled)continue;
            slot.plan=plan.preprocess[n];
            const auto& p=slot.plan;
            Require(p.width>0 && p.height>0 && p.crop_width>0 && p.crop_height>0 &&
                    p.horizontal.size()==384 && p.vertical.size()==224,
                    "Invalid cached image plan",ErrorCode::InternalError);
            const auto bytes=std::size_t(p.crop_width)*p.crop_height*3;
            slot.host_crop.Reserve(bytes);slot.crop.Reserve(bytes);
            slot.horizontal.Reserve(std::size_t(p.crop_height)*384*3);
            slot.horizontal_axis.Init(p.horizontal,stream);
            slot.vertical_axis.Init(p.vertical,stream);
        }
    } catch(...) {
        // No local/instance coefficient memory may unwind while DMA is pending.
        (void)cudaStreamSynchronize(stream);throw;
    }
}
CudaImagePreprocessor::~CudaImagePreprocessor()=default;
void CudaImagePreprocessor::Validate(const std::array<const ImageView*,5>& images) const {
    for(std::size_t n=0;n<5;++n) {
        const auto& slot=impl_->slots[n];if(!slot.enabled)continue;
        Require(images[n],"Missing enabled camera image");
        // Same metadata contract as the retained CPU Preprocess reference.
        const auto& im=*images[n];const auto& plan=slot.plan;
        Require(im.pixel_format==PixelFormat::RGB8 && im.planes.size()==1,"Expected single plane RGB8");
        const auto& p=im.planes[0];
        Require(plan.width>0 && plan.height>0 && im.width==plan.width && im.height==plan.height,"Image/calibration dimensions differ");
        Require(p.buffer.data && p.buffer.memory_type!=MemoryType::CudaDevice && p.buffer.device_id==-1,"Expected host RGB8 image");
        Require(p.row_stride_bytes>=im.width*3 && p.row_stride_bytes<=SIZE_MAX/im.height && p.buffer.size_bytes>=p.row_stride_bytes*im.height,"Image buffer too short");
    }
}
void CudaImagePreprocessor::Forward(const std::array<const ImageView*,5>& images,float* output,
                                  std::size_t size,cudaStream_t stream,profiling::GpuProfiler* profile) {
    Validate(images);
    Require(output && size>=5*kSlotFloats,"Preprocess output buffer too short",ErrorCode::InternalError);
    // Pack all pageable Host crops first. Separate buffers per slot prevent a
    // later camera's CPU copy from overwriting an in-flight H2D source.
    for(std::size_t n=0;n<5;++n) {
        auto& slot=impl_->slots[n];if(!slot.enabled)continue;
        const auto& plane=images[n]->planes[0];
        if(plane.buffer.memory_type==MemoryType::HostPinned)continue;
        const auto& p=slot.plan;const auto row_bytes=std::size_t(p.crop_width)*3;
        const auto* source=static_cast<const unsigned char*>(plane.buffer.data)+
                           std::size_t(p.top)*plane.row_stride_bytes+std::size_t(p.left)*3;
        for(int y=0;y<p.crop_height;++y)
            std::memcpy(slot.host_crop.as<unsigned char>()+std::size_t(y)*row_bytes,
                        source+std::size_t(y)*plane.row_stride_bytes,row_bytes);
    }
    for(std::size_t n=0;n<5;++n) {
        auto& slot=impl_->slots[n];auto* target=output+n*kSlotFloats;
        if(!slot.enabled) {
            const int token=profile?profile->Start("image_disabled_zero",stream):-1;
            PERCEPTION_CUDA(cudaMemsetAsync(target,0,kSlotFloats*sizeof(float),stream));
            if(profile)profile->Stop(token,stream);
            continue;
        }
        const auto& p=slot.plan;const auto& plane=images[n]->planes[0];
        const auto row_bytes=std::size_t(p.crop_width)*3;
        int token=profile?profile->Start("images_h2d",stream):-1;
        if(plane.buffer.memory_type==MemoryType::HostPinned) {
            const auto* source=static_cast<const unsigned char*>(plane.buffer.data)+
                               std::size_t(p.top)*plane.row_stride_bytes+std::size_t(p.left)*3;
            PERCEPTION_CUDA(cudaMemcpy2DAsync(slot.crop.data(),row_bytes,source,plane.row_stride_bytes,
                                     row_bytes,p.crop_height,cudaMemcpyHostToDevice,stream));
        } else {
            PERCEPTION_CUDA(cudaMemcpyAsync(slot.crop.data(),slot.host_crop.data(),row_bytes*p.crop_height,
                                   cudaMemcpyHostToDevice,stream));
        }
        if(profile)profile->Stop(token,stream);
        token=profile?profile->Start("image_resize_horizontal",stream):-1;
        ResizeImageHorizontal(slot.crop.as<unsigned char>(),p.crop_width,p.crop_height,
                              slot.horizontal_axis.device_spans.as<ImageResizeSpan>(),
                              slot.horizontal_axis.device_weights.as<int>(),
                              slot.horizontal.as<unsigned char>(),stream);
        PERCEPTION_CUDA(cudaPeekAtLastError());
        if(profile)profile->Stop(token,stream);
        token=profile?profile->Start("image_resize_normalize",stream):-1;
        ResizeImageVerticalNormalize(slot.horizontal.as<unsigned char>(),
                                     slot.vertical_axis.device_spans.as<ImageResizeSpan>(),
                                     slot.vertical_axis.device_weights.as<int>(),target,stream);
        PERCEPTION_CUDA(cudaPeekAtLastError());
        if(profile)profile->Stop(token,stream);
    }
}
} // namespace perception::bevfusion_det
