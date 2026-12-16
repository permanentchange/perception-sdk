#include "bevfusion_det_fixture.hpp"
// Target-device regression test; no model assets or TensorRT Engines required.
#include "algorithms/bevfusion_det/image_preprocess.hpp"
#include "algorithms/bevfusion_det/image_preprocess_kernels.hpp"
#include "algorithms/bevfusion_det/static_plan.hpp"
#include "common/cuda.hpp"
#include "gpu_profiling.hpp"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <memory>

#define CHECK(x) do {if(!(x))throw std::runtime_error(#x);}while(false)
namespace {
using namespace perception;
using namespace perception::bevfusion_det;
using gpu::DeviceBytes;
using gpu::PinnedBytes;
constexpr std::size_t kSlot=3*224*384,kTotal=5*kSlot,kGuard=32;
struct Stream {
    cudaStream_t value{nullptr};
    Stream(){PERCEPTION_CUDA(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking));}
    ~Stream(){if(value){(void)cudaStreamSynchronize(value);(void)cudaStreamDestroy(value);}}
};
struct Drain {cudaStream_t stream;~Drain(){(void)cudaStreamSynchronize(stream);}};
template<class F> void ExpectFailure(F f) {
    bool failed=false;try{f();}catch(const Failure&){failed=true;}CHECK(failed);
}
// Also compare the intermediate UInt8 pass, not only normalized output.
void CheckHorizontal(const ImageView& image,const PreprocessPlan& plan,
                     const ImageWorkspace& reference,cudaStream_t stream) {
    std::vector<unsigned char> crop(std::size_t(plan.crop_width)*plan.crop_height*3);
    const auto& plane=image.planes[0];const auto row=std::size_t(plan.crop_width)*3;
    const auto* src=static_cast<const unsigned char*>(plane.buffer.data)+
                    std::size_t(plan.top)*plane.row_stride_bytes+std::size_t(plan.left)*3;
    for(int y=0;y<plan.crop_height;++y)
        std::memcpy(crop.data()+std::size_t(y)*row,src+std::size_t(y)*plane.row_stride_bytes,row);
    std::vector<ImageResizeSpan> spans;std::vector<int> weights;
    for(const auto& c:plan.horizontal) {
        spans.push_back({c.start,static_cast<int>(weights.size()),static_cast<int>(c.weights.size())});
        weights.insert(weights.end(),c.weights.begin(),c.weights.end());
    }
    DeviceBytes in,out,ds,dw;std::vector<unsigned char> actual(reference.horizontal.size());
    Drain drain{stream};
    in.Reserve(crop.size());out.Reserve(actual.size());
    ds.Reserve(spans.size()*sizeof(ImageResizeSpan));dw.Reserve(weights.size()*sizeof(int));
    PERCEPTION_CUDA(cudaMemcpyAsync(in.data(),crop.data(),crop.size(),cudaMemcpyHostToDevice,stream));
    PERCEPTION_CUDA(cudaMemcpyAsync(ds.data(),spans.data(),spans.size()*sizeof(ImageResizeSpan),cudaMemcpyHostToDevice,stream));
    PERCEPTION_CUDA(cudaMemcpyAsync(dw.data(),weights.data(),weights.size()*sizeof(int),cudaMemcpyHostToDevice,stream));
    ResizeImageHorizontal(in.as<unsigned char>(),plan.crop_width,plan.crop_height,plan.output_width,
                          ds.as<ImageResizeSpan>(),dw.as<int>(),out.as<unsigned char>(),stream);
    PERCEPTION_CUDA(cudaGetLastError());
    PERCEPTION_CUDA(cudaMemcpyAsync(actual.data(),out.data(),actual.size(),cudaMemcpyDeviceToHost,stream));
    PERCEPTION_CUDA(cudaStreamSynchronize(stream));CHECK(actual==reference.horizontal);
}
void Test(unsigned width,unsigned height,unsigned disabled_mask) {
    Stream stream;
    auto plan=FixtureCameraPlan();
    for(std::size_t n=0;n<5;++n) {
        plan.cameras[n].valid=(disabled_mask&(1u<<n))==0;
        if(plan.cameras[n].valid)plan.preprocess[n]=MakePreprocessPlan(width,height);
    }
    std::array<std::vector<unsigned char>,5> source;
    std::array<PinnedBytes,5> pinned;
    std::array<ImageView,5> views;
    std::vector<const ImageView*> images(5,nullptr);
    DeviceBytes output;
    std::unique_ptr<CudaImagePreprocessor> gpu;
    profiling::GpuProfiler profiler;
    std::vector<float> expected(kTotal+kGuard),actual(kTotal+kGuard),sentinel(kTotal+kGuard,123.f);
    ImageWorkspace reference;
    Drain drain{stream.value}; // Drains before every async source/destination is destroyed.
    gpu=std::make_unique<CudaImagePreprocessor>(plan,stream.value);
    output.Reserve((kTotal+kGuard)*sizeof(float));
    const auto stride=std::size_t(width)*3+19;
    for(int frame=0;frame<4;++frame) {
        std::fill(expected.begin(),expected.end(),0.f);
        std::fill(expected.begin()+kTotal,expected.end(),123.f);
        for(std::size_t n=0;n<5;++n) {
            if(!plan.cameras[n].valid)continue;
            source[n].assign((height-1)*stride+std::size_t(width)*3+13,0xa5);
            auto* data=source[n].data()+13;
            for(unsigned y=0;y<height;++y)for(unsigned x=0;x<width;++x)for(unsigned c=0;c<3;++c) {
                unsigned value=(17*x+31*y+67*n+53*c)%256;
                if(frame==1)value=((x+y+c)%2)?255:0;
                if(frame==2)value=(x==width/2 || y==height/2)?255:0;
                if(frame==3)value=c==1?255:0;
                data[std::size_t(y)*stride+x*3+c]=static_cast<unsigned char>(value);
            }
            auto& im=views[n];im.width=width;im.height=height;im.pixel_format=PixelFormat::RGB8;
            const bool use_pinned=(frame+n)%2!=0;
            if(use_pinned) {
                pinned[n].Reserve(source[n].size());
                std::memcpy(pinned[n].data(),source[n].data(),source[n].size());
                data=pinned[n].as<unsigned char>()+13;
            }
            im.planes={{{data,(height-1)*stride+std::size_t(width)*3,use_pinned?MemoryType::HostPinned:MemoryType::Host,-1},stride}};
            images[n]=&im;
            Preprocess(im,plan.preprocess[n],reference,expected.data()+n*kSlot,kSlot);
            if(frame==1)CheckHorizontal(im,plan.preprocess[n],reference,stream.value);
        }
        // Poison every slot and trailing guard, including disabled slots.
        PERCEPTION_CUDA(cudaMemcpyAsync(output.data(),sentinel.data(),sentinel.size()*sizeof(float),cudaMemcpyHostToDevice,stream.value));
        SetInferenceProfilingEnabled(frame%2!=0);
        {
            profiling::InferenceScope scope("BEVFusionDetImagePreprocess");
            profiler.Begin();gpu->Forward(images,output.as<float>(),kTotal,stream.value,&profiler);
            PERCEPTION_CUDA(cudaMemcpyAsync(actual.data(),output.data(),actual.size()*sizeof(float),cudaMemcpyDeviceToHost,stream.value));
            PERCEPTION_CUDA(cudaStreamSynchronize(stream.value));profiler.Collect();scope.Success();
        }
        CHECK(std::memcmp(actual.data(),expected.data(),expected.size()*sizeof(float))==0);
        if(frame%2) {
            const auto profile=GetLastInferenceProfile();
            CHECK(profile.success && profile.complete && !profile.stages.empty());
        }
        SetInferenceProfilingEnabled(false);
    }
    // All validation occurs before enqueue; invalid calls leave the previous
    // output untouched and the instance can be used again.
    const auto it=std::find_if(images.begin(),images.end(),[](auto* p){return p!=nullptr;});
    if(it!=images.end()) {
        const auto n=static_cast<std::size_t>(it-images.begin());
        const auto good=views[n];
        auto reject=[&] {ExpectFailure([&]{gpu->Forward(images,output.as<float>(),kTotal,stream.value);});};
        images[n]=nullptr;reject();images[n]=&views[n];
        views[n].pixel_format=PixelFormat::BGR8;reject();views[n]=good;
        views[n].width++;reject();views[n]=good;
        views[n].planes.clear();reject();views[n]=good;
        views[n].planes[0].row_stride_bytes=1;reject();views[n]=good;
        views[n].planes[0].buffer.size_bytes=1;reject();views[n]=good;
        views[n].planes[0].buffer.data=nullptr;reject();views[n]=good;
        views[n].planes[0].buffer.memory_type=MemoryType::CudaDevice;reject();views[n]=good;
        views[n].planes[0].buffer.device_id=0;reject();views[n]=good;
        views[n].planes[0].buffer.memory_type=static_cast<MemoryType>(99);reject();views[n]=good;
    }
    ExpectFailure([&]{gpu->Forward(images,nullptr,kTotal,stream.value);});
    ExpectFailure([&]{gpu->Forward(images,output.as<float>(),kTotal-1,stream.value);});
    PERCEPTION_CUDA(cudaMemcpyAsync(actual.data(),output.data(),actual.size()*sizeof(float),cudaMemcpyDeviceToHost,stream.value));
    PERCEPTION_CUDA(cudaStreamSynchronize(stream.value));
    CHECK(std::memcmp(actual.data(),expected.data(),expected.size()*sizeof(float))==0);
    gpu->Forward(images,output.as<float>(),kTotal,stream.value);
    PERCEPTION_CUDA(cudaMemcpyAsync(actual.data(),output.data(),actual.size()*sizeof(float),cudaMemcpyDeviceToHost,stream.value));
    PERCEPTION_CUDA(cudaStreamSynchronize(stream.value));
    CHECK(std::memcmp(actual.data(),expected.data(),expected.size()*sizeof(float))==0);
}
void TestRemap(bool pinned_input) {
    Stream stream;
    auto plan=FixtureCameraPlan();
    plan.remap.resize(5);
    plan.remap_enabled.assign(5,false);
    plan.cameras[0].valid=true;
    plan.preprocess[0]=MakePreprocessPlan(960,540);

    camera::FisheyeCalibration source_calibration;
    source_calibration.source_width=640;source_calibration.source_height=360;
    source_calibration.intrinsic={175.46810733666666,174.34818774333333,319.2322813233333,183.08219648};
    source_calibration.coefficients={0.08312177,0.00255294,-0.0186778,0.00443242};
    camera::PinholeCalibration target_calibration;
    target_calibration.width=960;target_calibration.height=540;
    target_calibration.intrinsic={260,260,480,270};
    const auto& p=plan.preprocess[0];
    plan.remap[0]=camera::BuildOpenCVFisheyeRemapPlan(
        source_calibration,target_calibration,
        {static_cast<std::uint32_t>(p.left),static_cast<std::uint32_t>(p.top),
         static_cast<std::uint32_t>(p.crop_width),static_cast<std::uint32_t>(p.crop_height)},
        {0,0,0});
    plan.remap_enabled[0]=true;

    const unsigned width=source_calibration.source_width;
    const unsigned height=source_calibration.source_height;
    const std::size_t stride=std::size_t(width)*3+19;
    const std::size_t source_bytes=(height-1)*stride+std::size_t(width)*3;
    std::vector<unsigned char> raw(source_bytes,0xa5);
    for(unsigned y=0;y<height;++y)for(unsigned x=0;x<width;++x)for(unsigned c=0;c<3;++c)
        raw[std::size_t(y)*stride+x*3+c]=static_cast<unsigned char>((x*13+y*7+c*61)%256);
    PinnedBytes pinned;
    const unsigned char* input=raw.data();
    if(pinned_input){pinned.Reserve(source_bytes);std::memcpy(pinned.data(),raw.data(),source_bytes);input=pinned.as<unsigned char>();}

    ImageView image;image.width=width;image.height=height;image.pixel_format=PixelFormat::RGB8;
    image.planes={{{const_cast<unsigned char*>(input),source_bytes,
        pinned_input?MemoryType::HostPinned:MemoryType::Host,-1},stride}};
    std::vector<const ImageView*> images(5,nullptr);images[0]=&image;

    const std::size_t roi_stride=std::size_t(p.crop_width)*3;
    std::vector<unsigned char> roi(roi_stride*p.crop_height);
    camera::RemapRGB8Reference(raw.data(),stride,plan.remap[0],roi.data(),roi_stride);
    ImageView rectified_roi;rectified_roi.width=p.crop_width;rectified_roi.height=p.crop_height;
    rectified_roi.pixel_format=PixelFormat::RGB8;
    rectified_roi.planes={{{roi.data(),roi.size(),MemoryType::Host,-1},roi_stride}};
    auto cropped_plan=p;cropped_plan.width=p.crop_width;cropped_plan.height=p.crop_height;
    cropped_plan.left=0;cropped_plan.top=0;
    std::vector<float> expected(kTotal,0.f),actual(kTotal,0.f);
    ImageWorkspace reference;
    Preprocess(rectified_roi,cropped_plan,reference,expected.data(),kSlot);

    DeviceBytes output;
    output.Reserve(kTotal*sizeof(float));
    std::unique_ptr<CudaImagePreprocessor> gpu;
    Drain drain{stream.value};
    gpu=std::make_unique<CudaImagePreprocessor>(plan,stream.value);
    profiling::GpuProfiler profiler;
    SetInferenceProfilingEnabled(true);
    {
        profiling::InferenceScope scope("BEVFusionDetImageRemap");
        profiler.Begin();gpu->Validate(images);
        gpu->Forward(images,output.as<float>(),kTotal,stream.value,&profiler);
        PERCEPTION_CUDA(cudaMemcpyAsync(actual.data(),output.data(),kTotal*sizeof(float),cudaMemcpyDeviceToHost,stream.value));
        PERCEPTION_CUDA(cudaStreamSynchronize(stream.value));profiler.Collect();scope.Success();
    }
    // Disabling profiling clears the last profile; take its snapshot first.
    const auto profile=GetLastInferenceProfile();
    SetInferenceProfilingEnabled(false);
    CHECK(std::memcmp(actual.data(),expected.data(),kTotal*sizeof(float))==0);
    CHECK(profile.success&&profile.complete&&!profile.stages.empty());
    const auto remap=std::find_if(profile.stages.begin(),profile.stages.end(),
        [](const auto& stage){return stage.name=="image_remap" && stage.timer=="gpu";});
    CHECK(remap!=profile.stages.end());
    CHECK(remap->elapsed_ms>=0.0);
}
} // namespace
int main() {
    int count=0;const auto status=cudaGetDeviceCount(&count);
    if(status==cudaErrorNoDevice || status==cudaErrorInsufficientDriver || (status==cudaSuccess && !count)) {
        std::cout<<"SKIP: CUDA device unavailable\n";return 77;
    }
    try {
        PERCEPTION_CUDA(status);perception::gpu::DeviceScope device(0);
        Test(640,360,0);             // All five cameras, 16:9 crop and downsample.
        Test(1280,1024,1u<<2);       // 5:4 crop, middle slot disabled.
        Test(16,9,(1u<<0)|(1u<<4)); // Upsample, boundary slots disabled.
        Test(20,16,0);              // 5:4 upsample.
        Test(640,360,31);            // No enabled camera, no stale image data.
        TestRemap(false);            // Raw fisheye, pageable RGB8, source/target dimensions differ.
        TestRemap(true);             // Raw fisheye, HostPinned RGB8.
        std::cout<<"CUDA image preprocessing matches CPU: Bicubic UInt8 intermediate, Float32 CHW, Host/HostPinned, stride, ROI fisheye remap, slots, reuse and validation\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
