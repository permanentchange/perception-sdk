#include "bevfusion_det_fixture.hpp"
#include "algorithms/bevfusion_det/ops.hpp"
#include <algorithm>
#include <iostream>
#include <limits>

namespace {
using namespace perception;
using namespace perception::bevfusion_det;
void Check(bool ok) {if (!ok) throw std::runtime_error("contract expectation failed");}
template<class F> void Reject(F work,ErrorCode code=ErrorCode::InvalidArgument) {
    try {work();} catch (const Failure& e) {Check(e.code==code);return;}
    throw std::runtime_error("invalid descriptor/output accepted");
}
void Inputs() {
    float data[8]={0,0,0,0,0,0,1,1};
    PointCloudView p{{data,sizeof(data),MemoryType::Host,-1},1,sizeof(data),
        {{"y",ScalarType::Float32,0},{"x",ScalarType::Float32,8},{"z",ScalarType::Float32,16},
         {"ring",ScalarType::UInt16,20},{"intensity",ScalarType::Float32,24},{"has_intensity",ScalarType::Float32,28}}, {}};
    Check(ValidatePointInput(p)==std::array<std::size_t,5>{8,0,16,24,28});
    Check(Voxelize(p).counts==std::vector<std::int32_t>{1});
    auto bad=p;bad.buffer.memory_type=static_cast<MemoryType>(99);
    Reject([&]{Voxelize(bad);},ErrorCode::UnsupportedFormat);
    bad=p;bad.fields[1].offset_bytes=0;Reject([&]{ValidatePointInput(bad);});
    bad=p;bad.fields[3].name="Ring";Reject([&]{ValidatePointInput(bad);});
    bad=p;bad.fields[3].name="x";Reject([&]{ValidatePointInput(bad);});
    bad=p;bad.fields[3].scalar_type=static_cast<ScalarType>(99);Reject([&]{ValidatePointInput(bad);});
    bad=p;bad.fields[1].scalar_type=ScalarType::UInt32;Reject([&]{ValidatePointInput(bad);});
    bad=p;bad.fields[3].offset_bytes=SIZE_MAX;Reject([&]{ValidatePointInput(bad);});
    bad=p;--bad.buffer.size_bytes;Reject([&]{ValidatePointInput(bad);});
    bad=p;bad.point_stride=SIZE_MAX;Reject([&]{ValidatePointInput(bad);});
    bad=p;bad.point_count=SIZE_MAX;Reject([&]{ValidatePointInput(bad);});
    bad=p;bad.buffer.device_id=0;Reject([&]{ValidatePointInput(bad);});
    bad=p;bad.buffer.data=nullptr;Reject([&]{ValidatePointInput(bad);});

    constexpr unsigned width=640,height=360;
    const std::size_t stride=width*3+4,bytes=(height-1)*stride+width*3;
    std::vector<unsigned char> pixels(bytes,127);
    ImageView image;image.width=width;image.height=height;
    image.planes={{{pixels.data(),bytes,MemoryType::Host,-1},stride}};
    ValidateImageInput(image,width,height);Mat4 augmentation;
    Check(Preprocess(image,augmentation).size()==3*224*384);
    auto wrong=image;--wrong.planes[0].buffer.size_bytes;Reject([&]{Preprocess(wrong,augmentation);});
    wrong=image;wrong.planes[0].row_stride_bytes=SIZE_MAX;Reject([&]{ValidateImageInput(wrong,width,height);});
    wrong=image;wrong.planes[0].buffer.memory_type=static_cast<MemoryType>(99);
    Reject([&]{ValidateImageInput(wrong,width,height);},ErrorCode::UnsupportedFormat);
    wrong=image;wrong.planes.push_back(image.planes[0]);Reject([&]{ValidateImageInput(wrong,width,height);});
    wrong=image;wrong.pixel_format=PixelFormat::NV12;Reject([&]{ValidateImageInput(wrong,width,height);});
}
void OutputsAndShapes() {
    std::map<std::string,std::vector<float>> p;
    for (auto name:{"center","rot","vel"}) p[name].resize(400);
    p["height"].resize(200);p["dim"].resize(600);p["score"].resize(1800);
    BEVFusionDetConfig config;config.score_threshold=0;p["score"][0]=.9f;
    auto result=Decode(p,config,{});Check(result.objects.size()==200 && result.objects[0].box.length==1);
    result.header.frame_id="keep";const auto count=result.objects.size();
    auto reject=[&] {
        Reject([&]{result=Decode(p,config,{});},ErrorCode::InferenceFailed);
        Check(result.header.frame_id=="keep" && result.objects.size()==count && result.objects[0].score==.9f);
    };
    for (int axis=0;axis<3;++axis) {p["dim"][axis*200]=-1000;reject();p["dim"][axis*200]=0;}
    for (float score:{-0.1f,1.2f,std::numeric_limits<float>::infinity()}) {
        for (int c=0;c<9;++c) p["score"][c*200]=score;
        reject();
    }
    std::fill(p["score"].begin(),p["score"].end(),0);
    p["score"][0]=.9f;p["center"][0]=std::numeric_limits<float>::quiet_NaN();reject();p["center"][0]=0;
    RequireTensorShape({1,2,200},{1,2,200},"center");
    Reject([&]{RequireTensorShape({1,200,2},{1,2,200},"center");},ErrorCode::ModelLoadFailed);
    Reject([&]{RequireTensorShape({400},{1,2,200},"center");},ErrorCode::ModelLoadFailed);
}
} // namespace
int main() {try {Inputs();OutputsAndShapes();std::cout<<"PASS BEVFusionDet input/output and rank/axis contracts\n";return 0;}
catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}}
