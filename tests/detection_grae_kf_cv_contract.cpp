// Script only public child APIs; link the real fixed CV compositions and predictor.
#include <perception/centerpoint_grae_kf_cv_predictor.hpp>
#include <perception/bevfusion_det_grae_kf_cv_predictor.hpp>
#include <perception/profiling.hpp>
#include "profiling.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace perception;
namespace {
int calls=0;
bool bad_header=false,fail=false;
const ClassTable classes{{0,"car"}};
const std::vector<std::int32_t> supported{0};
const std::vector<std::string> cameras{"front"};
Status Run(const FrameHeader& header,DetectionTrackingResult& output) {
    ++calls;profiling::CompositionScope profile("TestDetectionGRAE");
    if (fail) return {ErrorCode::InvalidArgument,"scripted retryable failure"};
    auto component=profile.BeginComponent();
    {profiling::InferenceScope child("Detector");profiling::CpuStage stage("detect");child.Success();}
    profile.Capture("detector.",component);component=profile.BeginComponent();
    {profiling::InferenceScope child("Tracker");profiling::CpuStage stage("track");child.Success();}
    profile.Capture("tracker.",component);
    DetectionTrackingResult result;result.detection.header=header;result.tracking.header=header;
    if (bad_header) ++result.tracking.header.timestamp_ns;
    result.tracking.objects.push_back({1,{{0,0,1},4,2,1,0},0,.9f,Vector2f{1,0}});
    output=std::move(result);profile.Success();return {};
}
class Center final : public ICenterPointGRAEKFTracker {
public:
    Status Infer(const PointCloudView&,const FrameContext& c,DetectionTrackingResult& r) override {return Run(c.header,r);}
    Status Reset() override {return {};}
    const ClassTable& object_classes() const noexcept override {return classes;}
    const std::vector<std::int32_t>& supported_class_ids() const noexcept override {return supported;}
};
class Fusion final : public IBEVFusionDetGRAEKFTracker {
public:
    Status Infer(const FrameBundle& f,DetectionTrackingResult& r) override {return Run(f.context.header,r);}
    Status Reset() override {return {};}
    const ClassTable& object_classes() const noexcept override {return classes;}
    const std::vector<std::int32_t>& supported_class_ids() const noexcept override {return supported;}
    const std::vector<std::string>& required_camera_ids() const noexcept override {return cameras;}
};
void Check(bool value,const char* message) {if (!value) throw std::runtime_error(message);}
}
namespace perception {
Status CreateCenterPointGRAEKFTracker(const CenterPointGRAEKFTrackerConfig&,std::unique_ptr<ICenterPointGRAEKFTracker>& out) {
    out=std::make_unique<Center>();return {};
}
Status CreateBEVFusionDetGRAEKFTracker(const BEVFusionDetGRAEKFTrackerConfig&,std::unique_ptr<IBEVFusionDetGRAEKFTracker>& out) {
    out=std::make_unique<Fusion>();return {};
}
}
int main() {
    try {
        std::unique_ptr<ICenterPointGRAEKFTrackerCVPredictor> algorithm;
        Check(CreateCenterPointGRAEKFTrackerCVPredictor({},algorithm).ok(),"create");
        PointCloudView cloud;FrameContext context;context.header={0,1,"ego"};
        DetectionTrackingPredictionResult output;
        SetInferenceProfilingEnabled(true);
        Check(algorithm->Infer(cloud,context,output).ok(),"infer");
        const auto profile=GetLastInferenceProfile();bool detector=false,tracker=false,predictor=false;
        for (const auto& sample:profile.stages) {
            detector=detector || sample.name=="detector.detect";
            tracker=tracker || sample.name=="tracker.track";
            predictor=predictor || sample.name=="predictor.extrapolation";
        }
        Check(profile.success && profile.complete && detector && tracker && predictor,"nested profile ownership");
        Check(output.prediction.objects[0].points.size()==60 && output.prediction.header.timestamp_ns==0,"joint results");
        const auto previous_calls=calls;context.header.timestamp_ns=std::numeric_limits<std::int64_t>::max();
        Check(algorithm->Infer(cloud,context,output).code==ErrorCode::InvalidArgument && calls==previous_calls,"prepare before stateful child");
        context.header.timestamp_ns=1;fail=true;
        Check(algorithm->Infer(cloud,context,output).code==ErrorCode::InvalidArgument && output.tracking.header.timestamp_ns==0,"failed child preserves output");
        fail=false;Check(algorithm->Infer(cloud,context,output).ok(),"retry");
        bad_header=true;context.header.timestamp_ns=2;
        Check(algorithm->Infer(cloud,context,output).code==ErrorCode::InvalidState && output.tracking.header.timestamp_ns==1,"postcommit violation");
        bad_header=false;Check(algorithm->Infer(cloud,context,output).code==ErrorCode::InvalidState,"sticky failure");
        Check(algorithm->Reset().ok() && algorithm->Infer(cloud,context,output).ok(),"Reset recovery");
        std::unique_ptr<IBEVFusionDetGRAEKFTrackerCVPredictor> fusion;
        Check(CreateBEVFusionDetGRAEKFTrackerCVPredictor({},fusion).ok() && fusion->required_camera_ids()==cameras,"fusion metadata");
        FrameBundle frame;frame.context=context;Check(fusion->Infer(frame,output).ok(),"fusion infer");
        std::cout<<"PASS fixed CV compositions, preallocation, failures, Reset and profiling\n";return 0;
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
