// CPU-only composition contract. Scripted public factories below replace the
// child algorithms only in this test executable, never in the SDK library.
#include <perception/centerpoint_grae_kf_tracker.hpp>
#include <perception/bevfusion_det_grae_kf_tracker.hpp>
#include "profiling.hpp"
#include <iostream>
#include <new>
#include <set>
#include <stdexcept>
#include <utility>

namespace {
void SetFailure(perception::CenterPointVoxelConfig& config) {config.model.sparse_onnx="fail";}
void SetFailure(perception::BEVFusionDetConfig& config) {config.model.graphs["camera"].file="fail";}

using namespace perception;
void Check(bool ok,const char* message) {if (!ok) throw std::runtime_error(message);}
void Ok(const Status& status) {Check(status.ok(),status.message.c_str());}
const ClassTable classes{{-7,"business_car"},{42,"ignored"}};
struct Script {
    ErrorCode detector_error{ErrorCode::Ok},tracker_error{ErrorCode::Ok};
    bool wrong_header{false},allocation_failure{false};
    int detects{0},updates{0};
    GRAEKFTrackerConfig bound;
} script;
Detection Object() {return {{{1,2,3},4,2,1,0},-7,.9f,std::nullopt};}
Status Detect(const FrameHeader& header,DetectionResult& output) {
    profiling::InferenceScope profile("scripted_detector");
    profiling::CpuStage stage("work");++script.detects;
    if (script.allocation_failure) throw std::bad_alloc{};
    if (script.detector_error!=ErrorCode::Ok) return {script.detector_error,"scripted detection failure"};
    DetectionResult result{header,{Object()}};
    if (script.wrong_header) result.header.sequence_id++;
    output=std::move(result);profile.Success();return {};
}
class Detector final : public ILidarDetector {
public:
    Status Infer(const PointCloudView& cloud,DetectionResult& result) override {return Detect(cloud.header,result);}
    const ClassTable& object_classes() const noexcept override {return classes;}
};
class FusionDetector final : public IBEVFusionDet {
public:
    Status Infer(const FrameBundle& frame,DetectionResult& result) override {return Detect(frame.context.header,result);}
    const ClassTable& object_classes() const noexcept override {return classes;}
    const std::vector<std::string>& required_camera_ids() const noexcept override {return cameras_;}
private:
    const std::vector<std::string> cameras_{"front"};
};
class Tracker final : public IGRAEKFTracker {
public:
    explicit Tracker(GRAEKFTrackerConfig config) : config_(std::move(config)) {}
    Status Update(const DetectionResult& detections,const FrameContext& context,TrackingResult& result) override {
        profiling::InferenceScope profile("scripted_tracker");
        profiling::CpuStage stage("work");++script.updates;
        if (script.tracker_error!=ErrorCode::Ok) return {script.tracker_error,"scripted tracking failure"};
        if (!context.ego_pose || context.header.timestamp_ns<=last_)
            return {ErrorCode::InvalidArgument,"invalid pose/time"};
        TrackingResult next{context.header,{}};
        for (const auto& d:detections.objects) next.objects.push_back({1,d.box,d.class_id,d.score,d.velocity});
        result=std::move(next);last_=context.header.timestamp_ns;
        profile.Success();return {};
    }
    Status Reset() override {last_=-1;return {};}
    const ClassTable& object_classes() const noexcept override {return config_.object_classes;}
    const std::vector<std::int32_t>& supported_class_ids() const noexcept override {return supported_;}
private:
    GRAEKFTrackerConfig config_;
    std::int64_t last_{-1};
    const std::vector<std::int32_t> supported_{-7};
};
FrameContext Context(std::int64_t time) {
    FrameContext context;context.header={time,static_cast<std::uint64_t>(time),"ego"};
    context.ego_pose=EgoPose{time,"odom",{}};return context;
}
struct LidarCase {
    using Config=CenterPointGRAEKFTrackerConfig;
    using Interface=ICenterPointGRAEKFTracker;
    static constexpr const char* profile="CenterPointGRAEKFTracker";
    static Status Create(const Config& config,std::unique_ptr<Interface>& out) {return CreateCenterPointGRAEKFTracker(config,out);}
    static Status Infer(Interface& instance,const FrameContext& context,DetectionTrackingResult& result) {
        PointCloudView cloud;cloud.header=context.header;return instance.Infer(cloud,context,result);
    }
};
struct FusionCase {
    using Config=BEVFusionDetGRAEKFTrackerConfig;
    using Interface=IBEVFusionDetGRAEKFTracker;
    static constexpr const char* profile="BEVFusionDetGRAEKFTracker";
    static Status Create(const Config& config,std::unique_ptr<Interface>& out) {return CreateBEVFusionDetGRAEKFTracker(config,out);}
    static Status Infer(Interface& instance,const FrameContext& context,DetectionTrackingResult& result) {
        FrameBundle frame;frame.context=context;return instance.Infer(frame,result);
    }
};
template<class Case> void Contract() {
    script=Script{};
    typename Case::Config config;
    config.tracker.object_classes={{999,"stale_class_table"}};
    config.tracker.history.duration_sec=.3;
    config.tracker.association.distance_scale_m=2;
    config.tracker.lifecycle.max_missed_frames=5;
    config.tracker.class_mapping=GRAEClassMapping{{"business_car","car"},{"ignored",std::nullopt}};
    std::unique_ptr<typename Case::Interface> instance;Ok(Case::Create(config,instance));
    Check(config.tracker.object_classes.at(0).id==999,"factory modified caller configuration");
    Check(script.bound.object_classes.size()==2 && script.bound.object_classes[0].id==-7 &&
          script.bound.class_mapping==config.tracker.class_mapping,"actual detector classes/mapping not bound");
    Check(script.bound.history.duration_sec==.3 &&
          script.bound.association.distance_scale_m==2 && script.bound.lifecycle.max_missed_frames==5,
          "composition dropped algorithm parameters");
    const auto* metadata=&instance->object_classes();
    Check(metadata->size()==2 && instance->supported_class_ids()==std::vector<std::int32_t>{-7},"composition metadata");
    auto* original=instance.get();
    auto bad=config;bad.tracker.device_id=1;
    Check(Case::Create(bad,instance).code==ErrorCode::InvalidConfig && instance.get()==original,"device mismatch replaced instance");
    bad=config;bad.tracker.ego_frame_id="other";
    Check(Case::Create(bad,instance).code==ErrorCode::InvalidConfig && instance.get()==original,"frame mismatch replaced instance");
    for (const bool detector:{true,false}) {
        bad=config;
        if (detector) SetFailure(bad.detector);else bad.tracker.model.spatial_engine_path="fail";
        Check(Case::Create(bad,instance).code==ErrorCode::ModelLoadFailed && instance.get()==original,"child creation replaced instance");
    }
    DetectionTrackingResult result;Ok(Case::Infer(*instance,Context(1),result));
    Check(result.detection.objects.size()==1 && result.tracking.objects.at(0).track_id==1,"joint output");
    const auto saved=result;
    auto unchanged=[&] {
        Check(result.detection.header.timestamp_ns==saved.detection.header.timestamp_ns &&
              result.tracking.header.timestamp_ns==saved.tracking.header.timestamp_ns &&
              result.detection.objects.size()==saved.detection.objects.size() &&
              result.tracking.objects.at(0).track_id==saved.tracking.objects.at(0).track_id &&
              result.detection.objects.at(0).box.center.x==saved.detection.objects.at(0).box.center.x,"failed call overwrote joint output");
    };
    script.detector_error=ErrorCode::InferenceFailed;const auto updates=script.updates;
    Check(Case::Infer(*instance,Context(2),result).code==ErrorCode::InferenceFailed && script.updates==updates,"detection failure advanced tracker");unchanged();
    script.detector_error=ErrorCode::Ok;script.tracker_error=ErrorCode::UnsupportedFormat;
    Check(Case::Infer(*instance,Context(2),result).code==ErrorCode::UnsupportedFormat,"tracker error code");unchanged();
    script.tracker_error=ErrorCode::Ok;script.allocation_failure=true;
    Check(Case::Infer(*instance,Context(2),result).code==ErrorCode::OutOfMemory,"allocation failure status");unchanged();
    script.allocation_failure=false;
    auto no_pose=Context(2);no_pose.ego_pose.reset();
    Check(Case::Infer(*instance,no_pose,result).code==ErrorCode::InvalidArgument,"missing pose accepted");unchanged();
    Ok(Case::Infer(*instance,Context(2),result)); // failed calls did not consume time
    Check(Case::Infer(*instance,Context(2),result).code==ErrorCode::InvalidArgument,"duplicate timestamp accepted");
    Ok(instance->Reset());Ok(Case::Infer(*instance,Context(0),result));
    Check(&instance->object_classes()==metadata && result.tracking.objects.at(0).track_id==1,"Reset changed metadata or ID lifecycle");

    SetInferenceProfilingEnabled(true);
    Ok(Case::Infer(*instance,Context(1),result));
    const auto profile=GetLastInferenceProfile();
    Check(profile.algorithm==Case::profile && profile.success && profile.complete,"composition profile identity/status");
    std::set<std::string> stages;
    for (const auto& stage:profile.stages) stages.insert(stage.name);
    Check(stages.count("detector.work") && stages.count("tracker.work") &&
          stages.count("detector.call") && stages.count("tracker.call") &&
          stages.count("detector.profile_wall") && stages.count("tracker.profile_wall"),"component stages lost/merged");
    script.tracker_error=ErrorCode::InferenceFailed;
    Check(!Case::Infer(*instance,Context(2),result).ok() && !GetLastInferenceProfile().success,"failed composition profile marked successful");
    script.tracker_error=ErrorCode::Ok;
    Check(profile.success && stages.size()==profile.stages.size(),"old profile snapshot invalidated");
    script.allocation_failure=true;
    Check(Case::Infer(*instance,Context(2),result).code==ErrorCode::OutOfMemory &&
          !GetLastInferenceProfile().success && !GetLastInferenceProfile().complete,"exception profile must be incomplete");
    script.allocation_failure=false;
    SetInferenceProfilingEnabled(false);Check(GetLastInferenceProfile().algorithm.empty(),"profiling OFF retained snapshot");

    script.detector_error=ErrorCode::InvalidState;
    Check(Case::Infer(*instance,Context(2),result).code==ErrorCode::InvalidState,"invalid detector state not propagated");
    script.detector_error=ErrorCode::Ok;const auto detects=script.detects;
    Check(instance->Reset().code==ErrorCode::InvalidState &&
          Case::Infer(*instance,Context(2),result).code==ErrorCode::InvalidState && script.detects==detects,"Reset repaired invalid detector");
    Ok(Case::Create(config,instance));script.tracker_error=ErrorCode::DeviceLost;
    Check(Case::Infer(*instance,Context(1),result).code==ErrorCode::DeviceLost &&
          instance->Reset().code==ErrorCode::DeviceLost,"DeviceLost not latched");
    script.tracker_error=ErrorCode::Ok;
    Ok(Case::Create(config,instance));script.wrong_header=true;
    Check(Case::Infer(*instance,Context(1),result).code==ErrorCode::InvalidState,"invalid detector output header accepted");
    script.wrong_header=false;
}
} // namespace

namespace perception {
Status CreateCenterPointVoxel(const CenterPointVoxelConfig& config,std::unique_ptr<ILidarDetector>& out) {
    if (config.model.sparse_onnx=="fail") return {ErrorCode::ModelLoadFailed,"scripted factory"};
    out=std::make_unique<Detector>();return {};
}
Status CreateBEVFusionDet(const BEVFusionDetConfig& config,std::unique_ptr<IBEVFusionDet>& out) {
    if (config.model.graphs.count("camera") && config.model.graphs.at("camera").file=="fail") return {ErrorCode::ModelLoadFailed,"scripted factory"};
    out=std::make_unique<FusionDetector>();return {};
}
Status CreateGRAEKFTracker(const GRAEKFTrackerConfig& config,std::unique_ptr<IGRAEKFTracker>& out) {
    if (config.model.spatial_engine_path=="fail") return {ErrorCode::ModelLoadFailed,"scripted factory"};
    script.bound=config;out=std::make_unique<Tracker>(config);return {};
}
} // namespace perception

int main() {
    try {
        Contract<LidarCase>();Contract<FusionCase>();
        script=Script{};
        std::unique_ptr<ICenterPointGRAEKFTracker> lidar;Ok(CreateCenterPointGRAEKFTracker({},lidar));
        PointCloudView cloud;cloud.header={1,1,"other"};DetectionTrackingResult result;
        Check(lidar->Infer(cloud,Context(1),result).code==ErrorCode::InvalidArgument && script.detects==0,"mismatched cloud reached detector");
        std::unique_ptr<IBEVFusionDetGRAEKFTracker> fusion;Ok(CreateBEVFusionDetGRAEKFTracker({},fusion));
        Check(fusion->required_camera_ids()==std::vector<std::string>{"front"},"required camera metadata");
        std::cout<<"PASS composition transactions, metadata, failures, Reset and profiling (scripted CPU children only)\n";
        return 0;
    } catch (const std::exception& e) {std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
}
