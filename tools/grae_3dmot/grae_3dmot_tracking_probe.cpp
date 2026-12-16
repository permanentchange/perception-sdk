// Diagnostic-only SDK frame fixtures. Production Pipeline always uses real TRT.
#include "algorithms/grae_3dmot/pipeline.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace perception::grae {
namespace {
constexpr std::int64_t kTime=1700000000123456789LL;
void Check(bool condition,const char* message) {if (!condition) throw std::runtime_error(message);}
void Ok(const Status& status) {if (!status.ok()) throw std::runtime_error(status.message);}
struct Sample {FrameContext context;DetectionResult detections;};
Sample Frame(double seconds,double ego_x,double yaw,const std::vector<std::pair<int,float>>& objects) {
    Sample s;s.context.header={kTime+static_cast<std::int64_t>(seconds*1e9),0,"ego"};
    s.context.ego_pose=EgoPose{s.context.header.timestamp_ns,"tracking_reference",
        {{ego_x,0,0},{std::cos(yaw/2),0,0,std::sin(yaw/2)}}};
    s.detections.header=s.context.header;
    for (const auto& object:objects) {
        const double x=object.second-ego_x;
        s.detections.objects.push_back({{{static_cast<float>(std::cos(yaw)*x),static_cast<float>(-std::sin(yaw)*x),1},
                                        4,2,1.5f,static_cast<float>(-yaw)},object.first,0.9f,std::nullopt});
    }
    return s;
}
const TrackState& State(const Pipeline& pipeline,std::uint64_t id) {
    const auto& states=pipeline.manager().tracks();
    const auto it=std::find_if(states.begin(),states.end(),[&](const auto& t){return t.id==id;});
    Check(it!=states.end(),"Expected persistent track ID missing");return *it;
}
void Run(Pipeline& pipeline,const Sample& sample,TrackingFrame& out) {
    Ok(pipeline.Update(sample.detections,sample.context,out));
    for (const auto& t:pipeline.manager().tracks()) {
        ValidateGeometry(t.snapshot.predicted);
        for (auto f:t.snapshot.motion_feature) Check(std::isfinite(f),"Non-finite stored Motion Feature");
    }
}
void CheckHistory(const Pipeline& pipeline,const Sample& sample,const GRAETrackerConfig& config) {
    GeometryFrame geometry;Ok(DetectionsToReference(sample.detections,sample.context,config.ego_frame_id,pipeline.class_mapping(),geometry));
    TrackingPlan plan;Ok(pipeline.manager().Prepare(std::move(geometry),pipeline.class_mapping(),plan));
    const auto& states=pipeline.manager().tracks();
    Check(plan.input.features.history.m==static_cast<int>(states.size()),"History M mismatch");
    for (std::size_t j=0;j<states.size();++j) for (std::size_t k=0;k<128;++k)
        Check(plan.input.features.history.tracked_feature.values[j*128+k]==states[j].snapshot.motion_feature[k],"Historical Feature not passed into next TRT input");
}
} // namespace
void ProbeTracking(const std::string& model,int device) {
    GRAETrackerConfig config;config.model_config_path=model;config.device_id=device;
    config.object_classes={{42,"car"},{7,"truck"},{99,"barrier"}};
    std::unique_ptr<Pipeline> pipeline;Ok(Pipeline::Create(config,pipeline));
    TrackingFrame out;
    auto below=Frame(0,0,0,{{42,0}});below.detections.objects[0].score=.12f;
    Run(*pipeline,below,out);Check(out.objects.empty() && pipeline->manager().tracks().empty(),"Empty initialization threshold");
    auto first=Frame(.1,0,0,{{42,0}});Run(*pipeline,first,out);
    Check(out.objects.size()==1 && out.objects[0].id==1 && !State(*pipeline,1).snapshot.predicted.velocity,"First-frame creation");
    const auto first_feature=State(*pipeline,1).snapshot.motion_feature;
    auto second=Frame(.6,1,.2,{{42,.1f},{7,10}});second.detections.objects[0].score=.05f;
    CheckHistory(*pipeline,second,config);Run(*pipeline,second,out);
    Check(out.objects.size()==2 && State(*pipeline,1).snapshot.predicted.class_id==42 && State(*pipeline,2).snapshot.predicted.class_id==7,"ID/class continuity and new target");
    Check(std::abs(State(*pipeline,1).snapshot.predicted.velocity->value.x-.2)<1e-5,"Observed velocity estimate in fixed reference");
    Check(State(*pipeline,1).snapshot.motion_feature!=first_feature,"Temporal inference did not update stored Feature");
    const auto retained_feature=State(*pipeline,1).snapshot.motion_feature;
    auto third=Frame(1.1,2,.3,{{7,10}});CheckHistory(*pipeline,third,config);Run(*pipeline,third,out);
    Check(State(*pipeline,1).snapshot.motion_feature==retained_feature && !State(*pipeline,1).observed,"Unmatched Feature preservation");
    const auto prediction=std::find_if(out.objects.begin(),out.objects.end(),[](const auto& t){return t.id==1;});
    Check(prediction!=out.objects.end() && prediction->predicted && std::abs(prediction->geometry.center.x-.2)<1e-5,"Fresh predicted output");
    auto empty=Frame(1.6,3,.4,{});Run(*pipeline,empty,out);Check(out.objects.empty(),"Empty detection output policy");
    auto recovered=Frame(2.1,4,.5,{{42,.4f},{7,10}});CheckHistory(*pipeline,recovered,config);Run(*pipeline,recovered,out);
    Check(out.objects.size()==2 && out.objects[0].id==1 && out.objects[1].id==2,"Short miss/recovery IDs");
    Check(std::abs(State(*pipeline,1).snapshot.predicted.velocity->value.x-.2)<1e-5,"Velocity used predicted rather than true observation");
    const auto count=pipeline->manager().tracks().size(),next_id=pipeline->manager().next_id();
    Check(pipeline->Update(recovered.detections,recovered.context,out).code==ErrorCode::InvalidArgument,"Repeated timestamp not rejected");
    auto changed=Frame(2.6,0,0,{});changed.context.ego_pose->reference_frame_id="different_reference";
    Check(pipeline->Update(changed.detections,changed.context,out).code==ErrorCode::InvalidArgument,"Reference change not rejected");
    Check(pipeline->manager().tracks().size()==count && pipeline->manager().next_id()==next_id && out.objects.size()==2,"Rejected frame altered state/output");
    for (int miss=1;miss<=12;++miss) {
        auto frame=Frame(2.1+miss,4,.5,{});Run(*pipeline,frame,out);
        Check(pipeline->manager().tracks().size()==(miss<12 ? 2u : 0u),"Track expiry boundary");
    }
    auto after_expiry=Frame(15.1,0,0,{{42,0}});Run(*pipeline,after_expiry,out);Check(out.objects[0].id==3,"ID restarted after expiry");
    Ok(pipeline->Reset());Run(*pipeline,first,out);Check(out.objects[0].id==1,"Reset lifecycle");
    CheckHistory(*pipeline,second,config);Run(*pipeline,second,out);Check(out.objects.size()==2,"Post-reset Temporal run");
    std::cout<<"PASS real continuous Spatial/Temporal TRT -> two-stage association -> manager -> historical features\n"
               "PASS stable IDs/new class/Ego pose change/short miss/velocity/expiry/Reset/input rollback\n";
}
} // namespace perception::grae
