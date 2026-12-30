#include "algorithms/grae_kf/track_manager.hpp"
#include <iostream>
#include <stdexcept>
using namespace perception;
using namespace perception::grae_kf;
namespace {
void Check(bool value,const char* message) {if (!value) throw std::runtime_error(message);}
void Ok(const Status& status) {if (!status.ok()) throw std::runtime_error(status.message);}
FrameContext Context(std::int64_t t) {FrameContext c;c.header={t,0,"ego"};c.ego_pose=EgoPose{t,"odom",{}};return c;}
Detection Object(float x) {return {{{x,0,1},4,2,1,0},0,.9f,{}};}
grae::ClassMapping Mapping() {grae::ClassMapping m;Ok(grae::BuildClassMapping({{0,"car"}},m));return m;}
TrackingPlan Prepare(TrackManager& manager,std::int64_t t,std::vector<Detection> detections) {
    const auto context=Context(t);const auto mapping=Mapping();grae::GeometryFrame geometry;
    Ok(grae::DetectionsToReference({context.header,std::move(detections)},context,"ego",mapping,geometry));
    TrackingPlan plan;Ok(manager.Prepare(std::move(geometry),mapping,plan));return plan;
}
grae::Output Inference(const TrackingPlan& plan) {
    const std::int64_t n=plan.input.features.spatial.n,m=plan.input.features.history.m;
    return {{{n,128},std::vector<float>(n*128,1)},{{n,128},std::vector<float>(n*128,1)},{{n,m},std::vector<float>(n*m,0)}};
}
}
int main() {
    try {
        TrackManager manager;TrackingFrame result;
        auto first=Prepare(manager,0,{Object(0)});Ok(manager.Apply(first,Inference(first),result));
        Check(result.objects[0].id==1 && !result.objects[0].geometry.velocity,"first frame unknown velocity");
        auto second=Prepare(manager,1000000000,{Object(.2f)});Ok(manager.Apply(second,Inference(second),result));
        const auto filtered=manager.tracks()[0];
        Check(filtered.snapshot.predicted.center.x>0 && filtered.snapshot.predicted.center.x<double(.2f),"matched position is filtered");
        const auto before=result;
        auto third=Prepare(manager,1500000000,{Object(.3f)});
        const double predicted=filtered.kalman.value(0)+.5*filtered.kalman.value(2);
        Check(std::abs(third.predicted[0].snapshot.predicted.center.x-predicted)<1e-10,"KF prediction feeds association geometry");
        Check(std::abs(third.input.features.history.temporal_info.values[0]-(double(.3f)-predicted))<1e-6,"network consumes raw observation minus KF prediction");
        const auto reject=[](const TrackingFrame&) -> Status {return {ErrorCode::UnsupportedFormat,"scripted output rejection"};};
        Check(manager.Apply(third,Inference(third),result,reject).code==ErrorCode::UnsupportedFormat,"candidate rejection");
        Check(manager.tracks()[0].kalman.value==filtered.kalman.value &&
              manager.tracks()[0].kalman.covariance==filtered.kalman.covariance && result.header.timestamp_ns==before.header.timestamp_ns,
              "failure preserves covariance, state and output");
        Ok(manager.Apply(third,Inference(third),result));
        const auto matched=manager.tracks()[0];
        auto missed=Prepare(manager,2000000000,{});const auto prior=missed.predicted[0].kalman;
        Ok(manager.Apply(missed,Inference(missed),result));
        Check(result.objects.empty() && manager.tracks()[0].kalman.value==prior.value &&
              manager.tracks()[0].kalman.covariance==prior.covariance,"empty frame predicts without correction");
        Check(manager.tracks()[0].kalman.covariance(0,0)>matched.kalman.covariance(0,0),"miss uncertainty grows");
        auto reappear=Prepare(manager,2500000000,{Object(.5f)});Ok(manager.Apply(reappear,Inference(reappear),result));
        Check(result.objects[0].id==1,"same ID after missed frame");
        Ok(manager.Reset());auto reset=Prepare(manager,0,{Object(0)});Ok(manager.Apply(reset,Inference(reset),result));
        Check(result.objects[0].id==1 && !result.objects[0].geometry.velocity,"Reset clears all KF state");
        std::cout<<"PASS KF association feedback, prediction/correction, rollback and Reset\n";return 0;
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
