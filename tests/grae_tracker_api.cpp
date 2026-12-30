// Tracking is exercised exclusively through the installed public SDK API.
#include <perception/grae_3dmot.hpp>
#include <perception/profiling.hpp>
#include <set>
// CUDA is used only to identify an unavailable GPU for CTest SKIP, never inference.
#include <cuda_runtime_api.h>
#include <cmath>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace perception;
constexpr std::int64_t kTime=1700000000123456789LL;
void Check(bool condition,const char* message) {if (!condition) throw std::runtime_error(message);}
void Ok(const Status& s) {if (!s.ok()) throw std::runtime_error(s.message);}
void Near(double a,double b) {Check(std::abs(a-b)<1e-4,"numeric expectation failed");}
FrameContext Context(std::int64_t time,std::uint64_t seq=0) {
    FrameContext c;c.header={time,seq,"vehicle"};c.ego_pose=EgoPose{time,"fixed_reference",{}};return c;
}
Detection Det(float x=0,int cls=-1) {return {{{x,0,1},4,2,1.5f,0},cls,.9f,std::nullopt};}
void Update(ITracker& tracker,const FrameContext& c,std::vector<Detection> detections,TrackingResult& out) {
    Ok(tracker.Update({c.header,std::move(detections)},c,out));
    Check(out.header.timestamp_ns==c.header.timestamp_ns && out.header.sequence_id==c.header.sequence_id &&
          out.header.frame_id==c.header.frame_id,"public header must use current Ego context");
    for (const auto& object:out.objects) {
        const auto& b=object.box;
        Check(std::isfinite(b.center.x) && std::isfinite(b.center.y) && std::isfinite(b.center.z) &&
              std::isfinite(b.yaw) && std::isfinite(b.length) && std::isfinite(b.width) &&
              std::isfinite(b.height) && std::isfinite(object.score),"finite public output");
        if (object.velocity) Check(std::isfinite(object.velocity->x) && std::isfinite(object.velocity->y),"finite velocity");
    }
}
const TrackedObject& Find(const TrackingResult& out,std::uint64_t id) {
    for (const auto& o:out.objects) if (o.track_id==id) return o;
    throw std::runtime_error("missing expected track ID");
}
bool Same(const TrackingResult& a,const TrackingResult& b) {
    if (a.header.timestamp_ns!=b.header.timestamp_ns || a.header.sequence_id!=b.header.sequence_id ||
        a.header.frame_id!=b.header.frame_id || a.objects.size()!=b.objects.size()) return false;
    for (std::size_t i=0;i<a.objects.size();++i) {
        const auto& x=a.objects[i];const auto& y=b.objects[i];
        if (x.track_id!=y.track_id || x.class_id!=y.class_id || x.score!=y.score ||
            x.box.center.x!=y.box.center.x || x.box.center.y!=y.box.center.y || x.box.center.z!=y.box.center.z ||
            x.box.length!=y.box.length || x.box.width!=y.box.width || x.box.height!=y.box.height || x.box.yaw!=y.box.yaw ||
            x.velocity.has_value()!=y.velocity.has_value()) return false;
        if (x.velocity && (x.velocity->x!=y.velocity->x || x.velocity->y!=y.velocity->y)) return false;
    }
    if (a.history.size()!=b.history.size()) return false;
    for (std::size_t i=0;i<a.history.size();++i) {
        const auto& x=a.history[i];const auto& y=b.history[i];
        if (!Same({x.header,x.objects,{}},{y.header,y.objects,{}})) return false;
        const auto& xp=x.ego_pose;const auto& yp=y.ego_pose;
        const auto& xt=xp.T_reference_from_ego;const auto& yt=yp.T_reference_from_ego;
        if (xp.timestamp_ns!=yp.timestamp_ns || xp.reference_frame_id!=yp.reference_frame_id ||
            xt.translation.x!=yt.translation.x || xt.translation.y!=yt.translation.y || xt.translation.z!=yt.translation.z ||
            xt.rotation.w!=yt.rotation.w || xt.rotation.x!=yt.rotation.x || xt.rotation.y!=yt.rotation.y || xt.rotation.z!=yt.rotation.z) return false;
    }
    return true;
}
// Deliberately invalid local assets exercise real deserialization failure.
struct InvalidModel {
    std::filesystem::path directory;
    InvalidModel() {
        directory=std::filesystem::temp_directory_path()/(
            "grae-api-invalid-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        Check(std::filesystem::create_directory(directory),"create isolated invalid model fixture");
    }
    ~InvalidModel() {std::error_code ignored;std::filesystem::remove_all(directory,ignored);}
    GRAEModelConfig Write() const {
        {std::ofstream engine(directory/"bad.engine",std::ios::binary);engine<<std::string(64,'x');Check(engine.good(),"write invalid engine");}
        GRAEModelConfig model;
        model.spatial_engine_path=(directory/"bad.engine").string();
        model.temporal_engine_path=model.spatial_engine_path;
        return model;
    }
};
void FactoryTest(const GRAETrackerConfig& config,std::unique_ptr<ITracker>& tracker) {
    auto supplied=config;
    Ok(CreateGRAETracker(supplied,tracker));
    supplied.object_classes.clear();
    Check(tracker && tracker->supported_class_ids()==std::vector<std::int32_t>({7,-1,100}),"sparse supported business IDs in declaration order");
    const auto* classes=&tracker->object_classes();const auto* supported=&tracker->supported_class_ids();
    Check(classes->size()==4 && classes->at(0).id==7 && classes->at(1).name=="car" && classes->at(2).name=="barrier","cached configured business classes");
    ITracker* original=tracker.get();
    auto bad=config;bad.object_classes.push_back(bad.object_classes.front());
    Check(!CreateGRAETracker(bad,tracker).ok() && tracker.get()==original,"invalid classes preserve instance");
    bad=config;bad.class_mapping.emplace();
    Check(CreateGRAETracker(bad,tracker).code==ErrorCode::InvalidConfig && tracker.get()==original,
          "invalid explicit mapping preserves instance");
    bad=config;bad.device_id=-1;
    Check(CreateGRAETracker(bad,tracker).code==ErrorCode::InvalidConfig && tracker.get()==original,"invalid device preserves instance");
    bad=config;bad.ego_frame_id.clear();
    Check(CreateGRAETracker(bad,tracker).code==ErrorCode::InvalidConfig && tracker.get()==original,"invalid Ego config preserves instance");
    bad=config;bad.model.spatial_engine_path+=".missing";
    Check(!CreateGRAETracker(bad,tracker).ok() && tracker.get()==original,"model loading failure preserves instance");
    bad=config;bad.history.duration_sec=-1;
    Check(CreateGRAETracker(bad,tracker).code==ErrorCode::InvalidConfig && tracker.get()==original,"invalid typed history preserves instance");
    bad=config;bad.association.distance_scale_m=0;
    Check(CreateGRAETracker(bad,tracker).code==ErrorCode::InvalidConfig && tracker.get()==original,"invalid typed association preserves instance");
    bad=config;bad.lifecycle.max_missed_frames=0;
    Check(CreateGRAETracker(bad,tracker).code==ErrorCode::InvalidConfig && tracker.get()==original,"invalid typed lifecycle preserves instance");
    InvalidModel invalid;
    bad=config;bad.model=invalid.Write();
    Check(CreateGRAETracker(bad,tracker).code==ErrorCode::ModelLoadFailed && tracker.get()==original,"engine deserialization failure preserves instance");
    Check(&tracker->object_classes()==classes && &tracker->supported_class_ids()==supported && classes->size()==4,"class reference lifetime");
    std::cout<<"PASS true factory, configuration/loading errors preserve instance, cached business classes\n";
}
void ContinuousTest(ITracker& tracker) {
    TrackingResult out;
    auto c=Context(kTime,10);Update(tracker,c,{Det()},out);
    Check(out.objects.size()==1 && out.objects[0].track_id==1 && out.objects[0].class_id==-1 && !out.objects[0].velocity,"first frame unknown velocity/ID");
    Near(out.objects[0].box.length,4);Near(out.objects[0].box.width,2);Near(out.objects[0].box.center.z,1);
    // Same reference target moves +.5m; Ego translates +1m and rotates +90deg.
    c=Context(kTime+1000000000,11);
    const double half_pi=std::acos(-1.0)/2;
    c.ego_pose->T_reference_from_ego={{1,0,0},{std::cos(half_pi/2),0,0,std::sin(half_pi/2)}};
    auto moved=Det();moved.box.center={0,.5f,1};moved.box.yaw=static_cast<float>(-half_pi);
    Update(tracker,c,{moved},out);
    Check(out.objects.size()==1 && out.objects[0].track_id==1 && out.objects[0].velocity,"continuous ID/estimated velocity");
    Near(out.objects[0].box.center.x,0);Near(out.objects[0].box.center.y,.5);Near(out.objects[0].box.yaw,-half_pi);
    Near(out.objects[0].velocity->x,0);Near(out.objects[0].velocity->y,-.5);
    Check(out.history.size()==1 && out.history[0].header.timestamp_ns==kTime &&
          out.history[0].ego_pose.timestamp_ns==kTime && out.history[0].objects[0].track_id==1,
          "full original Ego history snapshot");
    const auto saved=out;
    Check(tracker.Update({c.header,{moved}},c,out).code==ErrorCode::InvalidArgument && Same(out,saved),"non-increasing time preserves output/state");
    auto invalid=Context(kTime+2000000000,12);invalid.ego_pose.reset();
    Check(!tracker.Update({invalid.header,{Det()}},invalid,out).ok() && Same(out,saved),"missing pose rollback");
    invalid=Context(kTime+2000000000,12);invalid.ego_pose->reference_frame_id="changed";
    Check(!tracker.Update({invalid.header,{Det()}},invalid,out).ok() && Same(out,saved),"reference change rollback");
    invalid=Context(kTime+2000000000,12);
    Check(!tracker.Update({invalid.header,std::vector<Detection>(129,Det())},invalid,out).ok() && Same(out,saved),"capacity rollback");
    Update(tracker,Context(kTime+2000000000,12),{},out);Check(out.objects.empty(),"empty detection frame");
    Update(tracker,Context(kTime+3000000000,13),{Det(1.5f)},out);
    Check(out.objects.size()==1 && out.objects[0].track_id==1,"recovery after empty/error frames");
    Near(out.objects[0].velocity->x,.5);
    Update(tracker,Context(kTime+4000000000,14),{Det(2),Det(10,9)},out);
    Check(out.objects.size()==1 && out.objects[0].class_id==-1,"unsupported class filtered");
    std::cout<<"PASS public Update headers, Ego pose/box/velocity, ID, empty/error/capacity recovery\n";
}
void ConversionRollbackTest(ITracker& tracker) {
    Ok(tracker.Reset());TrackingResult out;
    Update(tracker,Context(kTime,1),{Det()},out);const auto saved=out;
    auto tilted=Context(kTime+500000000,2);
    tilted.ego_pose->T_reference_from_ego.rotation={std::cos(.1),std::sin(.1),0,0};
    // Truck creates candidate ID=2 and converts successfully first. The fresh
    // unmatched car cannot be represented upright under the new rolled Ego.
    const auto status=tracker.Update({tilted.header,{Det(5,7)}},tilted,out);
    Check(status.code==ErrorCode::UnsupportedFormat && Same(out,saved),"tilted predicted output must roll back whole transaction");
    Update(tracker,Context(kTime+500000000,2),{Det(5,7)},out);
    Check(out.objects.size()==2 && Find(out,2).class_id==7 && Find(out,1).class_id==-1,"same-time retry preserves next ID and old track");
    Near(Find(out,1).score,.09);Check(!Find(out,1).velocity,"predicted score/unknown velocity");
    Update(tracker,Context(kTime+1000000000,3),{Det(.25f),Det(5,7)},out);
    Check(out.objects.size()==2 && Find(out,1).velocity,"matched after conversion rollback");
    Near(Find(out,1).velocity->x,.25);
    std::cout<<"PASS tilted output failure preserves state, timestamp, ID counter and complete public output; same-time retry\n";
}
void ExplicitMappingTest(GRAETrackerConfig config) {
    config.object_classes={{-42,"alias_a"},{7,"alias_b"},{9,"car"}};
    config.class_mapping=GRAEClassMapping{{"alias_a","car"},{"alias_b","car"},{"car",std::nullopt}};
    std::unique_ptr<ITracker> tracker;
    Ok(CreateGRAETracker(config,tracker));
    config.class_mapping.reset();
    Check(tracker->supported_class_ids()==std::vector<std::int32_t>({-42,7}),
          "explicit supported IDs cached in declaration order");
    TrackingResult out;
    Update(*tracker,Context(kTime),{Det(0,-42),Det(5,9)},out);
    Check(out.objects.size()==1 && out.objects[0].class_id==-42 && out.objects[0].track_id==1,
          "explicit null filtered, original input ID preserved");
    Update(*tracker,Context(kTime+1000000000),{Det(0,7)},out);
    Check(out.objects.size()==1 && out.objects[0].class_id==7 && out.objects[0].track_id==1,
          "same model class may match across input IDs without changing association");
    const auto saved=out;
    const auto c=Context(kTime+2000000000);
    Check(tracker->Update({c.header,{Det(0,999)}},c,out).code==ErrorCode::InvalidArgument && Same(out,saved),
          "unknown ID rejected transactionally");
    Update(*tracker,c,{Det(0,7)},out);
    Check(out.objects.size()==1 && out.objects[0].track_id==1,"retry after invalid input");
    std::cout<<"PASS explicit mapping with real public API and immutable instance configuration\n";
}
void IndependentTest(const GRAETrackerConfig& config,ITracker& first) {
    std::unique_ptr<ITracker> second;Ok(CreateGRAETracker(config,second));
    TrackingResult out;Update(*second,Context(0),{Det(0,7)},out);Check(out.objects[0].track_id==1,"independent tracker lifetime/time");
    Ok(first.Reset());
    auto known=Det(1,7);known.velocity=Vector2f{2,-1};
    Update(*second,Context(1000000000),{known},out);
    Check(out.objects.size()==1 && out.objects[0].track_id==1 && out.objects[0].class_id==7,"other instance survives Reset");
    Near(out.objects[0].velocity->x,2);Near(out.objects[0].velocity->y,-1);
    Update(first,Context(0),{Det()},out);Check(out.objects[0].track_id==1 && !out.objects[0].velocity,"Reset restarts IDs/time/history");
    Ok(first.Reset());Ok(first.Reset());
    Update(first,Context(0),{Det()},out);Check(out.objects[0].track_id==1,"repeat Reset without Engine reload");
    std::cout<<"PASS independent instances, known velocity, Reset/restart/repeat Reset\n";
}
void ProfilingTest(ITracker& tracker) {
    struct ResetProfiling {~ResetProfiling(){SetInferenceProfilingEnabled(false);}} reset;
    const std::vector<std::vector<Detection>> inputs{{Det()},{Det(.1f)},{},{Det(.3f)}};
    std::vector<TrackingResult> expected;
    SetInferenceProfilingEnabled(false);
    Ok(tracker.Reset());
    for (std::size_t i=0;i<inputs.size();++i) {
        TrackingResult out;
        Update(tracker,Context(kTime+static_cast<std::int64_t>(i)*1000000000),inputs[i],out);
        expected.push_back(std::move(out));
    }
    Check(GetLastInferenceProfile().algorithm.empty(),"disabled GRAE profiling");
    Ok(tracker.Reset());
    SetInferenceProfilingEnabled(true);
    TrackingResult out;
    const std::set<std::string> required{"geometry","prediction","features","runtime_validation",
                                        "association","track_update","output_geometry"};
    for (std::size_t i=0;i<inputs.size();++i) {
        const auto c=Context(kTime+static_cast<std::int64_t>(i)*1000000000);
        Update(tracker,c,inputs[i],out);
        Check(Same(out,expected[i]),"profiling changes tracking results");
        const auto profile=GetLastInferenceProfile();
        Check(profile.algorithm=="GRAE3DMOT" && profile.success && profile.complete &&
              std::isfinite(profile.wall_ms) && profile.wall_ms>=0,"complete successful Update profile");
        std::set<std::string> cpu,gpu;
        for (const auto& stage:profile.stages) {
            Check(std::isfinite(stage.elapsed_ms) && stage.elapsed_ms>=0,"invalid profile duration");
            Check((stage.timer=="cpu" && cpu.insert(stage.name).second) ||
                  (stage.timer=="gpu" && gpu.insert(stage.name).second),"invalid/duplicate profile stage");
        }
        for (const auto& name:required) Check(cpu.count(name)==1,"missing CPU profile stage");
        const bool spatial=!inputs[i].empty(),temporal=spatial && i!=0;
        Check((gpu.count("spatial")==1)==spatial && (cpu.count("spatial_runtime")==1)==spatial &&
              (gpu.count("temporal")==1)==temporal && (cpu.count("temporal_runtime")==1)==temporal,
              "zero-axis network execution timing");
        const auto saved=out;
        Check(tracker.Update({c.header,inputs[i]},c,out).code==ErrorCode::InvalidArgument && Same(out,saved),
              "failed profiled Update preserves output");
        const auto failed=GetLastInferenceProfile();
        Check(failed.algorithm=="GRAE3DMOT" && !failed.success,"failed Update profile replaces last success");
    }
    SetInferenceProfilingEnabled(false);
    Check(GetLastInferenceProfile().algorithm.empty(),"disable clears snapshot");
    std::cout<<"PASS actual GPU profiling, zero axes, failure and OFF/ON result equivalence\n";
}
} // namespace
int main(int argc,char** argv) {
    if (argc!=2 || !*argv[1]) {std::cout<<"SKIP: supply GRAE deployment config\n";return 77;}
    try {
        GRAETrackerConfig config;Ok(LoadGRAETrackerConfig(argv[1],config));
        int devices=0;const auto cuda_status=cudaGetDeviceCount(&devices);
        if (cuda_status==cudaErrorNoDevice || cuda_status==cudaErrorInsufficientDriver || (cuda_status==cudaSuccess && devices==0)) {
            std::cout<<"SKIP: CUDA GPU unavailable\n";return 77;
        }
        Check(cuda_status==cudaSuccess,"CUDA device enumeration failed");
        config.history={};config.association={};config.lifecycle={}; // deterministic fixture parameters
        config.ego_frame_id="vehicle";
        config.class_mapping.reset(); // use independent deterministic test fixtures
        config.object_classes={{7,"truck"},{-1,"car"},{9,"barrier"},{100,"pedestrian"}};
        std::unique_ptr<ITracker> tracker;
        FactoryTest(config,tracker);ContinuousTest(*tracker);ConversionRollbackTest(*tracker);IndependentTest(config,*tracker);ExplicitMappingTest(config);ProfilingTest(*tracker);
        std::cout<<"PASS real public API Spatial/Temporal continuous-frame tracking\n";return 0;
    } catch (const std::exception& e) {std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
}
