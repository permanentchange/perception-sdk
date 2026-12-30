// [EXAMPLE ONLY / APP INTEGRATION] Manifest validation and result publishing.
#include "support.hpp"
#include "../result_json.hpp"
#include "../benchmark.hpp"
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <set>
#include <type_traits>

namespace tracking_example {
namespace fs=std::filesystem;
using namespace perception;
using perception::example::Quote;
namespace {
void Check(bool condition,const std::string& message) {if (!condition) throw std::runtime_error(message);}
fs::path Resolve(const fs::path& root,const YAML::Node& node) {
    const auto text=node.as<std::string>();Check(!text.empty(),"Empty sequence input path");
    return fs::absolute(root/fs::path(text)).lexically_normal();
}
void Keys(const YAML::Node& node,std::initializer_list<const char*> allowed) {
    Check(node.IsMap(),"Expected sequence metadata map");std::set<std::string> seen;
    for (const auto& item:node) {
        const auto key=item.first.as<std::string>();bool known=false;
        for (const auto* name:allowed) known=known || key==name;
        Check(known && seen.insert(key).second,"Unknown/duplicate sequence key: "+key);
    }
}
std::uint64_t Unsigned(const YAML::Node& node) {
    const auto value=node.as<std::string>();
    Check(!value.empty() && value.find_first_not_of("0123456789")==std::string::npos,"Expected unsigned sequence_id");
    return std::stoull(value);
}
void PoseValid(const EgoPose& pose) {
    const auto& t=pose.T_reference_from_ego;
    const auto& q=t.rotation;
    Check(std::isfinite(t.translation.x) && std::isfinite(t.translation.y) && std::isfinite(t.translation.z),"Non-finite Ego translation");
    const double norm=std::hypot(std::hypot(q.w,q.x),std::hypot(q.y,q.z));
    Check(std::isfinite(norm) && std::abs(norm-1)<=1e-6,"Ego quaternion must be finite unit wxyz");
}
template<class Object> void ObjectValid(const Object& object) {
    const auto& b=object.box;
    Check(std::isfinite(b.center.x) && std::isfinite(b.center.y) && std::isfinite(b.center.z) &&
          std::isfinite(b.length) && b.length>0 && std::isfinite(b.width) && b.width>0 &&
          std::isfinite(b.height) && b.height>0 && std::isfinite(b.yaw) &&
          b.yaw>=-3.14159265358979323846f && b.yaw<3.14159265358979323846f &&
          std::isfinite(object.score) && object.score>=0 && object.score<=1,"Invalid/non-finite output object");
    if (object.velocity) Check(std::isfinite(object.velocity->x) && std::isfinite(object.velocity->y),"Non-finite output velocity");
}
void Classes(std::ostream& out,const ClassTable& classes,const std::vector<std::int32_t>& supported,bool unsupported_only) {
    out<<'[';bool first=true;
    for (const auto& c:classes) {
        if (unsupported_only && std::find(supported.begin(),supported.end(),c.id)!=supported.end()) continue;
        if (!first) out<<',';
        first=false;out<<"{\"id\":"<<c.id<<",\"name\":"<<Quote(c.name)<<'}';
    }
    out<<']';
}
} // namespace
void Require(const Status& status,const char* operation) {
    if (!status.ok()) throw std::runtime_error(std::string(operation)+": code="+std::to_string(static_cast<int>(status.code))+" "+status.message);
}
void SelectMode(int& argc,char**& argv) {
    Check(argc>1 && (std::string(argv[1])=="--batch" || std::string(argv[1])=="--benchmark"),
          "Select --batch or --benchmark before configuration paths");
    --argc;++argv;
}
Options ParseOptions(int argc,char** argv,bool centerpoint,int start) {
    Options result;std::set<std::string> seen;
    result.benchmark=std::string(argv[0])=="--benchmark";
    for (int i=start;i<argc;++i) {
        const std::string arg=argv[i];Check(seen.insert(arg).second,"Duplicate option: "+arg);
        if (arg=="--static-ego") result.static_ego=true;
        else if (arg=="--assume-ego" && centerpoint) result.assume_ego=true;
        else if (arg=="--profile") result.profile=true;
        else if (arg=="--warmup" && i+1<argc) result.warmup=perception::example::BenchmarkCount(argv[++i],0);
        else if (arg=="--iterations" && i+1<argc) result.iterations=perception::example::BenchmarkCount(argv[++i],1);
        else if (arg=="--predictor-config" && i+1<argc) result.predictor_config=argv[++i];
        else if (arg=="--score-threshold" && i+1<argc) {
            const std::string text=argv[++i];std::size_t used=0;
            const float value=std::stof(text,&used);
            Check(used==text.size() && std::isfinite(value) && value>=0 && value<=1,"Invalid score threshold");result.score_threshold=value;
        } else throw std::runtime_error("Unknown/incomplete option: "+arg);
    }
    Check(!centerpoint || result.assume_ego,"PCD must already be in detector Ego coordinates; acknowledge --assume-ego");
    Check(result.benchmark || result.warmup==0,"Batch does not discard warmup frames");
    return result;
}
Measurement MeasureCalls(ITracker& tracker,const FrameContext& context,const DetectionResult& detections,
                         TrackingResult& tracks,bool profile,const char* profile_algorithm) {
    using namespace perception::example;
    Measurement result;
    const auto pipeline=BenchmarkClock::now();
    CheckHeader(detections.header,context.header);
    const auto begin=BenchmarkClock::now();
    const auto status=tracker.Update(detections,context,tracks);result.update_ms=Elapsed(begin);
    result.pipeline_ms=Elapsed(pipeline);
    Require(status,"Update");
    CheckHeader(tracks.header,context.header);
    if (profile) {
        result.tracker_profile=GetLastInferenceProfile();
        Check(result.tracker_profile.algorithm==profile_algorithm && result.tracker_profile.success && result.tracker_profile.complete,
              "Incomplete tracker profile");
    }
    return result;
}
template<class Result> Measurement MeasureCompositionImpl(const FrameContext& context,Result& output,bool profile,
                               const char* profile_algorithm,
                               const std::function<Status(Result&)>& infer) {
    using namespace perception::example;
    Measurement result;result.composite=true;
    const auto begin=BenchmarkClock::now();
    const auto status=infer(output);result.pipeline_ms=Elapsed(begin);
    Require(status,"Composite Infer");
    CheckHeader(output.detection.header,context.header);CheckHeader(output.tracking.header,context.header);
    if (profile) {
        const auto combined=GetLastInferenceProfile();
        Check(combined.algorithm==profile_algorithm && combined.success && combined.complete,"Incomplete composition profile");
        auto extract=[&](const std::string& prefix,InferenceProfile& target,double& call_ms) {
            target.algorithm=prefix;target.success=true;bool call=false,wall=false;
            for (const auto& stage:combined.stages) {
                if (stage.name.compare(0,prefix.size(),prefix)!=0) continue;
                const auto name=stage.name.substr(prefix.size());
                if (name=="call" && stage.timer=="cpu") {call_ms=stage.elapsed_ms;call=true;}
                else if (name=="profile_wall" && stage.timer=="cpu") {target.wall_ms=stage.elapsed_ms;wall=true;}
                else target.stages.push_back({name,stage.timer,stage.elapsed_ms});
            }
            Check(call && wall && !target.stages.empty(),"Missing component profile");
        };
        extract("detector.",result.detector_profile,result.infer_ms);
        extract("tracker.",result.tracker_profile,result.update_ms);
        if constexpr (std::is_same_v<Result,DetectionTrackingPredictionResult>)
            extract("predictor.",result.predictor_profile,result.predict_ms);
    }
    return result;
}
Measurement MeasureComposition(const FrameContext& c,DetectionTrackingResult& r,bool p,const char* name,
                               const std::function<Status(DetectionTrackingResult&)>& infer) {
    return MeasureCompositionImpl(c,r,p,name,infer);
}
Measurement MeasureComposition(const FrameContext& c,DetectionTrackingPredictionResult& r,bool p,const char* name,
                               const std::function<Status(DetectionTrackingPredictionResult&)>& infer) {
    return MeasureCompositionImpl(c,r,p,name,infer);
}
std::vector<Sequence> LoadSequences(const fs::path& path,const std::string& ego,bool centerpoint,bool static_ego) {
    const auto root=YAML::LoadFile(path.string());Keys(root,{"sequences"});
    Check(!ego.empty() && root["sequences"].IsSequence() && root["sequences"].size()>0,"Expected nonempty sequences");
    const auto base=fs::absolute(path).parent_path();std::set<std::string> sequences;
    std::vector<Sequence> result;
    for (const auto& node:root["sequences"]) {
        Keys(node,{"id","reference_frame_id","jobs","frames"});
        Sequence sequence;sequence.id=node["id"].as<std::string>();
        Check(!sequence.id.empty() && sequences.insert(sequence.id).second,"Empty/duplicate sequence ID");
        const auto reference=node["reference_frame_id"].as<std::string>();
        Check(!reference.empty() && reference!=ego,"Invalid reference_frame_id");
        Check(node["frames"].IsSequence() && node["frames"].size()>0,"Expected nonempty frames");
        Check(centerpoint ? !node["jobs"] : bool(node["jobs"]),"Only BEVFusionDet sequences require jobs");
        if (!centerpoint) sequence.jobs=Resolve(base,node["jobs"]);
        std::set<std::string> ids;std::int64_t previous=-1;
        for (const auto& frame:node["frames"]) {
            Keys(frame,{"id","timestamp_ns","sequence_id","pcd","ego_pose"});
            Frame next;next.id=frame["id"].as<std::string>();
            Check(!next.id.empty() && ids.insert(next.id).second,"Empty/duplicate frame ID");
            // Never infer time from iteration order or convert absolute ns to float.
            const auto time=frame["timestamp_ns"].as<std::int64_t>();
            Check(time>=0 && time>previous,"Sequence timestamp_ns must strictly increase");previous=time;
            const auto index=frame["sequence_id"] ? Unsigned(frame["sequence_id"]) : sequence.frames.size();
            next.context.header={time,index,ego};
            EgoPose pose{time,reference,{}};
            if (frame["ego_pose"]) {
                Check(!static_ego,"--static-ego cannot override supplied EgoPose");
                const auto p=frame["ego_pose"];Keys(p,{"translation","rotation"});
                const auto t=p["translation"].as<std::vector<double>>(),q=p["rotation"].as<std::vector<double>>();
                Check(t.size()==3 && q.size()==4,"EgoPose requires translation xyz and rotation wxyz");
                pose.T_reference_from_ego={{t[0],t[1],t[2]},{q[0],q[1],q[2],q[3]}};PoseValid(pose);
            } else Check(static_ego,"Missing EgoPose: supply measured poses or explicitly enable --static-ego");
            next.context.ego_pose=pose;
            Check(centerpoint ? bool(frame["pcd"]) : !frame["pcd"],"Only CenterPoint frames require pcd");
            if (centerpoint) next.pcd=Resolve(base,frame["pcd"]);
            sequence.frames.push_back(std::move(next));
        }
        result.push_back(std::move(sequence));
    }
    return result;
}
void CheckHeader(const FrameHeader& actual,const FrameHeader& expected) {
    Check(actual.timestamp_ns==expected.timestamp_ns && actual.sequence_id==expected.sequence_id && actual.frame_id==expected.frame_id,"Detector/Tracker/context headers differ");
}
Jsonl::Jsonl(const fs::path& path) {
    Check(!fs::exists(path),"Refusing to overwrite tracking output: "+path.string());
    out_.open(path);Check(out_.good(),"Cannot create tracking JSONL output");
    out_.imbue(std::locale::classic());out_<<std::setprecision(17);
}
void Jsonl::Metadata(const std::string& backend,const ClassTable& classes,const std::vector<std::int32_t>& supported,
                     const Options& options,float threshold,const std::string& detector_config,const std::string& tracker_config,const RunInfo* info) {
    out_<<"{\"record_type\":\"metadata\",\"backend\":"<<Quote(backend)
        <<",\"detector_config\":"<<Quote(detector_config)<<",\"tracker_config\":"<<Quote(tracker_config)
        <<",\"pose_source\":"<<Quote(options.static_ego ? "explicit_static_ego_assumption" : "manifest")
        <<",\"assume_pcd_in_ego\":"<<(options.assume_ego ? "true" : "false")<<",\"score_threshold_override\":";
    if (options.score_threshold) out_<<threshold;else out_<<"null";
    out_<<",\"detector_classes\":";Classes(out_,classes,supported,false);
    out_<<",\"supported_class_ids\":[";
    for (std::size_t i=0;i<supported.size();++i) {if (i) out_<<',';out_<<supported[i];}
    out_<<"],\"unsupported_classes\":";Classes(out_,classes,supported,true);
    if (info) {
        out_<<",\"algorithm\":"<<Quote(info->algorithm)<<",\"execution\":\"shared_sdk\",\"mode\":"
            <<Quote(options.benchmark?"benchmark":"batch")<<",\"profile\":"<<(options.profile?"true":"false");
        if (!info->composite_api.empty()) {
            out_<<",\"schema_version\":3,\"composite_api\":"<<Quote(info->composite_api)
                <<",\"initialization_ms\":"<<info->initialization_ms;
        } else {
            out_<<",\"tracker_initialization_ms\":"<<info->tracker_initialization_ms
                <<",\"initialization_ms\":"<<info->tracker_initialization_ms;
        }
        out_<<",\"warmup\":"<<info->warmup<<",\"iterations\":"<<info->iterations
            <<",\"sdk_build\":"<<Quote(GetBuildInfo())<<",\"gpu\":";
        perception::example::WriteGpu(out_,info->device);
    }
    if (!options.predictor_config.empty()) out_<<",\"predictor_config\":"<<Quote(options.predictor_config);
    out_<<"}\n";out_.flush();
    Check(out_.good(),"Failed to write tracking metadata");
    std::cerr<<"backend="<<backend<<" pose_source="<<(options.static_ego ? "STATIC EGO ASSUMPTION (not measured)" : "manifest")<<'\n';
    for (const auto& c:classes) std::cerr<<"class_id="<<c.id<<" name="<<c.name<<" supported="<<(std::find(supported.begin(),supported.end(),c.id)!=supported.end())<<'\n';
}
void Jsonl::Result(const Sequence& sequence,const Frame& frame,const DetectionResult& detections,const TrackingResult& tracks,bool static_ego,
                   const Measurement* measurement,bool benchmark,const PredictionResult* prediction) {
    CheckHeader(detections.header,frame.context.header);CheckHeader(tracks.header,frame.context.header);
    for (const auto& d:detections.objects) ObjectValid(d);
    std::set<std::uint64_t> ids;
    for (const auto& t:tracks.objects) {ObjectValid(t);Check(t.track_id!=0 && ids.insert(t.track_id).second,"Invalid/duplicate Track ID");}
    if (measurement) {
        const auto& m=*measurement;
        Check(std::isfinite(m.infer_ms) && m.infer_ms>=0 && std::isfinite(m.update_ms) && m.update_ms>=0 &&
              std::isfinite(m.pipeline_ms) && m.pipeline_ms>=0,"Invalid measured time");
    }
    const auto& h=tracks.header;const auto& p=*frame.context.ego_pose;const auto& t=p.T_reference_from_ego;
    out_<<"{\"record_type\":"<<Quote(benchmark?"measurement":"frame")<<",\"sequence\":"<<Quote(sequence.id)<<",\"id\":"<<Quote(frame.id)
        <<",\"timestamp_ns\":"<<h.timestamp_ns<<",\"sequence_id\":"<<h.sequence_id<<",\"frame_id\":"<<Quote(h.frame_id)
        <<",\"pose_source\":"<<Quote(static_ego ? "explicit_static_ego_assumption" : "manifest")
        <<",\"ego_pose\":{\"reference_frame_id\":"<<Quote(p.reference_frame_id)<<",\"timestamp_ns\":"<<p.timestamp_ns
        <<",\"translation\":["<<t.translation.x<<','<<t.translation.y<<','<<t.translation.z<<"],\"rotation\":["
        <<t.rotation.w<<','<<t.rotation.x<<','<<t.rotation.y<<','<<t.rotation.z<<"]},\"detection_count\":"<<detections.objects.size()
        <<",\"track_count\":"<<tracks.objects.size()<<",\"detections\":";
    perception::example::WriteDetections(out_,detections);out_<<",\"tracks\":[";
    bool first=true;
    for (const auto& object:tracks.objects) {
        if (!first) out_<<',';
        first=false;const auto& b=object.box;
        out_<<"{\"track_id\":"<<object.track_id<<",\"class_id\":"<<object.class_id<<",\"score\":"<<object.score
            <<",\"box\":["<<b.center.x<<','<<b.center.y<<','<<b.center.z<<','<<b.length<<','<<b.width<<','<<b.height<<','<<b.yaw<<"],\"velocity\":";
        if (object.velocity) out_<<'['<<object.velocity->x<<','<<object.velocity->y<<']';else out_<<"null";
        out_<<'}';
    }
    out_<<']';
    // Serialize SDK snapshots, including empty frames and IDs no longer current.
    out_<<",\"history\":[";
    for (std::size_t i=0;i<tracks.history.size();++i) {
        if (i) out_<<',';
        const auto& snapshot=tracks.history[i];const auto& pose=snapshot.ego_pose;
        const auto& transform=pose.T_reference_from_ego;
        out_<<"{\"timestamp_ns\":"<<snapshot.header.timestamp_ns
            <<",\"sequence_id\":"<<snapshot.header.sequence_id<<",\"frame_id\":"<<Quote(snapshot.header.frame_id)
            <<",\"ego_pose\":{\"timestamp_ns\":"<<pose.timestamp_ns
            <<",\"reference_frame_id\":"<<Quote(pose.reference_frame_id)
            <<",\"translation\":["<<transform.translation.x<<','<<transform.translation.y<<','<<transform.translation.z
            <<"],\"rotation\":["<<transform.rotation.w<<','<<transform.rotation.x<<','<<transform.rotation.y<<','<<transform.rotation.z
            <<"]},\"tracks\":[";
        for (std::size_t j=0;j<snapshot.objects.size();++j) {
            if (j) out_<<',';
            const auto& object=snapshot.objects[j];const auto& b=object.box;
            out_<<"{\"track_id\":"<<object.track_id<<",\"class_id\":"<<object.class_id<<",\"score\":"<<object.score
                <<",\"box\":["<<b.center.x<<','<<b.center.y<<','<<b.center.z<<','<<b.length<<','<<b.width<<','<<b.height<<','<<b.yaw
                <<"],\"velocity\":";
            if (object.velocity) out_<<'['<<object.velocity->x<<','<<object.velocity->y<<']';else out_<<"null";
            out_<<'}';
        }
        out_<<"]}";
    }
    out_<<']';
    if (prediction) {
        CheckHeader(prediction->header,h);
        out_<<",\"predictions\":[";
        for (std::size_t i=0;i<prediction->objects.size();++i) {
            if (i) out_<<',';
            const auto& object=prediction->objects[i];
            out_<<"{\"track_id\":"<<object.track_id<<",\"points\":[";
            for (std::size_t j=0;j<object.points.size();++j) {
                if (j) out_<<',';
                const auto& point=object.points[j];const auto& p=point.position;
                out_<<"{\"timestamp_ns\":"<<point.timestamp_ns<<",\"position\":["<<p.x<<','<<p.y<<','<<p.z<<"]}";
            }
            out_<<"]}";
        }
        out_<<']';
    }
    if (measurement) {
        const auto& m=*measurement;
        out_<<",\"frame\":"<<Quote(frame.id)<<",\"iteration\":"<<m.iteration
            <<",\"input_points\":"<<m.input_points<<",\"input_detections\":"<<detections.objects.size()
            <<",\"pipeline_ms\":"<<m.pipeline_ms;
        if (!m.composite || !m.tracker_profile.algorithm.empty()) out_<<",\"update_ms\":"<<m.update_ms;
        if (m.composite && !m.detector_profile.algorithm.empty()) out_<<",\"infer_ms\":"<<m.infer_ms;
        if (!m.predictor_profile.algorithm.empty()) out_<<",\"predict_ms\":"<<m.predict_ms
            <<",\"predictor_profile_wall_ms\":"<<m.predictor_profile.wall_ms;
        if (!m.detector_profile.algorithm.empty()) out_<<",\"detector_profile_wall_ms\":"<<m.detector_profile.wall_ms;
        if (!m.tracker_profile.algorithm.empty()) out_<<",\"tracker_profile_wall_ms\":"<<m.tracker_profile.wall_ms;
        out_<<",\"stages\":[";bool first_stage=true;
        auto stages=[&](const InferenceProfile& profile,const char* component) {
            for (const auto& stage:profile.stages) {
                if (!first_stage) out_<<',';
                first_stage=false;
                out_<<"{\"component\":"<<Quote(component)<<",\"name\":"<<Quote(stage.name)
                    <<",\"timer\":"<<Quote(stage.timer)<<",\"elapsed_ms\":"<<stage.elapsed_ms<<'}';
            }
        };
        stages(m.detector_profile,"detector");stages(m.tracker_profile,"tracker");stages(m.predictor_profile,"predictor");out_<<']';
    }
    out_<<"}\n";out_.flush();Check(out_.good(),"Failed to write tracking frame");
    std::cout<<"sequence="<<sequence.id<<" frame="<<frame.id<<" detections="<<detections.objects.size()<<" tracks="<<tracks.objects.size()<<'\n';
}
void Jsonl::Error(const std::string& sequence,const std::string& frame,const std::string& operation,const std::string& message) {
    out_<<"{\"record_type\":\"error\",\"sequence\":"<<Quote(sequence)<<",\"id\":"<<Quote(frame)
        <<",\"operation\":"<<Quote(operation)<<",\"error\":"<<Quote(message)<<"}\n";out_.flush();
}
} // namespace tracking_example
