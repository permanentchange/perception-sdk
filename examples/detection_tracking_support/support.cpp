// [EXAMPLE ONLY / APP INTEGRATION] Manifest validation and result publishing.
#include "support.hpp"
#include "../benchmark.hpp" // reuse Quote / WriteDetections; no benchmark executed
#include <yaml-cpp/yaml.h>
#include <cmath>
#include <iostream>
#include <set>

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
          b.yaw>=-3.14159265358979323846f && b.yaw<3.14159265358979323846f && object.class_id>=0 &&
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
Options ParseOptions(int argc,char** argv,bool centerpoint) {
    Options result;std::set<std::string> seen;
    for (int i=5;i<argc;++i) {
        const std::string arg=argv[i];Check(seen.insert(arg).second,"Duplicate option: "+arg);
        if (arg=="--static-ego") result.static_ego=true;
        else if (arg=="--assume-ego" && centerpoint) result.assume_ego=true;
        else if (arg=="--score-threshold" && i+1<argc) {
            const std::string text=argv[++i];std::size_t used=0;
            const float value=std::stof(text,&used);
            Check(used==text.size() && std::isfinite(value) && value>=0 && value<=1,"Invalid score threshold");result.score_threshold=value;
        } else throw std::runtime_error("Unknown/incomplete option: "+arg);
    }
    Check(!centerpoint || result.assume_ego,"PCD must already be in detector Ego coordinates; acknowledge --assume-ego");
    return result;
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
    out_.imbue(std::locale::classic());out_<<std::setprecision(9);
}
void Jsonl::Metadata(const std::string& backend,const ClassTable& classes,const std::vector<std::int32_t>& supported,
                     const Options& options,float threshold,const std::string& detector_config,const std::string& tracker_config) {
    out_<<"{\"record_type\":\"metadata\",\"backend\":"<<Quote(backend)
        <<",\"detector_config\":"<<Quote(detector_config)<<",\"tracker_config\":"<<Quote(tracker_config)
        <<",\"pose_source\":"<<Quote(options.static_ego ? "explicit_static_ego_assumption" : "manifest")
        <<",\"assume_pcd_in_ego\":"<<(options.assume_ego ? "true" : "false")<<",\"score_threshold_override\":";
    if (options.score_threshold) out_<<threshold;else out_<<"null";
    out_<<",\"detector_classes\":";Classes(out_,classes,supported,false);
    out_<<",\"supported_class_ids\":[";
    for (std::size_t i=0;i<supported.size();++i) {if (i) out_<<',';out_<<supported[i];}
    out_<<"],\"unsupported_classes\":";Classes(out_,classes,supported,true);out_<<"}\n";out_.flush();
    Check(out_.good(),"Failed to write tracking metadata");
    std::cerr<<"backend="<<backend<<" pose_source="<<(options.static_ego ? "STATIC EGO ASSUMPTION (not measured)" : "manifest")<<'\n';
    for (const auto& c:classes) std::cerr<<"class_id="<<c.id<<" name="<<c.name<<" supported="<<(std::find(supported.begin(),supported.end(),c.id)!=supported.end())<<'\n';
}
void Jsonl::Result(const Sequence& sequence,const Frame& frame,const DetectionResult& detections,const TrackingResult& tracks,bool static_ego) {
    CheckHeader(detections.header,frame.context.header);CheckHeader(tracks.header,frame.context.header);
    for (const auto& d:detections.objects) ObjectValid(d);
    std::set<std::uint64_t> ids;
    for (const auto& t:tracks.objects) {ObjectValid(t);Check(t.track_id!=0 && ids.insert(t.track_id).second,"Invalid/duplicate Track ID");}
    const auto& h=tracks.header;const auto& p=*frame.context.ego_pose;const auto& t=p.T_reference_from_ego;
    out_<<"{\"record_type\":\"frame\",\"sequence\":"<<Quote(sequence.id)<<",\"id\":"<<Quote(frame.id)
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
    out_<<"]}\n";out_.flush();Check(out_.good(),"Failed to write tracking frame");
    std::cout<<"sequence="<<sequence.id<<" frame="<<frame.id<<" detections="<<detections.objects.size()<<" tracks="<<tracks.objects.size()<<'\n';
}
void Jsonl::Error(const std::string& sequence,const std::string& frame,const std::string& operation,const std::string& message) {
    out_<<"{\"record_type\":\"error\",\"sequence\":"<<Quote(sequence)<<",\"id\":"<<Quote(frame)
        <<",\"operation\":"<<Quote(operation)<<",\"error\":"<<Quote(message)<<"}\n";out_.flush();
}
} // namespace tracking_example
