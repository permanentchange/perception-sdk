#include <perception/grae_kf.hpp>
// [SDK API] Real tracking through the shared SDK; no private backend headers.
// [EXAMPLE ONLY] Replay IO, timing and JSONL are application responsibilities.
// [APP INTEGRATION] Replace file input with measured detections and EgoPose.
#include <perception/grae_3dmot.hpp>
#include "../benchmark.hpp"
#include "../detection_tracking_support/support.hpp"
#include <yaml-cpp/yaml.h>
#include <iostream>
#include <set>

namespace {
using namespace perception;
using namespace tracking_example;
struct Input {Frame frame;DetectionResult detections;};
template<class T> std::vector<T> Values(const YAML::Node& node,std::size_t size) {
    const auto result=node.as<std::vector<T>>();
    if (result.size()!=size) throw std::runtime_error("Incorrect replay vector size");
    return result;
}
std::uint64_t Unsigned(const YAML::Node& node) {
    const auto value=node.as<std::string>();
    if (value.empty() || value.find_first_not_of("0123456789")!=std::string::npos)
        throw std::runtime_error("Invalid sequence_id");
    return std::stoull(value);
}
std::vector<Input> Load(const std::string& path,const std::string& ego,Sequence& sequence) {
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("Cannot read replay: "+path);
    std::vector<Input> inputs;std::set<std::string> ids;std::string line,reference;
    std::int64_t previous=-1;
    while (std::getline(stream,line)) {
        if (line.find_first_not_of(" \t\r\n")==std::string::npos) continue;
        const auto node=YAML::Load(line);
        if (node["record_type"].as<std::string>()=="metadata" && inputs.empty()) continue;
        if (node["record_type"].as<std::string>()!="frame") throw std::runtime_error("Expected replay frame");
        Input next;auto& f=next.frame;
        const auto sid=node["sequence"].as<std::string>();
        f.id=node["id"].as<std::string>();
        f.context.header={node["timestamp_ns"].as<std::int64_t>(),Unsigned(node["sequence_id"]),node["frame_id"].as<std::string>()};
        const auto p=node["ego_pose"];
        const auto t=Values<double>(p["translation"],3),q=Values<double>(p["rotation"],4);
        const auto ref=p["reference_frame_id"].as<std::string>();
        const auto time=p["timestamp_ns"].as<std::int64_t>();
        if (sid.empty() || f.id.empty() || !ids.insert(f.id).second || f.context.header.frame_id!=ego ||
            f.context.header.timestamp_ns<=previous || time!=f.context.header.timestamp_ns || ref.empty() || ref==ego ||
            (!inputs.empty() && (sid!=sequence.id || ref!=reference)))
            throw std::runtime_error("Replay must have distinct frames and increasing time in one reference sequence");
        sequence.id=sid;reference=ref;previous=time;
        f.context.ego_pose=EgoPose{time,ref,{{t[0],t[1],t[2]},{q[0],q[1],q[2],q[3]}}};
        next.detections.header=f.context.header;
        if (!node["detections"].IsSequence()) throw std::runtime_error("Expected replay detections array");
        for (const auto& item:node["detections"]) {
            const auto b=Values<float>(item["box"],7);
            Detection d{{{b[0],b[1],b[2]},b[3],b[4],b[5],b[6]},item["class_id"].as<std::int32_t>(),item["score"].as<float>(),std::nullopt};
            if (item["velocity"] && !item["velocity"].IsNull()) {
                const auto v=Values<float>(item["velocity"],2);d.velocity=Vector2f{v[0],v[1]};
            }
            next.detections.objects.push_back(d);
        }
        inputs.push_back(std::move(next));
    }
    if (inputs.empty()) throw std::runtime_error("Empty replay");
    return inputs;
}
}
namespace {
#ifdef PERCEPTION_DEMO_GRAE_KF
using TrackerConfig=perception::GRAEKFTrackerConfig;
using Tracker=perception::IGRAEKFTracker;
constexpr auto LoadTrackerConfig=static_cast<perception::Status(*)(const std::string&,TrackerConfig&)>(&perception::LoadGRAEKFTrackerConfig);
constexpr auto CreateTracker=&perception::CreateGRAEKFTracker;
constexpr const char* kTrackerAlgorithm="GRAEKFTracker";
#else
using TrackerConfig=perception::GRAETrackerConfig;
using Tracker=perception::ITracker;
constexpr auto LoadTrackerConfig=static_cast<perception::Status(*)(const std::string&,TrackerConfig&)>(&perception::LoadGRAETrackerConfig);
constexpr auto CreateTracker=&perception::CreateGRAETracker;
constexpr const char* kTrackerAlgorithm="GRAE3DMOT";
#endif
}
int main(int argc,char** argv) {
    if (argc<5) {
        std::cerr<<"Usage: "<<argv[0]<<" (--batch|--benchmark) tracker.yaml replay.jsonl output.jsonl "
                   "[--warmup N] [--iterations N] [--profile]\n";return 2;
    }
    using namespace perception;using namespace tracking_example;using namespace perception::example;
    std::unique_ptr<Jsonl> output;std::string frame_id,operation="configuration";Sequence sequence;
    try {
        SelectMode(argc,argv);
        const auto options=ParseOptions(argc,argv,false,4);
        if (options.static_ego || options.score_threshold) throw std::runtime_error("Replay provides its own pose and detection scores");
        TrackerConfig config;Require(LoadTrackerConfig(argv[1],config),"Load tracker config");
        auto inputs=Load(argv[2],config.ego_frame_id,sequence);
        const auto prefix=static_cast<std::size_t>(options.warmup);
        const auto count=options.iterations ? static_cast<std::size_t>(options.iterations) : (prefix<inputs.size()?inputs.size()-prefix:0);
        if (!count || prefix>inputs.size() || count>inputs.size()-prefix) throw std::runtime_error("Insufficient consecutive replay frames");
        output=std::make_unique<Jsonl>(argv[3]);
        RunInfo info;info.algorithm=kTrackerAlgorithm;info.device=config.device_id;info.warmup=options.warmup;info.iterations=count;
        std::unique_ptr<Tracker> tracker;const auto init=BenchmarkClock::now();
        operation=std::string("Create ")+kTrackerAlgorithm;Require(CreateTracker(config,tracker),operation.c_str());
        info.tracker_initialization_ms=Elapsed(init);
        output->Metadata(kTrackerAlgorithm,config.object_classes,tracker->supported_class_ids(),options,0,argv[1],&info);
        ProfileScope profiling(options.profile);
        struct Row {std::size_t input;TrackingResult tracks;Measurement measurement;};
        std::vector<Row> rows;if (options.benchmark) rows.reserve(count);
        for (std::size_t i=0;i<prefix+count;++i) {
            auto& input=inputs[i];frame_id=input.frame.id;operation="Update";
            Row row;row.input=i;
            row.measurement=MeasureCalls(*tracker,input.frame.context,input.detections,row.tracks,options.profile,kTrackerAlgorithm);
            if (i<prefix) continue;
            row.measurement.iteration=i-prefix;
            if (options.benchmark) rows.push_back(std::move(row));
            else {operation="WriteResult";output->Result(sequence,input.frame,input.detections,row.tracks,false,&row.measurement);}
        }
        for (const auto& row:rows) {
            const auto& input=inputs[row.input];frame_id=input.frame.id;operation="WriteResult";
            output->Result(sequence,input.frame,input.detections,row.tracks,false,&row.measurement,true);
        }
        return 0;
    } catch (const std::exception& error) {
        if (output) output->Error(sequence.id,frame_id,operation,error.what());
        std::cerr<<"FAIL "<<operation<<" frame="<<frame_id<<": "<<error.what()<<'\n';return 1;
    }
}
