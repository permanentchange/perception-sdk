// Private development tool: uses the real public Tracker execution path and
// observes N/M from the same GRAE object code. Not an installed SDK component.
#include <perception/grae_3dmot.hpp>
#include "algorithms/grae_3dmot/pipeline.hpp"
#include "../../examples/benchmark.hpp"
#include <yaml-cpp/yaml.h>
#include <locale>
#include <iostream>
#include <set>

namespace {
using namespace perception;
using namespace perception::example;

void Check(bool condition,const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
void Require(const Status& status,const char* operation) {
    if (!status.ok()) throw std::runtime_error(std::string(operation)+": "+status.message);
}
struct Options {
    std::string deployment,output,sequence_file;
    int warmup{0},iterations{0},objects{-1},seed_objects{0};
    bool profile{false};
};
Options Parse(int argc,char** argv) {
    if (argc<7) throw std::invalid_argument(
        "Usage: grae_3dmot_benchmark DEPLOYMENT OUTPUT WARMUP ITERATIONS "
        "(--synthetic N [--seed-objects N] | --sequence FILE) [--profile]");
    Options o;
    o.deployment=argv[1];o.output=argv[2];
    o.warmup=BenchmarkCount(argv[3],0);o.iterations=BenchmarkCount(argv[4],1);
    std::set<std::string> seen;
    for (int i=5;i<argc;++i) {
        const std::string arg=argv[i];
        Check(seen.insert(arg).second,"Duplicate option: "+arg);
        if (arg=="--profile") o.profile=true;
        else if (arg=="--synthetic" && i+1<argc) o.objects=BenchmarkCount(argv[++i],0);
        else if (arg=="--seed-objects" && i+1<argc) o.seed_objects=BenchmarkCount(argv[++i],0);
        else if (arg=="--sequence" && i+1<argc) o.sequence_file=argv[++i];
        else throw std::invalid_argument("Unknown/incomplete option: "+arg);
    }
    Check((o.objects>=0)!=(!o.sequence_file.empty()),"Select exactly one input mode");
    Check(o.objects<=grae::kMaxDetections && o.seed_objects<=grae::kMaxDetections,
          "Synthetic detections exceed GRAE fixed capacity");
    Check(o.objects>=0 || !seen.count("--seed-objects"),"Seed is synthetic-only");
    Check(!std::filesystem::exists(o.output),"Refusing to overwrite benchmark output");
    return o;
}
struct Frame {
    std::string sequence,id;
    DetectionResult detections;
    FrameContext context;
};
template<class T> std::vector<T> Vector(const YAML::Node& node,std::size_t size) {
    const auto v=node.as<std::vector<T>>();
    Check(v.size()==size,"Incorrect vector length in replay frame");
    return v;
}
std::uint64_t Unsigned(const YAML::Node& node) {
    const auto value=node.as<std::string>();
    Check(!value.empty() && value.find_first_not_of("0123456789")==std::string::npos,
          "Expected unsigned sequence_id");
    return std::stoull(value);
}
Frame ReadFrame(const YAML::Node& node,const std::string& ego) {
    Check(node.IsMap() && node["record_type"].as<std::string>()=="frame","Expected frame JSONL record");
    Frame f;
    f.sequence=node["sequence"].as<std::string>();f.id=node["id"].as<std::string>();
    f.context.header={node["timestamp_ns"].as<std::int64_t>(),Unsigned(node["sequence_id"]),
                      node["frame_id"].as<std::string>()};
    Check(!f.sequence.empty() && !f.id.empty() && f.context.header.frame_id==ego &&
          f.context.header.timestamp_ns>=0,"Invalid replay frame identity/header");
    const auto p=node["ego_pose"];
    const auto t=Vector<double>(p["translation"],3),q=Vector<double>(p["rotation"],4);
    f.context.ego_pose=EgoPose{p["timestamp_ns"].as<std::int64_t>(),
        p["reference_frame_id"].as<std::string>(),{{t[0],t[1],t[2]},{q[0],q[1],q[2],q[3]}}};
    Check(f.context.ego_pose->timestamp_ns==f.context.header.timestamp_ns &&
          !f.context.ego_pose->reference_frame_id.empty(),"Missing/mismatched replay EgoPose");
    f.detections.header=f.context.header;
    Check(node["detections"].IsSequence(),"Expected replay detections array");
    for (const auto& d:node["detections"]) {
        const auto b=Vector<float>(d["box"],7);
        Detection detection{{{b[0],b[1],b[2]},b[3],b[4],b[5],b[6]},
                            d["class_id"].as<std::int32_t>(),d["score"].as<float>(),std::nullopt};
        const auto velocity=d["velocity"];
        if (velocity.IsDefined() && !velocity.IsNull()) {
            const auto v=Vector<float>(velocity,2);
            detection.velocity=Vector2f{v[0],v[1]};
        }
        f.detections.objects.push_back(detection);
    }
    return f;
}
std::vector<Frame> ReadSequence(const Options& o,const std::string& ego) {
    std::ifstream in(o.sequence_file);
    Check(bool(in),"Cannot read replay sequence");
    std::vector<Frame> frames;
    const auto count=static_cast<std::size_t>(o.warmup)+o.iterations;
    frames.reserve(count);
    std::string line;
    std::set<std::string> ids;
    while (frames.size()<count && std::getline(in,line)) {
        auto f=ReadFrame(YAML::Load(line),ego);
        Check(ids.insert(f.id).second,"Duplicate replay frame ID");
        if (!frames.empty()) {
            const auto& previous=frames.back();
            Check(f.sequence==previous.sequence &&
                  f.context.ego_pose->reference_frame_id==previous.context.ego_pose->reference_frame_id &&
                  f.context.header.timestamp_ns>previous.context.header.timestamp_ns,
                  "Replay must be one ordered continuous reference sequence");
        }
        frames.push_back(std::move(f));
    }
    Check(frames.size()==count,"Insufficient replay frames for warmup + measurements");
    return frames;
}
std::vector<Frame> Synthetic(const Options& o,const std::string& ego,std::int32_t class_id) {
    std::vector<Frame> frames;
    const auto count=static_cast<std::size_t>(o.warmup)+o.iterations+(o.seed_objects>0?1:0);
    frames.reserve(count);
    for (std::size_t i=0;i<count;++i) {
        Frame f;
        f.sequence="synthetic";f.id=std::to_string(i);
        f.context.header={1700000000000000000LL+static_cast<std::int64_t>(i)*100000000LL,static_cast<std::uint64_t>(i),ego};
        f.context.ego_pose=EgoPose{f.context.header.timestamp_ns,"synthetic_reference",{}};
        f.detections.header=f.context.header;
        const int n=i==0 && o.seed_objects>0 ? o.seed_objects : o.objects;
        for (int j=0;j<n;++j)
            f.detections.objects.push_back({{{float(j%16)*8.f,float(j/16)*8.f,1.f},4.f,2.f,1.5f,0.f},
                                           class_id,.9f,std::nullopt});
        frames.push_back(std::move(f));
    }
    return frames;
}
void WriteTracks(std::ostream& out,const TrackingResult& result) {
    out<<'[';
    bool first=true;
    for (const auto& object:result.objects) {
        if (!first) out<<',';
        first=false;
        const auto& b=object.box;
        out<<"{\"track_id\":"<<object.track_id<<",\"class_id\":"<<object.class_id
           <<",\"score\":"<<object.score<<",\"box\":["<<b.center.x<<','<<b.center.y<<','<<b.center.z
           <<','<<b.length<<','<<b.width<<','<<b.height<<','<<b.yaw<<"],\"velocity\":";
        if (object.velocity) out<<'['<<object.velocity->x<<','<<object.velocity->y<<']';
        else out<<"null";
        out<<'}';
    }
    out<<']';
}
struct Row {
    double ms{0};
    grae::BenchmarkDimensions dimensions;
    TrackingResult result;
    InferenceProfile profile;
};
struct Capture {
    grae::BenchmarkDimensions dimensions;
    explicit Capture(bool profile) {
        SetInferenceProfilingEnabled(profile);
        grae::benchmark_dimensions=&dimensions;
    }
    ~Capture() {
        grae::benchmark_dimensions=nullptr;
        SetInferenceProfilingEnabled(false);
    }
    Capture(const Capture&)=delete;
    Capture& operator=(const Capture&)=delete;
};
int Run(const Options& o) {
    GRAETrackerConfig config;
    Require(LoadGRAETrackerConfig(o.deployment,config),"Load tracker config");
    std::unique_ptr<ITracker> tracker;
    const auto init=BenchmarkClock::now();
    Require(CreateGRAETracker(config,tracker),"Create tracker");
    const double init_ms=Elapsed(init);
    const auto& supported=tracker->supported_class_ids();
    Check((o.objects<=0 && o.seed_objects==0) || !supported.empty(),
          "Synthetic nonempty frames require a supported input class");
    // All files and constructed frame storage are prepared outside the measured loop.
    const auto frames=o.objects>=0 ? Synthetic(o,config.ego_frame_id,supported.empty()?0:supported.front())
                                   : ReadSequence(o,config.ego_frame_id);
    const auto prefix=static_cast<std::size_t>(o.warmup)+(o.seed_objects>0?1:0);
    std::vector<Row> rows;rows.reserve(o.iterations);
    Capture capture(o.profile);
    for (std::size_t i=0;i<frames.size();++i) {
        Row row;
        capture.dimensions={};
        const auto start=BenchmarkClock::now();
        const auto status=tracker->Update(frames[i].detections,frames[i].context,row.result);
        row.ms=Elapsed(start);
        Require(status,("Update frame "+frames[i].id).c_str());
        row.dimensions=capture.dimensions;
        Check(row.dimensions.n>=0 && row.dimensions.m>=0,"Missing actual GRAE N/M observation");
        if (i<prefix) continue;
        if (o.profile) {
            row.profile=GetLastInferenceProfile();
            Check(row.profile.algorithm=="GRAE3DMOT" && row.profile.success && row.profile.complete,
                  "Incomplete/failed GRAE profile");
        }
        rows.push_back(std::move(row));
    }
    Check(rows.size()==static_cast<std::size_t>(o.iterations),"Measurement count mismatch");
    std::ofstream out(o.output);
    Check(bool(out),"Cannot create benchmark output");
    out.imbue(std::locale::classic());
    out<<std::setprecision(17)<<"{\"record_type\":\"metadata\",\"algorithm\":\"GRAE3DMOT\""
       <<",\"execution\":\"real_tracker_object_code\",\"initialization_ms\":"<<init_ms
       <<",\"warmup\":"<<o.warmup<<",\"iterations\":"<<o.iterations<<",\"seed_objects\":"<<o.seed_objects
       <<",\"mode\":"<<Quote(o.objects>=0?"synthetic":"sequence")
       <<",\"profile\":"<<(o.profile?"true":"false")<<",\"sdk_build\":"<<Quote(GetBuildInfo())<<",\"gpu\":";
    WriteGpu(out,config.device_id);out<<"}\n";
    for (std::size_t i=0;i<rows.size();++i) {
        const auto& f=frames[prefix+i];const auto& r=rows[i];
        out<<"{\"record_type\":\"measurement\",\"iteration\":"<<i<<",\"sequence\":"<<Quote(f.sequence)
           <<",\"frame\":"<<Quote(f.id)<<",\"timestamp_ns\":"<<f.context.header.timestamp_ns
           <<",\"sequence_id\":"<<f.context.header.sequence_id<<",\"input_detections\":"<<f.detections.objects.size()
           <<",\"n\":"<<r.dimensions.n<<",\"m\":"<<r.dimensions.m
           <<",\"track_count\":"<<r.result.objects.size()<<",\"update_ms\":"<<r.ms;
        if (o.profile) out<<",\"profile_wall_ms\":"<<r.profile.wall_ms;
        out<<",\"stages\":[";
        bool first=true;
        for (const auto& s:r.profile.stages) {
            if (!first) out<<',';
            first=false;
            out<<"{\"name\":"<<Quote(s.name)<<",\"timer\":"<<Quote(s.timer)<<",\"elapsed_ms\":"<<s.elapsed_ms<<'}';
        }
        out<<"],\"tracks\":";WriteTracks(out,r.result);out<<"}\n";
    }
    out.close();Check(bool(out),"Benchmark output write failed");
    return 0;
}
} // namespace

int main(int argc,char** argv) {
    try {return Run(Parse(argc,argv));}
    catch (const std::exception& e) {std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
}
