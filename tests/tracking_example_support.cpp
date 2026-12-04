#include "../examples/detection_tracking_support/support.hpp"
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace {
namespace fs=std::filesystem;
using namespace tracking_example;
void Check(bool ok,const char* message) {if (!ok) throw std::runtime_error(message);}
template<class F> void Reject(F work) {bool rejected=false;try {work();} catch(const std::exception&) {rejected=true;}Check(rejected,"Expected validation failure");}
struct Directory {
    fs::path path=fs::temp_directory_path()/("tracking-example-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Directory() {Check(fs::create_directory(path),"Create test directory");}
    ~Directory() {std::error_code ignored;fs::remove_all(path,ignored);}
};
void Write(const fs::path& path,const std::string& text) {std::ofstream out(path);out<<text;Check(out.good(),"Write fixture");}
std::string Manifest(const std::string& time="1700000000123456790",const std::string& pose="",const std::string& extra="") {
    return "sequences:\n- id: drive\n  reference_frame_id: map\n  frames:\n"
           "  - {id: first, timestamp_ns: 1700000000123456789, sequence_id: 18, pcd: points/a.pcd"+pose+"}\n"
           "  - {id: second, timestamp_ns: "+time+", pcd: points/b.pcd"+pose+"}\n"+extra;
}
void Run() {
    Directory temp;const auto path=temp.path/"sequence.yaml";
    Write(path,Manifest());
    Reject([&]{LoadSequences(path,"ego",true,false);}); // no implicit identity fallback
    auto sequences=LoadSequences(path,"ego",true,true);
    const auto frame=sequences[0].frames[0];
    Check(frame.context.header.timestamp_ns==1700000000123456789LL && frame.context.header.sequence_id==18 &&
          frame.context.header.frame_id=="ego" && frame.context.ego_pose->reference_frame_id=="map","Exact integer time and frames");
    Check(frame.pcd==temp.path/"points/a.pcd","Config-relative input resolution");
    Write(path,Manifest("1700000000123456789"));Reject([&]{LoadSequences(path,"ego",true,true);});
    Write(path,Manifest("-1"));Reject([&]{LoadSequences(path,"ego",true,true);});
    Write(path,Manifest("1700000000123456788"));Reject([&]{LoadSequences(path,"ego",true,true);});
    const std::string pose=", ego_pose: {translation: [2,3,4], rotation: [1,0,0,0]}";
    Write(path,Manifest("1700000000123456790",pose));
    sequences=LoadSequences(path,"ego",true,false);
    Check(sequences[0].frames[0].context.ego_pose->T_reference_from_ego.translation.y==3,"Measured pose retained");
    Reject([&]{LoadSequences(path,"ego",true,true);}); // static mode cannot override a pose
    Write(path,Manifest("1700000000123456790",", ego_pose: {translation: [2,3,4], rotation: [2,0,0,0]}"));
    Reject([&]{LoadSequences(path,"ego",true,false);});
    Write(path,Manifest("1700000000123456790",", ego_pose: {translation: [.nan,3,4], rotation: [1,0,0,0]}"));
    Reject([&]{LoadSequences(path,"ego",true,false);});
    Write(path,Manifest("1700000000123456790","","- id: other\n  reference_frame_id: other_map\n  frames:\n  - {id: first, timestamp_ns: 0, pcd: other.pcd}\n"));
    Check(LoadSequences(path,"ego",true,true).size()==2,"Independent sequence may restart clock");
    Write(path,"sequences:\n- id: bev\n  reference_frame_id: map\n  jobs: inputs/jobs.yaml\n  frames:\n  - {id: a, timestamp_ns: 3}\n");
    Check(LoadSequences(path,"ego",false,true)[0].jobs==temp.path/"inputs/jobs.yaml","Existing BEV jobs path");
    Reject([&]{LoadSequences(path,"ego",true,true);});
    perception::FrameHeader header{1,2,"ego"};CheckHeader(header,header);
    Reject([&]{CheckHeader({1,3,"ego"},header);});
    // Output is actual SDK detections/tracks, optional velocity remains null.
    const auto outpath=temp.path/"tracks.jsonl";
    Jsonl out(outpath);Options options;options.static_ego=true;
    out.Metadata("test",{{-42,"car"},{7,"barrier"}},{-42},options,0,"detector","tracker");
    perception::DetectionResult detections{frame.context.header,{{{{1,2,3},4,2,1,0},-42,.9f,std::nullopt}}};
    perception::TrackingResult tracks{frame.context.header,{{1,detections.objects[0].box,-42,.9f,std::nullopt}}};
    Sequence sequence;sequence.id="quote\"line\n";
    out.Result(sequence,frame,detections,tracks,true);
    std::ifstream in(outpath);std::stringstream contents;contents<<in.rdbuf();const auto text=contents.str();
    Check(text.find("\"velocity\":null")!=std::string::npos && text.find("\"track_id\":1")!=std::string::npos &&
          text.find("quote\\\"line\\u000a")!=std::string::npos,"JSONL preserves IDs, escaping and unknown velocity");
    Check(text.find("\"unsupported_classes\":[{\"id\":7,\"name\":\"barrier\"}]")!=std::string::npos,"Unsupported class reporting from actual IDs");
    tracks.objects[0].box.center.x=std::numeric_limits<float>::infinity();
    Reject([&]{out.Result(sequence,frame,detections,tracks,true);});
    Reject([&]{Jsonl duplicate(outpath);});
    std::cout<<"PASS sequence time/pose/frame validation, scene boundaries, JSONL fields and finite output\n";
}
} // namespace
int main() {try {Run();return 0;} catch(const std::exception& e) {std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}}
