// [SDK API] BEVFusionDet is called through <perception/bevfusion_det.hpp>.
// [EXAMPLE ONLY] Raw-file readers, Check, Batch, Benchmark and JSON/YAML
// output are offline test utilities, NOT installed SDK methods.
// [APP INTEGRATION] Replace disk input/output with live sensor/publisher code.
// Frame YAML contains raw files, not network tensors.
#include <perception/bevfusion_det.hpp>
#include "../benchmark.hpp"
#include "../bevfusion_det_support/prepared_frame.hpp"
#include <yaml-cpp/yaml.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <chrono>
#include <algorithm>
#include <iomanip>
#include <sstream>
#include <cmath>
namespace fs=std::filesystem;
namespace {
using bevfusion_example::OwnedFrame;
using bevfusion_example::LoadPreparedFrame;
using perception::example::Quote;
using perception::example::WriteDetections;
// [EXAMPLE ONLY] Status-to-exception wrapper, not an SDK error API.
void Check(perception::Status s){if(!s.ok())throw std::runtime_error("Status "+std::to_string(int(s.code))+": "+s.message);}
// [EXAMPLE ONLY] Timing/report mode, not a public SDK benchmarking API.
int Benchmark(int argc,char** argv) {
    using namespace perception;
    using namespace perception::example;
    if(argc!=7&&argc!=8)throw std::invalid_argument("--benchmark config.yaml jobs.yaml output.jsonl warmup iterations [--profile]");
    const int warmup=BenchmarkCount(argv[5],0),iterations=BenchmarkCount(argv[6],1);
    const bool profile=argc==8&&std::string(argv[7])=="--profile";
    if(argc==8&&!profile)throw std::invalid_argument("Unknown benchmark option");
    BEVFusionDetConfig config;Check(LoadBEVFusionDetConfig(argv[2],config));
    config.diagnostic_directory.clear(); // Timing never enables tensor dumps.
    const auto start=BenchmarkClock::now();std::unique_ptr<IBEVFusionDet> detector;Check(CreateBEVFusionDet(config,detector));
    const double init=Elapsed(start);
    auto jobs=YAML::LoadFile(argv[3]);if(!jobs.IsSequence()||jobs.size()==0)throw std::invalid_argument("Expected nonempty jobs sequence");
    const auto root=fs::absolute(argv[3]).parent_path();
    std::vector<OwnedFrame> loaded;loaded.reserve(jobs.size());std::vector<BenchmarkFrame> frames;
    for(auto job:jobs) {
        loaded.push_back(LoadPreparedFrame((root/job["frame"].as<std::string>()).string(),config));
        frames.push_back({job["id"].as<std::string>(),loaded.back().xyzih.size()/5});
    }
    std::vector<FrameBundle> views;views.reserve(loaded.size());
    for (const auto& owned:loaded) views.push_back(owned.View(config,owned.sequence_id));
    return RunBenchmark(argv[4],"BEVFusionDet",init,config.device_id,warmup,iterations,profile,frames,detector->object_classes(),
                        [&](std::size_t i,DetectionResult& r){return detector->Infer(views[i],r);});
}
// [EXAMPLE ONLY] Disk jobs.yaml batch runner, not an SDK batch method.
int Batch(const char* config_path,const char* jobs_path,const char* output_path) {
    using namespace perception;
    if(fs::exists(output_path)||fs::exists(std::string(output_path)+".summary.yaml"))throw std::runtime_error("Refusing to overwrite batch output");
    BEVFusionDetConfig config;const auto start=std::chrono::steady_clock::now();Check(LoadBEVFusionDetConfig(config_path,config));
    const auto create_start=std::chrono::steady_clock::now();std::unique_ptr<IBEVFusionDet> detector;Check(CreateBEVFusionDet(config,detector));
    const auto ready=std::chrono::steady_clock::now();
    const double init=std::chrono::duration<double,std::milli>(ready-create_start).count();
    const double config_ms=std::chrono::duration<double,std::milli>(create_start-start).count();
    std::ofstream out(output_path);if(!out)throw std::runtime_error("Cannot create JSONL output");out<<std::setprecision(9);
    out<<"{\"record_type\":\"metadata\",\"initialization_ms\":"<<init<<",\"config_load_ms\":"<<config_ms<<",\"diagnostics\":"<<(!config.diagnostic_directory.empty()?"true":"false")<<",\"classes\":[";
    bool first=true;for(const auto& c:detector->object_classes()){if(!first)out<<',';first=false;out<<"{\"id\":"<<c.id<<",\"name\":"<<Quote(c.name)<<'}';}out<<"]}\n";
    auto jobs=YAML::LoadFile(jobs_path);if(!jobs.IsSequence())throw std::runtime_error("Batch jobs must be a YAML sequence");
    const auto root=fs::absolute(jobs_path).parent_path();int successes=0,failures=0;
    for(auto job:jobs) {
        const std::string id=job["id"].as<std::string>(),phase=job["phase"].as<std::string>();
        const int warmup=job["warmup"]?job["warmup"].as<int>():0;
        const int repeat=job["repeat"]?job["repeat"].as<int>():1;
        if(warmup<0||warmup>100||repeat<1||repeat>1000)throw std::runtime_error("Invalid batch repeat/warmup count");
        std::cout<<"Loading "<<id<<" ("<<phase<<")\n"<<std::flush;
        OwnedFrame loaded;
        try{loaded=LoadPreparedFrame((root/job["frame"].as<std::string>()).string(),config);}
        catch(const std::exception& e){++failures;out<<"{\"record_type\":\"inference\",\"id\":"<<Quote(id)<<",\"phase\":"<<Quote(phase)<<",\"success\":false,\"failure_stage\":\"input_read\",\"error\":"<<Quote(e.what())<<"}\n";continue;}
        const auto frame=loaded.View(config,loaded.sequence_id);
        for(int i=-warmup;i<repeat;++i) {
            DetectionResult result;const auto begin=std::chrono::steady_clock::now();auto status=detector->Infer(frame,result);
            const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
            status.ok()?++successes:++failures;
            out<<"{\"record_type\":\"inference\",\"id\":"<<Quote(id)<<",\"phase\":"<<Quote(i<0?"warmup":phase)<<",\"iteration\":"<<(i<0?i+warmup:i)<<",\"elapsed_ms\":"<<ms<<",\"success\":"<<(status.ok()?"true":"false")<<",\"status_code\":"<<int(status.code)<<",\"error\":"<<Quote(status.message)<<",\"detections\":";
            if(status.ok())WriteDetections(out,result,true);else out<<"[]";
            out<<"}\n";if(!out)throw std::runtime_error("JSONL write failed");
        }
        out.flush();std::cout<<"Finished "<<id<<'\n'<<std::flush;
    }
    YAML::Node summary;summary["initialization_ms"]=init;summary["config_load_ms"]=config_ms;summary["success_count_including_warmup"]=successes;summary["failure_count"]=failures;
    std::ofstream report(std::string(output_path)+".summary.yaml");report<<summary<<'\n';if(!report)throw std::runtime_error("Summary write failed");
    std::cout<<"Initialized in "<<init<<" ms; "<<successes<<" successful Infer calls, "<<failures<<" failures\n";
    return failures?1:0;
}
}
int main(int argc,char** argv) {
    if(argc>1&&std::string(argv[1])=="--benchmark") {
        try{return Benchmark(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
    }
    if(argc==5&&std::string(argv[1])=="--batch"){
        try{return Batch(argv[2],argv[3],argv[4]);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
    }
    if(argc!=4&&argc!=5){std::cerr<<"Usage: bevfusion_det_demo config.yaml raw-frame.yaml NEW-result.yaml [repeat-count]\n       bevfusion_det_demo --batch config.yaml jobs.yaml NEW-output.jsonl\n";return 2;}
    try {
        using namespace perception;
        if(fs::exists(argv[3]))throw std::runtime_error("Refusing to overwrite result");
        BEVFusionDetConfig config;Check(LoadBEVFusionDetConfig(argv[1],config));std::unique_ptr<IBEVFusionDet> detector;Check(CreateBEVFusionDet(config,detector));
        auto loaded=LoadPreparedFrame(argv[2],config);const auto frame=loaded.View(config,loaded.sequence_id);
        const int repeat=argc==5?std::stoi(argv[4]):1;if(repeat<1||repeat>100)throw std::runtime_error("Repeat count must be in [1,100]");
        DetectionResult result;std::vector<double> timing;
        for(int k=0;k<repeat;++k){auto start=std::chrono::steady_clock::now();Check(detector->Infer(frame,result));timing.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());}
        double ms=timing.back();
        YAML::Node output;output["elapsed_ms"]=ms;output["infer_timings_ms"]=timing;output["frame_id"]=result.header.frame_id;output["timestamp_ns"]=result.header.timestamp_ns;
        for(const auto& d:result.objects){YAML::Node o;o["class_id"]=d.class_id;o["score"]=d.score;o["box"]=std::vector<float>{d.box.center.x,d.box.center.y,d.box.center.z,d.box.length,d.box.width,d.box.height,d.box.yaw};o["velocity_known"]=d.velocity.has_value();output["detections"].push_back(o);}
        std::ofstream file(argv[3]);file<<output<<'\n';if(!file)throw std::runtime_error("Result write failed");
        std::cout<<"BEVFusionDet: "<<result.objects.size()<<" detections, "<<ms<<" ms\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
