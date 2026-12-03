// [SDK API] BEVFusionDet is called through <perception/bevfusion_det.hpp>.
// [EXAMPLE ONLY] ReadImage, LoadFrame, Check, Batch, Benchmark and JSON/YAML
// output are offline test utilities, NOT installed SDK methods.
// [APP INTEGRATION] Replace disk input/output with live sensor/publisher code.
// Frame YAML contains raw files, not network tensors.
#include <perception/bevfusion_det.hpp>
#include "../benchmark.hpp"
#include <yaml-cpp/yaml.h>
#include <jpeglib.h>
#include <csetjmp>
#include <cstdio>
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
struct JpegError {jpeg_error_mgr base;jmp_buf jump;char message[JMSG_LENGTH_MAX];};
void JpegFail(j_common_ptr c) {auto* e=reinterpret_cast<JpegError*>(c->err);e->base.format_message(c,e->message);longjmp(e->jump,1);}
std::vector<unsigned char> ReadImage(const fs::path& path,unsigned& w,unsigned& h) {
    FILE* f=std::fopen(path.c_str(),"rb");if(!f)throw std::runtime_error("Cannot open JPEG: "+path.string());
    jpeg_decompress_struct c{};JpegError e{};c.err=jpeg_std_error(&e.base);e.base.error_exit=JpegFail;
    std::vector<unsigned char> out;
    if(setjmp(e.jump)) {jpeg_destroy_decompress(&c);std::fclose(f);throw std::runtime_error(e.message);}
    jpeg_create_decompress(&c);jpeg_stdio_src(&c,f);jpeg_read_header(&c,TRUE);c.out_color_space=JCS_RGB;jpeg_start_decompress(&c);
    w=c.output_width;h=c.output_height;
    if(w>16384||h>16384||c.output_components!=3){jpeg_destroy_decompress(&c);std::fclose(f);throw std::runtime_error("Invalid JPEG dimensions");}
    out.resize(std::size_t(w)*h*3);
    while(c.output_scanline<h){JSAMPROW row=out.data()+std::size_t(c.output_scanline)*w*3;jpeg_read_scanlines(&c,&row,1);}
    jpeg_finish_decompress(&c);jpeg_destroy_decompress(&c);std::fclose(f);return out;
}

// [EXAMPLE ONLY] Holds file-loaded host input bytes for SDK input views.
struct LoadedFrame {
    perception::FrameBundle frame;
    std::vector<float> points;
    std::vector<std::vector<unsigned char>> images;
};
LoadedFrame LoadFrame(const std::string& path,const perception::BEVFusionDetConfig& config) {
    using namespace perception;
    LoadedFrame loaded;
        auto n=YAML::LoadFile(path);auto root=fs::absolute(fs::path(path)).parent_path();
        std::ifstream in(root/n["points"].as<std::string>(),std::ios::binary|std::ios::ate);if(!in)throw std::runtime_error("Cannot read raw points");
        auto size=in.tellg();if(size<=0||size%20||size>200000000)throw std::runtime_error("Expected interleaved Float32 [N,5] raw points");
        auto& points=loaded.points;points.resize(std::size_t(size)/4);in.seekg(0);in.read(reinterpret_cast<char*>(points.data()),size);if(!in)throw std::runtime_error("Truncated points");
        auto& frame=loaded.frame;frame.context.header={n["timestamp_ns"].as<std::int64_t>(),0,config.ego_frame_id};
        frame.point_cloud.header=frame.context.header;frame.point_cloud.header.frame_id=config.model_frame_id;
        frame.point_cloud.buffer={points.data(),points.size()*4,MemoryType::Host,-1};frame.point_cloud.point_count=points.size()/5;frame.point_cloud.point_stride=20;
        const char* fields[]={"x","y","z","intensity","has_intensity"};for(int i=0;i<5;++i)frame.point_cloud.fields.push_back({fields[i],ScalarType::Float32,std::size_t(i)*4});
        auto& storage=loaded.images;storage.reserve(5);
        for(auto im:n["images"]) {
            auto id=im["id"].as<std::string>();
            if(std::find(config.disabled_camera_ids.begin(),config.disabled_camera_ids.end(),id)!=config.disabled_camera_ids.end())continue;
            unsigned w,h;storage.push_back(ReadImage(root/im["file"].as<std::string>(),w,h));
            ImageView view;view.camera_id=id;view.timestamp_ns=frame.context.header.timestamp_ns;view.width=w;view.height=h;
            view.planes.push_back({{storage.back().data(),storage.back().size(),MemoryType::Host,-1},std::size_t(w)*3});frame.images.push_back(view);
        }
    return loaded;
}
// [EXAMPLE ONLY] Status-to-exception wrapper, not an SDK error API.
void Check(perception::Status s){if(!s.ok())throw std::runtime_error("Status "+std::to_string(int(s.code))+": "+s.message);}
std::string Json(const std::string& text) {
    std::ostringstream out;out<<'"';
    for(unsigned char c:text){
        if(c=='"'||c=='\\')out<<'\\'<<c;
        else if(c<32)out<<"\\u00"<<std::hex<<std::setw(2)<<std::setfill('0')<<int(c)<<std::dec;
        else out<<c;
    }out<<'"';return out.str();
}
void Number(std::ostream& out,float value){if(std::isfinite(value))out<<value;else out<<"null";}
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
    std::vector<LoadedFrame> loaded;loaded.reserve(jobs.size());std::vector<BenchmarkFrame> frames;
    for(auto job:jobs) {
        loaded.push_back(LoadFrame((root/job["frame"].as<std::string>()).string(),config));
        frames.push_back({job["id"].as<std::string>(),loaded.back().frame.point_cloud.point_count});
    }
    return RunBenchmark(argv[4],"BEVFusionDet",init,config.device_id,warmup,iterations,profile,frames,
                        [&](std::size_t i,DetectionResult& r){return detector->Infer(loaded[i].frame,r);});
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
    bool first=true;for(const auto& c:detector->object_classes()){if(!first)out<<',';first=false;out<<"{\"id\":"<<c.id<<",\"name\":"<<Json(c.name)<<'}';}out<<"]}\n";
    auto jobs=YAML::LoadFile(jobs_path);if(!jobs.IsSequence())throw std::runtime_error("Batch jobs must be a YAML sequence");
    const auto root=fs::absolute(jobs_path).parent_path();int successes=0,failures=0;
    for(auto job:jobs) {
        const std::string id=job["id"].as<std::string>(),phase=job["phase"].as<std::string>();
        const int warmup=job["warmup"]?job["warmup"].as<int>():0;
        const int repeat=job["repeat"]?job["repeat"].as<int>():1;
        if(warmup<0||warmup>100||repeat<1||repeat>1000)throw std::runtime_error("Invalid batch repeat/warmup count");
        std::cout<<"Loading "<<id<<" ("<<phase<<")\n"<<std::flush;
        LoadedFrame loaded;
        try{loaded=LoadFrame((root/job["frame"].as<std::string>()).string(),config);}
        catch(const std::exception& e){++failures;out<<"{\"record_type\":\"inference\",\"id\":"<<Json(id)<<",\"phase\":"<<Json(phase)<<",\"success\":false,\"failure_stage\":\"input_read\",\"error\":"<<Json(e.what())<<"}\n";continue;}
        for(int i=-warmup;i<repeat;++i) {
            DetectionResult result;const auto begin=std::chrono::steady_clock::now();auto status=detector->Infer(loaded.frame,result);
            const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
            status.ok()?++successes:++failures;
            out<<"{\"record_type\":\"inference\",\"id\":"<<Json(id)<<",\"phase\":"<<Json(i<0?"warmup":phase)<<",\"iteration\":"<<(i<0?i+warmup:i)<<",\"elapsed_ms\":"<<ms<<",\"success\":"<<(status.ok()?"true":"false")<<",\"status_code\":"<<int(status.code)<<",\"error\":"<<Json(status.message)<<",\"detections\":[";
            first=true;if(status.ok())for(const auto& d:result.objects){
                if(!first)out<<',';
                first=false;
                out<<"{\"class_id\":"<<d.class_id<<",\"score\":";Number(out,d.score);out<<",\"box\":[";
                const float values[]={d.box.center.x,d.box.center.y,d.box.center.z,d.box.length,d.box.width,d.box.height,d.box.yaw};
                for(int k=0;k<7;++k){if(k)out<<',';Number(out,values[k]);}out<<"],\"velocity\":";
                if(d.velocity){out<<'[';Number(out,d.velocity->x);out<<',';Number(out,d.velocity->y);out<<']';}else out<<"null";out<<'}';
            }out<<"]}\n";if(!out)throw std::runtime_error("JSONL write failed");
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
        auto loaded=LoadFrame(argv[2],config);auto& frame=loaded.frame;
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
