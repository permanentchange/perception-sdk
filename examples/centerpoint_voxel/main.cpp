// [SDK API] Public CenterPoint config, factory, Status, data types and Infer.
// [EXAMPLE ONLY] BIN/PCD reading, CUDA DeviceInput test helper, timing,
// JSON output and Host/Device comparisons are NOT installed SDK functions.
// [APP INTEGRATION] Replace offline IO with real sensor/output adapters.
#include <perception/centerpoint_voxel.hpp>
#include "../benchmark.hpp"
#include "../pcd_reader.hpp"
#include <algorithm>
#include <cctype>
#include <yaml-cpp/yaml.h>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>
#ifdef PERCEPTION_DEMO_CUDA
#include <cuda_runtime_api.h>
#endif

namespace {
using namespace perception;
using Clock=std::chrono::steady_clock;
double milliseconds(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
void require(Status s){if(!s.ok())throw std::runtime_error(std::to_string(static_cast<int>(s.code))+": "+s.message);}
// [EXAMPLE ONLY] CUDA buffer uploader for demo validation, NOT SDK API.
struct DeviceInput {
    void* p{nullptr};
    ~DeviceInput(){
#ifdef PERCEPTION_DEMO_CUDA
        if(p)(void)cudaFree(p);
#endif
    }
    void Upload(const std::vector<float>& data,int device) {
#ifdef PERCEPTION_DEMO_CUDA
        auto check=[](cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));};
        check(cudaSetDevice(device));if(data.empty())return;
        check(cudaMalloc(&p,data.size()*sizeof(float)));
        check(cudaMemcpy(p,data.data(),data.size()*sizeof(float),cudaMemcpyHostToDevice));
#else
        (void)data;(void)device;throw std::runtime_error("this example has no CUDA support");
#endif
    }
};
void print_json(const DetectionResult& r,std::ostream& out) {
    // Frame ID is not emitted; class names are separately available through the API.
    out<<std::setprecision(9)<<"{\"timestamp_ns\":"<<r.header.timestamp_ns<<",\"objects\":[";
    bool first=true;
    for(const auto& d:r.objects) {
        if(!first)out<<',';
        first=false;
        const auto& b=d.box;
        out<<"{\"class_id\":"<<d.class_id<<",\"score\":"<<d.score<<",\"box\":["<<b.center.x<<','<<b.center.y<<','<<b.center.z<<','<<b.length<<','<<b.width<<','<<b.height<<','<<b.yaw<<"],\"velocity\":";
        if(d.velocity)out<<'['<<d.velocity->x<<','<<d.velocity->y<<']';else out<<"null";
        out<<'}';
    }
    out<<"]}\n";
}
bool close(float a,float b){return std::isfinite(a)&&std::isfinite(b)&&std::abs(a-b)<=1e-3f+1e-3f*std::max(std::abs(a),std::abs(b));}
bool same(const Detection& a,const Detection& b){
    constexpr float two_pi=6.283185307179586f;
    const auto& x=a.box;const auto& y=b.box;
    return a.class_id==b.class_id&&close(a.score,b.score)&&close(x.center.x,y.center.x)&&close(x.center.y,y.center.y)&&close(x.center.z,y.center.z)&&close(x.length,y.length)&&close(x.width,y.width)&&close(x.height,y.height)&&std::abs(std::remainder(x.yaw-y.yaw,two_pi))<=1e-3f&&a.velocity.has_value()==b.velocity.has_value()&&(!a.velocity||(close(a.velocity->x,b.velocity->x)&&close(a.velocity->y,b.velocity->y)));
}
void compare(const DetectionResult& a,const DetectionResult& b) {
    if(a.objects.size()!=b.objects.size())throw std::runtime_error("Host/Device verification: detection count mismatch");
    std::vector<bool> used(b.objects.size());
    for(const auto& d:a.objects){bool found=false;for(std::size_t i=0;i<b.objects.size();++i)if(!used[i]&&same(d,b.objects[i])){used[i]=true;found=true;break;}if(!found)throw std::runtime_error("Host/Device verification: unmatched box/class/score/velocity");}
}
void diagnostic_json(const DetectionResult& result,const char* mode,int trial) {
    std::ostringstream out;
    print_json(result,out);
    auto json=out.str();
    json.pop_back(); // print_json terminates with a newline.
    std::cout<<"{\"trial\":"<<trial<<",\"input\":\""<<mode<<"\",\"result\":"<<json<<"}\n";
}
int diagnose_inputs(ILidarDetector& detector,const PointCloudView& host,const PointCloudView& device,int warmup,int trials) {
    DetectionResult previous_host,previous_device;
    for(int i=0;i<warmup;++i) {
        require(detector.Infer(host,previous_host));
        require(detector.Infer(device,previous_device));
    }
    int host_fail=0,device_fail=0,cross_fail=0;
    auto check=[](const DetectionResult& a,const DetectionResult& b,const char* pair,int trial,int& failures) {
        try {compare(a,b);}
        catch(const std::runtime_error& e) {
            ++failures;
            std::cerr<<"diagnostic trial="<<trial<<" pair="<<pair<<" failure="<<e.what()
                     <<" counts="<<a.objects.size()<<','<<b.objects.size()<<'\n';
        }
    };
    for(int i=0;i<trials;++i) {
        DetectionResult h,d;
        // Alternate order to reduce systematic warm-state/order bias.
        if(i%2==0) {require(detector.Infer(host,h));require(detector.Infer(device,d));}
        else {require(detector.Infer(device,d));require(detector.Infer(host,h));}
        diagnostic_json(h,"host",i);diagnostic_json(d,"device",i);
        if(i>0) {
            check(previous_host,h,"host/host",i,host_fail);
            check(previous_device,d,"device/device",i,device_fail);
        }
        check(h,d,"host/device",i,cross_fail);
        previous_host=std::move(h);previous_device=std::move(d);
    }
    std::cerr<<"diagnostic_summary trials="<<trials<<" host_host_fail="<<host_fail<<'/'<<trials-1
             <<" device_device_fail="<<device_fail<<'/'<<trials-1<<" host_device_fail="<<cross_fail<<'/'<<trials<<'\n';
    if(!std::cout)throw std::runtime_error("diagnostic output failed");
    return (host_fail||device_fail||cross_fail)?1:0;
}
// --benchmark deployment fields output warmup iterations [options] frame...
int benchmark(int argc,char** argv) {
    using namespace perception::example;
    if(argc<8)throw std::invalid_argument("--benchmark deployment.yaml fields output.jsonl warmup iterations [--profile] [--device-input] [--inputs inputs.yaml] frame...");
    const int warmup=BenchmarkCount(argv[5],0),iterations=BenchmarkCount(argv[6],1);
    bool profile=false,device_input=false;std::vector<std::string> paths;YAML::Node inputs(YAML::NodeType::Undefined);
    for(int i=7;i<argc;++i) {
        const std::string arg=argv[i];
        if(arg=="--profile")profile=true;
        else if(arg=="--device-input")device_input=true;
        else if(arg=="--inputs"&&i+1<argc)inputs=YAML::LoadFile(argv[++i]);
        else if(arg.rfind("--",0)==0)throw std::invalid_argument("Unknown benchmark option: "+arg);
        else paths.push_back(arg);
    }
    if(paths.empty())throw std::invalid_argument("No input paths");
    if(inputs&&(!inputs.IsSequence()||inputs.size()!=paths.size()))throw std::invalid_argument("Input metadata count mismatch");
    std::vector<PointField> fields;std::istringstream names(argv[3]);std::string name;std::set<std::string> unique;
    while(std::getline(names,name,',')) {
        if(name.empty()||!unique.insert(name).second)throw std::invalid_argument("Empty/duplicate field");
        fields.push_back({name,ScalarType::Float32,fields.size()*sizeof(float)});
    }
    if(fields.size()<3||fields.size()>32)throw std::invalid_argument("Expected 3..32 explicit BIN fields");
    CenterPointVoxelConfig config;require(LoadCenterPointVoxelConfig(argv[2],config));
    const auto start=Clock::now();std::unique_ptr<ILidarDetector> detector;require(CreateCenterPointVoxel(config,detector));
    const double init=milliseconds(start);
    std::vector<std::vector<float>> storage(paths.size());
    std::vector<std::unique_ptr<DeviceInput>> devices;
    std::vector<PointCloudView> clouds;std::vector<BenchmarkFrame> frames;
    for(std::size_t i=0;i<paths.size();++i) {
        std::ifstream in(paths[i],std::ios::binary);if(!in)throw std::runtime_error("Cannot read points: "+paths[i]);
        auto layout=fields;auto& points=storage[i];
        auto extension=std::filesystem::path(paths[i]).extension().string();
        std::transform(extension.begin(),extension.end(),extension.begin(),[](unsigned char c){return std::tolower(c);});
        if(extension==".pcd") {
            points=ReadPcd(in);layout.clear();
            for(const auto* n:{"x","y","z","intensity","has_intensity"})layout.push_back({n,ScalarType::Float32,layout.size()*4});
        } else {
            in.seekg(0,std::ios::end);const auto bytes=in.tellg();
            if(bytes<0||bytes>200000000||static_cast<std::size_t>(bytes)%(fields.size()*4))throw std::invalid_argument("Invalid BIN length");
            points.resize(static_cast<std::size_t>(bytes)/4);in.seekg(0);
            if(bytes>0&&!in.read(reinterpret_cast<char*>(points.data()),bytes))throw std::runtime_error("Truncated BIN");
        }
        PointCloudView cloud{{points.data(),points.size()*4},points.size()/layout.size(),layout.size()*4,layout,{0,0,config.ego_frame_id}};
        if(inputs) {
            const auto row=inputs[i];
            if(row["points"].as<std::string>()!=paths[i])throw std::invalid_argument("Input metadata path mismatch");
            cloud.header.timestamp_ns=row["timestamp_ns"].as<std::int64_t>();
            cloud.header.sequence_id=row["sequence_id"].as<std::uint64_t>();
        }
        if(device_input) {
            auto d=std::make_unique<DeviceInput>();d->Upload(points,config.device_id);
            cloud.buffer={d->p,points.size()*4,MemoryType::CudaDevice,config.device_id};devices.push_back(std::move(d));
        }
        frames.push_back({paths[i],cloud.point_count});clouds.push_back(std::move(cloud));
    }
    return RunBenchmark(argv[4],"CenterPointVoxel",init,config.device_id,warmup,iterations,profile,frames,detector->object_classes(),
                        [&](std::size_t i,DetectionResult& r){return detector->Infer(clouds[i],r);});
}
int number(const char* text,int minimum,int maximum){std::size_t used=0;const auto n=std::stoll(text,&used);if(used!=std::string(text).size()||n<minimum||n>maximum)throw std::invalid_argument("invalid iteration count");return static_cast<int>(n);}
}
int main(int argc,char** argv) {
    if(argc>1&&std::string(argv[1])=="--benchmark") {
        try{return benchmark(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
    }
    if(argc<4){std::cerr<<"Usage: centerpoint_voxel_demo deployment.yaml points.bin x,y,z,intensity,has_intensity [--warmup N] [--iterations N] [--device-input] [--verify-inputs | --diagnose-inputs N] [--timestamp-ns N]\nRaw BIN must contain the explicit interleaved float32 fields, already in Ego. No file-layout guessing.\n";return 2;}
    try {
        int warmup=3,iterations=10,diagnose=0;bool device_input=false,verify=false;std::int64_t timestamp=0;
        for(int i=4;i<argc;++i){const std::string option=argv[i];
            if(option=="--device-input")device_input=true;
            else if(option=="--verify-inputs")verify=true;
            else if(option=="--diagnose-inputs"&&i+1<argc)diagnose=number(argv[++i],2,1000);
            else if(option=="--warmup"&&i+1<argc)warmup=number(argv[++i],0,10000);
            else if(option=="--iterations"&&i+1<argc)iterations=number(argv[++i],1,10000);
            else if(option=="--timestamp-ns"&&i+1<argc){const std::string t=argv[++i];std::size_t used=0;timestamp=std::stoll(t,&used);if(used!=t.size())throw std::invalid_argument("invalid timestamp");}
            else throw std::invalid_argument("unknown/incomplete option: "+option);
        }
        if(diagnose&&(verify||device_input))throw std::invalid_argument("--diagnose-inputs is a separate diagnostic mode; use --warmup, not --verify-inputs or --device-input");
        std::vector<PointField> fields;std::istringstream names(argv[3]);std::string name;std::set<std::string> unique;
        while(std::getline(names,name,',')){if(name.empty()||!unique.insert(name).second)throw std::invalid_argument("empty/duplicate field");fields.push_back({name,ScalarType::Float32,fields.size()*sizeof(float)});}
        if(fields.size()<3||fields.size()>32)throw std::invalid_argument("expected 3..32 explicit fields");
        std::ifstream in(argv[2],std::ios::binary|std::ios::ate);if(!in)throw std::runtime_error("cannot open input BIN");
        const auto bytes=in.tellg();const auto stride=fields.size()*sizeof(float);
        if(bytes<0||static_cast<std::uint64_t>(bytes)%stride||static_cast<std::uint64_t>(bytes)>std::numeric_limits<std::size_t>::max())throw std::invalid_argument("BIN length is not a whole number of explicit point records");
        std::vector<float> points(static_cast<std::size_t>(bytes)/sizeof(float));in.seekg(0);
        if(bytes>0&&!in.read(reinterpret_cast<char*>(points.data()),bytes))throw std::runtime_error("incomplete BIN read");
        CenterPointVoxelConfig config;require(LoadCenterPointVoxelConfig(argv[1],config));
        const auto started=Clock::now();std::unique_ptr<ILidarDetector> detector;require(CreateCenterPointVoxel(config,detector));
        std::cerr<<"initialization_ms="<<milliseconds(started)<<" input_points="<<points.size()/fields.size()<<'\n';
        PointCloudView host{{points.data(),points.size()*sizeof(float)},points.size()/fields.size(),stride,fields,{timestamp,0,config.ego_frame_id}};
        DeviceInput device;auto input=host;
        if(device_input||verify||diagnose){device.Upload(points,config.device_id);input.buffer={device.p,points.size()*sizeof(float),MemoryType::CudaDevice,config.device_id};}
        if(diagnose)return diagnose_inputs(*detector,host,input,warmup,diagnose);
        if(verify){DetectionResult a,b;require(detector->Infer(host,a));require(detector->Infer(input,b));
            try{compare(a,b);}catch(const std::runtime_error&){
                std::cerr<<"verification_host ";print_json(a,std::cerr);
                std::cerr<<"verification_device ";print_json(b,std::cerr);
                throw;
            }std::cerr<<"Host/Device comparison passed (1e-3 absolute + relative tolerance; investigate saturation if it fails)\n";}
        if(!device_input)input=host;
        DetectionResult result;for(int i=0;i<warmup;++i)require(detector->Infer(input,result));
        std::vector<double> times;times.reserve(iterations);
        for(int i=0;i<iterations;++i){auto t=Clock::now();require(detector->Infer(input,result));times.push_back(milliseconds(t));}
        std::sort(times.begin(),times.end());auto percentile=[&](double p){return times[static_cast<std::size_t>(std::ceil(p*times.size()))-1];};
        std::cerr<<"measured_calls="<<iterations<<" p50_ms="<<percentile(.5)<<" p95_ms="<<percentile(.95)<<" p99_ms="<<percentile(.99)<<'\n';
        detector.reset();print_json(result,std::cout); // exercise output ownership after destruction
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
