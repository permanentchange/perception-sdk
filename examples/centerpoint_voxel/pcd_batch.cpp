// [SDK API] Public CenterPoint config, detector, PointCloudView and Infer.
// [EXAMPLE ONLY] Filesystem PCD iteration, ReadPcd, timing, JSON logging.
// [APP INTEGRATION] Replace file source and logger in a real application.
#include <perception/centerpoint_voxel.hpp>
#include "../pcd_reader.hpp"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>

namespace {
using namespace perception;
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
double ms(Clock::time_point start) {return std::chrono::duration<double,std::milli>(Clock::now()-start).count();}
void require(Status s) {if(!s.ok()) throw std::runtime_error(std::to_string(static_cast<int>(s.code))+": "+s.message);}
std::string json_string(const std::string& text) {
    std::ostringstream out; out<<'"';
    constexpr char hex[]="0123456789abcdef";
    for(unsigned char c:text) {
        if(c=='"' || c=='\\') out<<'\\'<<static_cast<char>(c);
        else if(c<32) out<<"\\u00"<<hex[c>>4]<<hex[c&15];
        else out<<static_cast<char>(c);
    }
    out<<'"'; return out.str();
}
void write_result(const fs::path& path,const DetectionResult& r,std::size_t count,double read,double infer) {
    std::ostringstream out; out.imbue(std::locale::classic()); out<<std::setprecision(9);
    out<<"{\"file\":"<<json_string(path.filename().string())<<",\"status\":\"ok\",\"timestamp_ns\":"<<r.header.timestamp_ns
       <<",\"sequence_id\":"<<r.header.sequence_id<<",\"frame_id\":"<<json_string(r.header.frame_id)
       <<",\"input_points\":"<<count<<",\"read_ms\":"<<read<<",\"infer_ms\":"<<infer<<",\"objects\":[";
    bool first=true;
    for(const auto& d:r.objects) {
        if(!first) out<<',';
        first=false;
        const auto& b=d.box;
        out<<"{\"class_id\":"<<d.class_id<<",\"score\":"<<d.score<<",\"box\":["<<b.center.x<<','<<b.center.y<<','<<b.center.z
           <<','<<b.length<<','<<b.width<<','<<b.height<<','<<b.yaw<<"],\"velocity\":";
        if(d.velocity) out<<'['<<d.velocity->x<<','<<d.velocity->y<<']';else out<<"null";
        out<<'}';
    }
    out<<"]}";
    std::cout<<out.str()<<std::endl;
    if(!std::cout) throw std::runtime_error("result output failed");
}
}
int main(int argc,char** argv) {
    if(argc<4) {
        std::cerr<<"Usage: centerpoint_pcd_batch deployment.yaml file.pcd|directory --assume-ego [--timestamp-from-stem] [--warmup N]\n";
        return 2;
    }
    fs::path current;
    try {
        bool ego=false,timestamp=false; unsigned warmup=3;
        for(int i=3;i<argc;++i) {
            const std::string a=argv[i];
            if(a=="--assume-ego") ego=true;
            else if(a=="--timestamp-from-stem") timestamp=true;
            else if(a=="--warmup" && i+1<argc) {
                const auto n=example::unsigned_number(argv[++i]);
                if(n>10000) throw std::runtime_error("warmup out of range");
                warmup=static_cast<unsigned>(n);
            } else throw std::runtime_error("unknown/incomplete option: "+a);
        }
        if(!ego) throw std::runtime_error("input must already be prepared in Ego; acknowledge with --assume-ego");
        const fs::path input=argv[2];
        std::vector<fs::path> files;
        if(fs::is_directory(input)) {
            for(const auto& e:fs::directory_iterator(input))
                if(e.is_regular_file() && e.path().extension()==".pcd") files.push_back(e.path());
        } else if(fs::is_regular_file(input) && input.extension()==".pcd") files.push_back(input);
        if(files.empty()) throw std::runtime_error("no PCD files found");
        auto stamp=[](const fs::path& p) {
            const auto n=example::unsigned_number(p.stem().string());
            if(n>static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
                throw std::runtime_error("timestamp out of int64 range");
            return static_cast<std::int64_t>(n);
        };
        if(timestamp) {
            std::set<std::int64_t> stamps;
            for(const auto& p:files) if(!stamps.insert(stamp(p)).second) throw std::runtime_error("duplicate timestamp");
            std::sort(files.begin(),files.end(),[&](const auto& a,const auto& b){return stamp(a)<stamp(b);});
        } else std::sort(files.begin(),files.end());
        CenterPointVoxelConfig config; require(LoadCenterPointVoxelConfig(argv[1],config));
        const auto init=Clock::now();
        std::unique_ptr<ILidarDetector> detector; require(CreateCenterPointVoxel(config,detector));
        std::cerr<<"initialization_ms="<<ms(init)<<" frames="<<files.size()<<'\n';
        const std::vector<PointField> fields{{"x",ScalarType::Float32,0},{"y",ScalarType::Float32,4},
            {"z",ScalarType::Float32,8},{"intensity",ScalarType::Float32,12},{"has_intensity",ScalarType::Float32,16}};
        std::vector<double> times; std::size_t total_objects=0,nonempty=0;
        for(std::size_t i=0;i<files.size();++i) {
            current=files[i];
            auto start=Clock::now();
            std::ifstream in(current,std::ios::binary);
            if(!in) throw std::runtime_error("cannot open PCD");
            const auto points=example::ReadPcd(in);
            const auto read=ms(start);
            PointCloudView cloud{{points.data(),points.size()*sizeof(float)},points.size()/5,5*sizeof(float),fields,
                {timestamp?stamp(current):0,static_cast<std::uint64_t>(i),config.ego_frame_id}};
            DetectionResult result;
            if(i==0) for(unsigned j=0;j<warmup;++j) require(detector->Infer(cloud,result));
            start=Clock::now();
            require(detector->Infer(cloud,result));
            const auto infer=ms(start);
            times.push_back(infer);total_objects+=result.objects.size();nonempty+=!result.objects.empty();
            write_result(current,result,cloud.point_count,read,infer);
        }
        std::sort(times.begin(),times.end());
        auto p=[&](double q){return times[static_cast<std::size_t>(std::ceil(q*times.size()))-1];};
        std::cerr<<"completed_frames="<<times.size()<<" nonempty_frames="<<nonempty<<" total_objects="<<total_objects
                 <<" p50_ms="<<p(.5)<<" p95_ms="<<p(.95)<<" p99_ms="<<p(.99)<<'\n';
        return 0;
    } catch(const std::exception& e) {
        if(!current.empty()) std::cout<<"{\"file\":"<<json_string(current.filename().string())
            <<",\"status\":\"error\",\"error\":"<<json_string(e.what())<<"}"<<std::endl;
        std::cerr<<"PCD batch failed: "<<current.string()<<": "<<e.what()<<'\n';
        return 1; // Fail fast: never continue a possibly invalid GPU instance.
    }
}
