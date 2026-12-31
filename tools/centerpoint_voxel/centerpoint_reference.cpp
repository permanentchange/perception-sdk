// Hardware-only reference capture. Compares two decoders on the SAME raw head
// tensors. This is not independent model accuracy validation.
#include "algorithms/centerpoint_voxel/runtime.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
using namespace perception;
using namespace perception::centerpoint;
namespace {
void require(Status s){if(!s.ok())throw std::runtime_error(std::to_string(static_cast<int>(s.code))+": "+s.message);}
bool near(float a,float b){return std::isfinite(a)&&std::isfinite(b)&&std::abs(a-b)<=1e-4f+1e-4f*std::max(std::abs(a),std::abs(b));}
void dump_candidates(const std::filesystem::path& path,const std::vector<Candidate>& candidates){
    std::ofstream out(path);if(!out)throw std::runtime_error("cannot open candidate dump");out.precision(9);
    out<<"ordinal\tmodel_label\tscore\tx\ty\tz\tl\tw\th\tyaw\tvelocity_valid\tvx\tvy\n";
    for(const auto& c:candidates){out<<c.ordinal<<'\t'<<c.label<<'\t'<<c.score;for(float v:c.box)out<<'\t'<<v;out<<'\t'<<c.velocity_valid<<'\t'<<(c.velocity_valid?c.vx:0)<<'\t'<<(c.velocity_valid?c.vy:0)<<'\n';}
    if(!out)throw std::runtime_error("candidate dump write failed");
}
}
int main(int argc,char** argv){
    if(argc!=4){std::cerr<<"Usage: centerpoint_reference config.yaml ego_model_ordered_float32.bin output_directory\nBIN channels MUST follow model.features exactly; this tool does not guess channels. Device 0.\n";return 2;}
    try{
        Model m;require(LoadModel(argv[1],m));
        std::ifstream in(argv[2],std::ios::binary|std::ios::ate);if(!in)throw std::runtime_error("cannot read BIN");
        const auto n=in.tellg();const std::size_t stride=m.features.size()*sizeof(float);
        if(n<0||std::uint64_t(n)%stride||std::uint64_t(n)/stride>std::uint64_t(m.max_points))throw std::runtime_error("BIN does not fit explicit layout/capacity");
        std::vector<float> data(std::size_t(n)/sizeof(float));in.seekg(0);if(n&&!in.read(reinterpret_cast<char*>(data.data()),n))throw std::runtime_error("incomplete read");
        PointCloudView cloud;cloud.buffer={data.data(),data.size()*sizeof(float)};cloud.point_count=data.size()/m.features.size();cloud.point_stride=stride;cloud.header={0,0,"ego"};
        for(std::size_t i=0;i<m.features.size();++i)cloud.fields.push_back({m.features[i].name,ScalarType::Float32,i*sizeof(float)});
        CenterPointVoxelConfig c;InputPlan plan;require(ValidateCloud(cloud,c,m,plan));
        Runtime runtime(m,0);std::vector<Candidate> actual,reference;std::vector<Head> raw;
        require(runtime.Run(cloud,plan,actual,&raw));
        if(raw.empty()){if(!actual.empty())throw std::runtime_error("empty raw head with candidates");std::cout<<"No occupied input voxels; decoder parity not exercised\n";return 77;}
        require(DecodeReference(m,raw,reference));
        auto by_source=[](const Candidate& a,const Candidate& b){return a.ordinal<b.ordinal;};
        std::sort(actual.begin(),actual.end(),by_source);std::sort(reference.begin(),reference.end(),by_source);
        const std::filesystem::path dir(argv[3]);std::filesystem::create_directories(dir);
        std::ofstream meta(dir/"layout.txt");if(!meta)throw std::runtime_error("cannot write layout");
        const std::array<const char*,6> keys{"reg","height","dim","rot","vel","hm"};
        for(std::size_t t=0;t<raw.size();++t){meta<<"task "<<t<<" H "<<raw[t].height<<" W "<<raw[t].width<<'\n';
            for(int k=0;k<6;++k){if(raw[t].values[k].empty())continue;const auto file="task"+std::to_string(t)+"_"+keys[k]+".f32";
                meta<<file<<" tensor "<<m.tasks[t].tensors[k]<<" float32_count "<<raw[t].values[k].size()<<'\n';
                std::ofstream out(dir/file,std::ios::binary);out.write(reinterpret_cast<const char*>(raw[t].values[k].data()),raw[t].values[k].size()*sizeof(float));if(!out)throw std::runtime_error("tensor dump failed");}}
        if(!meta)throw std::runtime_error("layout dump failed");
        dump_candidates(dir/"gpu.tsv",actual);dump_candidates(dir/"cpu.tsv",reference);
        if(actual.size()!=reference.size())throw std::runtime_error("decoder candidate count mismatch; inspect dumps");
        for(std::size_t i=0;i<actual.size();++i){const auto& a=actual[i];const auto& b=reference[i];
            if(a.ordinal!=b.ordinal||a.label!=b.label||a.velocity_valid!=b.velocity_valid||!near(a.score,b.score))throw std::runtime_error("decoder source/score mismatch");
            for(int k=0;k<7;++k)if(!near(a.box[k],b.box[k]))throw std::runtime_error("decoder geometry mismatch");
            if(a.velocity_valid&&(!near(a.vx,b.vx)||!near(a.vy,b.vy)))throw std::runtime_error("decoder velocity mismatch");}
        std::cout<<"Same-head CPU/GPU decode parity passed. Raw dumps are NOT independent ground truth.\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
