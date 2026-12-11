#include "sparse_contract.hpp"
#include "ops.hpp"
#include <algorithm>
namespace perception::bevfusion_det {
void CheckSparseCapacity(const std::vector<std::int32_t>& coors,const SparseContract& graph,SparseCapacityWorkspace& w){
    Require(!coors.empty()&&coors.size()%4==0,"Invalid sparse coordinates");
    int maximum=0;for(const auto& s:graph.stages)maximum=std::max(maximum,s.output);
    w.coordinates.resize(maximum+1);for(auto& c:w.coordinates)c.clear();
    auto& input=w.coordinates[0];input.reserve(coors.size()/4);
    for(std::size_t i=0;i<coors.size();i+=4){Require(coors[i]==0,"Sparse batch must be zero");std::array<int,3> c{coors[i+1],coors[i+2],coors[i+3]};
        for(int a=0;a<3;++a){Require(c[a]>=0&&c[a]<graph.input_shape[a],"Out-of-grid sparse coordinates");}
        input.push_back(c);}
    for(const auto& s:graph.stages){
        const auto& in=w.coordinates.at(s.input);
        if(s.subm){Require(in.size()<=std::size_t(s.bound),"Sparse output_bound exceeded: "+s.name,ErrorCode::InferenceFailed);continue;}
        auto& out=w.coordinates.at(s.output);const auto& shape=s.output_shape;
        const auto cells=std::size_t(shape[0])*shape[1]*shape[2];w.occupied.resize((cells+63)/64);std::fill(w.occupied.begin(),w.occupied.end(),0);
        for(const auto& c:in)for(int z=0;z<s.kernel[0];++z)for(int y=0;y<s.kernel[1];++y)for(int x=0;x<s.kernel[2];++x){
            std::array<int,3> o{},k{z,y,x};bool valid=true;
            for(int a=0;a<3;++a){const auto v=std::int64_t(c[a])+s.padding[a]-std::int64_t(k[a])*s.dilation[a];
                if(v<0||v%s.stride[a]||v/s.stride[a]>=shape[a]){valid=false;break;}o[a]=v/s.stride[a];}
            if(!valid)continue;
            const auto key=(std::size_t(o[0])*shape[1]+o[1])*shape[2]+o[2];
            auto& word=w.occupied[key/64];const auto bit=std::uint64_t{1}<<(key%64);
            if(!(word&bit)){word|=bit;Require(out.size()<std::size_t(s.bound),"Sparse output_bound exceeded: "+s.name,ErrorCode::InferenceFailed);out.push_back(o);}
        }
    }
}
}
