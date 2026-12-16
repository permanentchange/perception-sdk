#include "algorithms/bevfusion_det/sparse_contract.hpp"
#include "algorithms/bevfusion_det/ops.hpp"
#include <algorithm>
#include <iostream>
#include <random>
#include <set>

using namespace perception;
using namespace perception::bevfusion_det;
#define CHECK(x) do { if(!(x))throw std::runtime_error(#x); } while(false)
namespace {
using Coordinates=std::vector<std::vector<std::array<int,3>>>;
// Independent brute-force reference: enumerate all kernel combinations and
// deduplicate with a set, not the production axis cache or bitset.
Coordinates Reference(const std::vector<std::int32_t>& coors,const SparseContract& graph) {
    int maximum=0;
    for(const auto& s:graph.stages)maximum=std::max(maximum,s.output);
    Coordinates result(std::size_t(maximum)+1);
    for(std::size_t i=0;i<coors.size();i+=4)result[0].push_back({coors[i+1],coors[i+2],coors[i+3]});
    for(const auto& s:graph.stages) {
        if(s.subm)continue;
        std::set<std::array<int,3>> seen;
        for(const auto& c:result.at(s.input))for(int z=0;z<s.kernel[0];++z)
            for(int y=0;y<s.kernel[1];++y)for(int x=0;x<s.kernel[2];++x) {
                const std::array<int,3> k{z,y,x};
                std::array<int,3> o{};
                bool valid=true;
                for(int a=0;a<3;++a) {
                    const auto v=std::int64_t(c[a])+s.padding[a]-std::int64_t(k[a])*s.dilation[a];
                    if(v<0 || v%s.stride[a] || v/s.stride[a]>=s.output_shape[a]) {valid=false;break;}
                    o[a]=static_cast<int>(v/s.stride[a]);
                }
                if(valid && seen.insert(o).second)result.at(s.output).push_back(o);
            }
    }
    return result;
}
void Reject(const std::vector<std::int32_t>& input,const SparseContract& graph,
            SparseCapacityWorkspace& w,ErrorCode code,const std::string& message) {
    try {CheckSparseCapacity(input,graph,w);}
    catch(const Failure& e) {CHECK(e.code==code);CHECK(e.what()==message);return;}
    throw std::runtime_error("invalid sparse input accepted");
}
void Compare(const std::vector<std::int32_t>& input,const SparseContract& graph,SparseCapacityWorkspace& w) {
    const auto expected=Reference(input,graph);
    CheckSparseCapacity(input,graph,w);
    CHECK(w.coordinates==expected); // Also preserve the original coordinate order.
}
SparseStage Stage(int input,int output,std::array<int,3> shape,std::array<int,3> kernel,
                  std::array<int,3> stride,std::array<int,3> padding,std::array<int,3> dilation) {
    SparseStage s;
    s.name="stage"+std::to_string(output);s.input=input;s.output=output;s.bound=100000;
    s.input_shape=shape;s.kernel=kernel;s.stride=stride;s.padding=padding;s.dilation=dilation;
    for(int a=0;a<3;++a) {
        const auto extent=std::int64_t(shape[a])+2LL*padding[a]-std::int64_t(dilation[a])*(kernel[a]-1)-1;
        CHECK(extent>=0);
        s.output_shape[a]=static_cast<int>(extent/stride[a]+1);
    }
    return s;
}
}
int main() {try {
    SparseCapacityWorkspace w;
    std::mt19937 rng(20261216);
    // Reuse the same workspace for changing geometry, branches, duplicate
    // coordinates, non-coprime stride/dilation and capacity failures.
    for(int trial=0;trial<300;++trial) {
        SparseContract graph;graph.input_shape={7,9,11};
        auto random_axis=[&](int max) {return std::array<int,3>{1+int(rng()%max),1+int(rng()%max),1+int(rng()%max)};};
        auto k=random_axis(4),stride=random_axis(4),dilation=random_axis(4);
        std::array<int,3> pad{};for(int a=0;a<3;++a)pad[a]=dilation[a]*(k[a]-1)/2+1;
        graph.stages.push_back(Stage(0,1,graph.input_shape,k,stride,pad,dilation));
        graph.stages.push_back(Stage(1,2,graph.stages[0].output_shape,{3,2,1},{2,1,2},{1,1,0},{1,2,1}));
        auto subm=Stage(2,2,graph.stages[1].output_shape,{3,3,3},{1,1,1},{1,1,1},{1,1,1});
        subm.name="subm";subm.subm=true;
        graph.stages.push_back(subm);
        graph.stages.push_back(Stage(0,3,graph.input_shape,{2,1,3},{1,2,2},{1,0,2},{2,1,2}));
        std::vector<std::int32_t> input;
        for(int i=0;i<40;++i)input.insert(input.end(),{0,int(rng()%7),int(rng()%9),int(rng()%11)});
        input.insert(input.end(),{0,0,0,0,0,6,8,10,0,0,0,0});
        Compare(input,graph,w);
        for(auto& s:graph.stages)s.bound=std::max(1,static_cast<int>(w.coordinates[s.output].size()));
        Compare(input,graph,w);
        for(auto& s:graph.stages) {
            const int count=static_cast<int>(w.coordinates[s.output].size());
            if(count<=1)continue;
            const int bound=s.bound;s.bound=count-1;
            Reject(input,graph,w,ErrorCode::InferenceFailed,"Sparse output_bound exceeded: "+s.name);
            s.bound=bound;Compare(input,graph,w);
        }
    }
    // Large axis takes the bounded-cache fallback; padding and dilation still exact.
    SparseContract graph;graph.input_shape={1,1,70000};
    graph.stages.push_back(Stage(0,1,graph.input_shape,{1,1,3},{1,1,4},{0,0,2},{1,1,2}));
    const std::vector<std::int32_t> input{0,0,0,0,0,0,0,69999,0,0,0,2,0,0,0,4};
    Compare(input,graph,w);
    CHECK(w.axes[0][2].spans.empty());
    Reject({},graph,w,ErrorCode::InvalidArgument,"Invalid sparse coordinates");
    Reject({0,0,0},graph,w,ErrorCode::InvalidArgument,"Invalid sparse coordinates");
    Reject({1,0,0,0},graph,w,ErrorCode::InvalidArgument,"Sparse batch must be zero");
    Reject({0,0,0,70000},graph,w,ErrorCode::InvalidArgument,"Out-of-grid sparse coordinates");
    Reject({0,-1,0,0},graph,w,ErrorCode::InvalidArgument,"Out-of-grid sparse coordinates");
    Compare(input,graph,w);
    std::cout<<"PASS exact sparse capacity, cached geometry, bounds and workspace reuse\n";
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}}
