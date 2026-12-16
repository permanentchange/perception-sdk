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
// Simulate the GPU plan on the host with the same immutable span tables but
// independent set deduplication. Compare the first failing node to brute force.
std::string PlanFailure(const std::vector<std::int32_t>& input,const SparseCapacityPlan& plan) {
    for(const auto& check:plan.checks) {
        if(input.size()/4<=std::size_t(check.safe_inputs))continue;
        if(!check.bitmap_words)return check.name;
        std::set<std::array<int,3>> occupied;
        for(std::size_t i=0;i<input.size();i+=4) {
            std::array<SparseAxisSpan,3> spans{};
            for(int a=0;a<3;++a)spans[a]=check.spans.at(check.offsets[a]+input[i+a+1]);
            for(int z=0;z<spans[0].count;++z)for(int y=0;y<spans[1].count;++y)
                for(int x=0;x<spans[2].count;++x) {
                    std::array<int,3> c{spans[0].first-z*check.steps[0],
                        spans[1].first-y*check.steps[1],spans[2].first-x*check.steps[2]};
                    for(int a=0;a<3;++a)CHECK(c[a]>=0&&c[a]<check.output_shape[a]);
                    occupied.insert(c);
                }
        }
        if(occupied.size()>std::size_t(check.bound))return check.name;
    }
    return {};
}
void ComparePlan(const std::vector<std::int32_t>& input,const SparseContract& graph,int max_voxels) {
    const auto plan=BuildSparseCapacityPlan(graph,max_voxels);
    CHECK(!plan.cpu_fallback);
    const auto ref=Reference(input,graph);
    std::string failure;
    for(const auto& s:graph.stages)
        if(ref.at(s.output).size()>std::size_t(s.bound)){failure=s.name;break;}
    CHECK(PlanFailure(input,plan)==failure);
}
void TestPlan() {
    SparseContract bf;bf.input_shape={41,320,480};
    auto sub=Stage(0,0,bf.input_shape,{3,3,3},{1,1,1},{1,1,1},{1,1,1});
    sub.subm=true;sub.bound=200000;bf.stages.push_back(sub);
    for(int i=0;i<4;++i) {
        const auto shape=i?bf.stages.back().output_shape:bf.input_shape;
        auto s=Stage(i,i+1,shape,i==3?std::array<int,3>{3,1,1}:std::array<int,3>{3,3,3},
            i==3?std::array<int,3>{2,1,1}:std::array<int,3>{2,2,2},
            i>=2?std::array<int,3>{0,i==3?0:1,i==3?0:1}:std::array<int,3>{1,1,1},{1,1,1});
        s.bound=200000;bf.stages.push_back(s);
        auto m=Stage(s.output,s.output,s.output_shape,{3,3,3},{1,1,1},{1,1,1},{1,1,1});
        m.name+="subm";m.subm=true;m.bound=s.bound;
        bf.stages.push_back(m);
    }
    auto plan=BuildSparseCapacityPlan(bf,160000);
    CHECK(!plan.cpu_fallback&&plan.checks.size()==1);
    CHECK(plan.checks[0].name=="stage1"&&plan.checks[0].safe_inputs==25000);
    CHECK(plan.bitmap_words==25200);
    CHECK(BuildSparseCapacityPlan(bf,25000).checks.empty());
    // A later dynamic node cannot be proven from the root coordinate set.
    auto complex=bf;complex.stages[3].bound=100;
    plan=BuildSparseCapacityPlan(complex,160000);CHECK(plan.cpu_fallback&&plan.checks.empty());
    // Multiple root branches, count-only SubM, odd padding and non-coprime
    // stride/dilation. Test every exact boundary and randomized capacity.
    std::mt19937 rng(193);
    for(int trial=0;trial<500;++trial) {
        SparseContract graph;graph.input_shape={7,9,11};
        auto root=Stage(0,0,graph.input_shape,{3,3,3},{1,1,1},{1,1,1},{1,1,1});
        root.subm=true;root.bound=1+int(rng()%64);graph.stages.push_back(root);
        for(int branch=1;branch<=2;++branch) {
            auto axis=[&](){return std::array<int,3>{1+int(rng()%4),1+int(rng()%4),1+int(rng()%4)};};
            const auto k=axis(),d=axis(),stride=axis();
            std::array<int,3> pad{};for(int a=0;a<3;++a)pad[a]=d[a]*(k[a]-1)/2+1;
            auto s=Stage(0,branch,graph.input_shape,k,stride,pad,d);
            s.bound=1+int(rng()%90);graph.stages.push_back(s);
        }
        std::set<std::array<int,3>> unique;
        while(unique.size()<1+std::size_t(trial%50))
            unique.insert({int(rng()%7),int(rng()%9),int(rng()%11)});
        std::vector<std::int32_t> coords;
        for(const auto& c:unique)coords.insert(coords.end(),{0,c[0],c[1],c[2]});
        ComparePlan(coords,graph,64);
        const auto actual=Reference(coords,graph);
        for(auto& s:graph.stages)s.bound=std::max(1,int(actual[s.output].size()));
        ComparePlan(coords,graph,64);
        for(auto& s:graph.stages)if(actual[s.output].size()>1) {
            --s.bound;ComparePlan(coords,graph,64);++s.bound;
        }
    }
    SparseContract large;large.input_shape={1,1,70000};
    large.stages.push_back(Stage(0,1,large.input_shape,{1,1,3},{1,1,1},{0,0,1},{1,1,1}));
    large.stages[0].bound=2;
    CHECK(BuildSparseCapacityPlan(large,10).cpu_fallback);
}

}
int main() {try {
    TestPlan();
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
    std::cout<<"PASS sparse capacity plan, exact reference, bounds and workspace reuse\n";
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}}
